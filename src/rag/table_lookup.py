"""Persist small CSV datasets and evaluate typed, read-only aggregations."""

import csv
import io
import json
import re
import sqlite3
from contextlib import contextmanager
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from hashlib import sha256
from operator import ge, gt, le, lt
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from src.storage import database

MAX_CSV_BYTES = 1024 * 1024
MAX_ROWS = 10_000
MAX_COLUMNS = 50
PREVIEW_LIMIT = 10
AVERAGE_SCALE = Decimal("0.000001")
DECIMAL_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)")
NUMERIC_OPERATORS = {"gt": gt, "gte": ge, "lt": lt, "lte": le}
ColumnName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=150)]


class TableFilter(BaseModel):
    column: ColumnName
    operator: Literal["eq", "ne", "gt", "gte", "lt", "lte"]
    value: Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)]


class TableQuery(BaseModel):
    table_id: ColumnName
    operation: Literal["count", "sum", "avg"]
    column: ColumnName | None = None
    filters: list[TableFilter] = Field(default_factory=list, max_length=3)


@contextmanager
def _database(library: Path):
    with database(library / "tables.sqlite3") as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS csv_tables (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, columns_json TEXT NOT NULL,
                numeric_json TEXT NOT NULL, row_count INTEGER NOT NULL, rows_json TEXT NOT NULL
            )
        """)
        yield connection


def _number(value: str) -> Decimal | None:
    if len(value) <= 30 and DECIMAL_TEXT.fullmatch(value):
        return Decimal(value)
    return None


def _read_csv(data: bytes) -> tuple[list[str], list[list], list[str]]:
    if len(data) > MAX_CSV_BYTES:
        raise ValueError("CSV files must be at most 1 MiB.")
    try:
        text = data.decode("utf-8-sig")
        if "\0" in text:
            raise ValueError("CSV files cannot contain null bytes.")
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        columns = [header.strip() for header in next(reader, [])]
        if not 1 <= len(columns) <= MAX_COLUMNS or any(not name or len(name) > 150 for name in columns):
            raise ValueError("The CSV needs 1 to 50 named columns (150 characters per name at most).")
        if len({name.casefold() for name in columns}) != len(columns):
            raise ValueError("CSV column names must be unique.")
        rows = []
        numeric_candidates = set(range(len(columns)))
        populated = set()
        for record, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(columns):
                raise ValueError(f"CSV record {record} has {len(row)} fields; expected {len(columns)}.")
            if len(rows) >= MAX_ROWS:
                raise ValueError("CSV files can contain at most 10,000 data rows.")
            cells = [value.strip() for value in row]
            for index, value in enumerate(cells):
                if value:
                    populated.add(index)
                    if index in numeric_candidates and _number(value) is None:
                        numeric_candidates.remove(index)
            rows.append([record, *cells])
        numeric_columns = [name for index, name in enumerate(columns) if index in numeric_candidates & populated]
        return columns, rows, numeric_columns
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Upload a valid comma-delimited UTF-8 CSV file.") from exc


def _table_info(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "name": row["name"],
        "columns": json.loads(row["columns_json"]),
        "numeric_columns": json.loads(row["numeric_json"]),
        "row_count": row["row_count"],
    }


def upload_table(library: Path, filename: str, data: bytes) -> dict:
    name = Path(filename).name
    if Path(name).suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported.")
    columns, rows, numeric = _read_csv(data)
    table_id = sha256(name.encode() + b"\0" + data).hexdigest()
    with _database(library) as connection:
        cursor = connection.execute(
            """INSERT OR IGNORE INTO csv_tables
               (id, name, columns_json, numeric_json, row_count, rows_json)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (table_id, name, json.dumps(columns), json.dumps(numeric), len(rows), json.dumps(rows)),
        )
        table = connection.execute("SELECT * FROM csv_tables WHERE id = ?", (table_id,)).fetchone()
        return {"added": cursor.rowcount == 1, "table": _table_info(table)}


def list_tables(library: Path) -> list[dict]:
    with _database(library) as connection:
        rows = connection.execute(
            "SELECT id, name, columns_json, numeric_json, row_count FROM csv_tables ORDER BY name, id"
        )
        return [_table_info(row) for row in rows]


def _filter_predicate(rule: TableFilter, numeric_columns: set[str]):
    if rule.operator == "eq":
        return lambda cell: cell == rule.value
    if rule.operator == "ne":
        return lambda cell: cell != rule.value
    expected = _number(rule.value)
    if rule.column not in numeric_columns or expected is None:
        raise ValueError("Ordered filters require a numeric column and a plain decimal value.")
    compare = NUMERIC_OPERATORS[rule.operator]
    return lambda cell: (number := _number(cell)) is not None and compare(number, expected)


def query_table(library: Path, query: TableQuery) -> dict:
    with _database(library) as connection:
        row = connection.execute("SELECT * FROM csv_tables WHERE id = ?", (query.table_id,)).fetchone()
    if row is None:
        raise LookupError("The selected table was not found.")

    table = _table_info(row)
    positions = {name: index for index, name in enumerate(table["columns"], start=1)}
    numeric_columns = set(table["numeric_columns"])
    if query.operation == "count":
        if query.column is not None:
            raise ValueError("Count counts matching rows and does not take a value column.")
    elif query.column not in numeric_columns:
        raise ValueError("Sum and average require a numeric column.")

    predicates = []
    for rule in query.filters:
        if rule.column not in positions:
            raise ValueError(f"Unknown filter column: {rule.column}")
        predicates.append((positions[rule.column], _filter_predicate(rule, numeric_columns)))

    matched = values_used = 0
    preview = []
    evidence_columns = list(dict.fromkeys(
        [rule.column for rule in query.filters] + ([query.column] if query.column else [])
    ))
    with localcontext() as context:
        context.prec = 64
        total = Decimal(0)
        for record in json.loads(row["rows_json"]):
            if not all(predicate(record[index]) for index, predicate in predicates):
                continue
            matched += 1
            if query.column:
                value = _number(record[positions[query.column]])
                if value is None:
                    continue
                total += value
            values_used += 1
            if len(preview) < PREVIEW_LIMIT:
                preview.append({
                    "record": record[0],
                    "cells": {column: record[positions[column]] for column in evidence_columns},
                })
        if query.operation == "count":
            result = str(matched)
        elif query.operation == "sum":
            result = format(total, "f")
        else:
            average = (total / values_used).quantize(AVERAGE_SCALE, rounding=ROUND_HALF_EVEN) if values_used else None
            result = format(average, "f") if average is not None else None
    return {
        "source": table,
        "operation": query.operation,
        "column": query.column,
        "filters": [rule.model_dump() for rule in query.filters],
        "value": result,
        "matched_rows": matched,
        "contributing_rows": values_used,
        "sample_rows": preview,
    }
