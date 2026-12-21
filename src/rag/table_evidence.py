"""Conservative deterministic operations over authorized, explicitly labeled cells."""

import re
from decimal import Decimal

from src.rag.optimized import untrusted_instruction

TABLE_HINT = re.compile(r"\b(?:tables?|spreadsheet|worksheet|rows?|columns?)\b", re.I)
LOOKUP = re.compile(r"^what (?:is|was) (?:the )?(.+?) for (.+?)\??$", re.I)
CALCULATE = re.compile(r"^(sum|average) (?:the )?(.+?) for (.+?)\??$", re.I)


def words(text):
    return re.findall(r"[^\W_]+", (text or "").casefold())


def spec(question):
    query = re.sub(r"\s+(?:in|from|according to) (?:the |this |our )?(?:table|spreadsheet|worksheet|document|pdf)\??$",
                   "", question.strip(), flags=re.I)
    match = LOOKUP.fullmatch(query)
    if match:
        column, label = match.groups()
        if not re.search(r"\band\b|[?,;]", label, re.I):
            return "lookup", column, [label]
    match = CALCULATE.fullmatch(query)
    if match:
        operation, column, labels = match.groups()
        labels = [part.strip() for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", labels, flags=re.I)]
        if 2 <= len(labels) <= 6 and all(labels) and len(set(map(str.casefold, labels))) == len(labels):
            return operation.casefold(), column, labels
    return None


def column_matches(query, header):
    return words(query) in (words(header), words(re.sub(r"\s*\([^()]+\)\s*$", "", header)))


def rank_rows(query, chunks):
    if not spec(query) and not TABLE_HINT.search(query):
        return []
    tokens = set(words(query))
    found = []
    for key, doc in chunks.items():
        meta = doc.metadata
        columns = meta.get("table_columns") or []
        values = meta.get("table_values") or []
        if not columns or not values or not values[0]:
            continue
        row = set(words(values[0]))
        columns = set(words(" ".join(columns[1:])))
        if row and row <= tokens and columns & tokens:
            found.append((len(row) + len(columns & tokens), key))
    return [key for _, key in sorted(found, key=lambda item: (-item[0], item[1]))[:8]]


def exact_cells(chunks, query):
    operation, column, labels = spec(query)
    requested = [words(label) for label in labels]
    matches = {}
    for key, doc in chunks.items():
        meta = doc.metadata
        values, headers = meta.get("table_values"), meta.get("table_columns")
        if not meta.get("table_exact") or not values or not headers or words(values[0]) not in requested:
            continue
        if untrusted_instruction(doc.page_content):
            return None
        matching = [i for i, header in enumerate(headers) if i > 0 and column_matches(column, header)]
        if len(matching) != 1 or not values[matching[0]]:
            continue
        index = matching[0]
        tag = tuple(words(values[0]))
        if tag in matches:
            return None
        matches[tag] = (key, doc, headers[index], values[index])
    if len(matches) != len(labels):
        return None
    items = [matches[tuple(label)] for label in requested]
    header = items[0][2]
    if operation == "lookup":
        return f"{labels[0]} — {header}: {items[0][3]} [1]", items
    scopes = {(item[1].metadata["document_id"], item[1].metadata["table_id"], item[2]) for item in items}
    # Accept only plain decimal cells. Currency suffixes, footnotes, locale-specific and missing
    # values require human review. Units stated by the shared column header are kept verbatim.
    if len(scopes) != 1 or any(not re.fullmatch(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", item[3])
                               or len(item[3]) > 18 for item in items):
        return None
    result = sum(Decimal(item[3].replace(",", "")) for item in items)
    if operation == "average":
        result = result / len(items)
    refs = " ".join(f"[{i}]" for i in range(1, len(items) + 1))
    return f"{operation.capitalize()} of {header} for {', '.join(labels)}: {result:f} {refs}", items
