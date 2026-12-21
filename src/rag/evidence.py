"""Preserve explicit table structure without guessing at flattened PDF columns."""

import re


def aligned_table(text):
    """Return a bounded prompt view only for a clear pipe or tab delimited grid."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for separator in ("|", "\t"):
        if len(lines) < 2 or any(separator not in line for line in lines):
            continue
        grid = [[cell.strip() for cell in line.strip(separator).split(separator)] for line in lines]
        headers, *rows = grid
        if any(not header or len(header) > 65 for header in headers) or len(headers) < 2:
            continue
        if not any(any(character.isalpha() for character in header) for header in headers):
            continue
        rows = [row for row in rows if not all(re.fullmatch(r":?-{2,}:?", cell) for cell in row)]
        if (not rows or len(rows) > 12 or any(len(row) != len(headers) or not all(row) for row in rows)
                or not any(any(re.search(r"\d", cell) for cell in row[1:]) for row in rows)):
            continue
        return {"columns": headers, "rows": rows}
    return None


def prompt_source(key, cite):
    excerpt = cite["excerpt"]
    table = aligned_table(excerpt)
    return {"id": key, "table": table} if table else {"id": key, "text": excerpt}
