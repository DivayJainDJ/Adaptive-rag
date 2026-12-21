"""Parse and index uploaded documents locally."""

from hashlib import sha256
from decimal import Decimal
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from docx import Document as WordDocument
from fastapi import HTTPException
from langchain_core.documents import Document
from openpyxl import load_workbook
from docx.table import Table
from docx.oxml.ns import qn

from src.rag.chunking import Chunking, configured_chunks
from pypdf import PdfReader

from src.rag.document_intelligence import table_rows
from src.rag.retriever_setup import add_passages
from src.rag.table_lookup import _read_csv

MAX_DOCUMENT_BYTES = 8 * 1024 * 1024
FILE_TYPES = {
    ".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown", ".csv": "text/csv",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def uploaded_document_id(filename: str, data: bytes) -> str:
    return sha256(filename.encode() + b"\0" + data).hexdigest()


def parse_document(filename: str, file_bytes: bytes, metadata: dict, report=None, progress=None) -> list[Document]:
    suffix = Path(filename).suffix.lower()
    source = BytesIO(file_bytes)
    report = report if report is not None else {}
    report.update(ocr_ms=0, scanned_pages=0, warnings=[], pages=1)
    try:
        if suffix == ".pdf":
            reader = PdfReader(source)
            report["pages"] = len(reader.pages)
            if report["pages"] > 200:
                raise ValueError("PDFs may contain up to 200 pages.")
            pages = []
            for number, page in enumerate(reader.pages, 1):
                if progress:
                    progress(number, report["pages"], False)
                content = page.extract_text() or ""
                if content.strip():
                    pages.append(Document(page_content=content, metadata={
                        **metadata, "page": number, "extraction_method": "pdf_text",
                    }))
            if not pages:
                raise ValueError("This PDF has no extractable text. Upload a text-based PDF.")
            skipped = report["pages"] - len(pages)
            if skipped:
                report["warnings"].append(f"{skipped} PDF page(s) had no embedded text and were skipped.")
        elif suffix == ".csv":
            columns, rows, _ = _read_csv(file_bytes)
            pages = []
            for number, *values in rows:
                pages.extend(table_rows([columns, values], metadata, "csv-1", "csv", first_row=number - 1))
        elif suffix in {".docx", ".xlsx"}:
            with ZipFile(source) as archive:
                if sum(item.file_size for item in archive.infolist()) > 32 * 1024 * 1024:
                    raise ValueError("Expanded Office file exceeds 32 MiB.")
            source.seek(0)
            if suffix == ".docx":
                section = None
                pages = []
                caption = None
                table_index = 0
                for block in WordDocument(source).iter_inner_content():
                    if isinstance(block, Table):
                        table_index += 1
                        if len(block.rows) > 1000 or len(block.columns) > 40:
                            report["warnings"].append(f"DOCX table {table_index} exceeds the row or column limit.")
                            continue
                        cells = [[cell.text for cell in row.cells] for row in block.rows]
                        explicit = 0
                        for row in block.rows:
                            if row._tr.find(".//" + qn("w:tblHeader")) is None:
                                break
                            explicit += 1
                        # python-docx repeats the anchor of a merged header across the covered columns.
                        # Merged or offset data rows retain raw cells but cannot support exact lookups.
                        rows = table_rows(cells, {**metadata, "section": section}, f"docx-t{table_index}", "docx",
                                          header_count=explicit or (1 if len(cells) > 1 else 0), caption=caption)
                        merged_data = {i for i, row in enumerate(block.rows, 1)
                                       if len({cell._tc for cell in row.cells}) != len(row.cells)
                                       or row.grid_cols_before or row.grid_cols_after}
                        for row in rows:
                            if row.metadata["row"] in merged_data:
                                row.metadata["table_exact"] = False
                        pages.extend(rows)
                        caption = None
                    else:
                        if block.style and block.style.name.startswith("Heading"):
                            section = block.text
                        if block.text.strip():
                            pages.append(Document(page_content=block.text, metadata={**metadata, "section": section}))
                            caption = block.text if (block.style and block.style.name == "Caption") else None
            else:
                workbook = load_workbook(source, read_only=True, data_only=True, keep_links=False)
                try:
                    pages = []
                    for index, sheet in enumerate(workbook, 1):
                        cells, formats, uncertain = [], [], set()
                        for number, row in enumerate(sheet.iter_rows(), start=1):
                            if number > 10_000 or len(row) > 100:
                                raise ValueError("Worksheet exceeds 10,000 rows or 100 columns.")
                            values, row_formats = [], []
                            for cell in row:
                                value = cell.value
                                fmt = getattr(cell, "number_format", None)
                                row_formats.append(fmt)
                                if isinstance(value, (float, int)) and not isinstance(value, bool) and fmt:
                                    if re.fullmatch(r"0(?:\.0+)?%", fmt):
                                        decimals = len(fmt.split(".")[-1].rstrip("%")) if "." in fmt else 0
                                        value = f"{Decimal(str(value)) * 100:.{decimals}f}%"
                                    elif fmt != "General" and not re.fullmatch(r"#,##0(?:\.0+)?|0(?:\.0+)?", fmt):
                                        uncertain.add(number)
                                values.append(value)
                            formats.append(row_formats)
                            cells.append(values)
                        header = 1 if len(cells) > 1 and all(isinstance(value, str) and value.strip()
                                                             for value in cells[0]) else 0
                        rows = table_rows(cells, {**metadata, "sheet": sheet.title}, f"sheet-{index}", "xlsx",
                                          header_count=header)
                        for row in rows:
                            number = row.metadata["row"]
                            row.metadata["table_formats"] = formats[number - 1]
                            if number in uncertain:
                                row.metadata["table_exact"] = False
                        if uncertain:
                            report["warnings"].append(f"Worksheet {sheet.title}: custom number formats need review.")
                        pages.extend(rows)
                finally:
                    workbook.close()
        elif suffix == ".md":
            from re import split

            pages = [Document(page_content=section, metadata={
                **metadata, "section": section.lstrip("# ").splitlines()[0],
            }) for section in split(r"(?m)(?=^#{1,6}\s)", file_bytes.decode("utf-8-sig")) if section.strip()]
        else:
            pages = [Document(page_content=file_bytes.decode("utf-8-sig"), metadata=metadata)]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not read the {suffix} file.") from exc
    if sum(len(page.page_content) for page in pages) > 2_000_000:
        raise HTTPException(status_code=422, detail="Extracted text exceeds 2 million characters.")
    if not any(page.page_content.strip() for page in pages):
        raise HTTPException(status_code=422, detail=report.get("ocr_error") or
                            (report["warnings"][0] if report["warnings"] else "The file contains no extractable text."))
    report["table_count"] = len({page.metadata["table_id"] for page in pages if "table_id" in page.metadata})
    report["methods"] = sorted({page.metadata.get("table_method") or page.metadata.get("extraction_method", suffix[1:])
                                for page in pages})
    return pages


def chunk_document(pages: list[Document], config: Chunking | None = None) -> list[Document]:
    tables = [page for page in pages if page.metadata.get("table_id")]
    chunks = configured_chunks([page for page in pages if not page.metadata.get("table_id")], config or Chunking())
    for page in tables:
        if len(page.page_content) <= 3600:
            chunks.append(page)
        else:
            # Large cells stay searchable without repeating the entire structured row in metadata.
            base = {key: value for key, value in page.metadata.items()
                    if key not in {"table_values", "table_headers", "table_columns"}}
            chunks.extend(configured_chunks([Document(page_content=page.page_content, metadata=base)], config or Chunking()))
    if not chunks:
        raise HTTPException(status_code=422, detail="The file contains no extractable text.")
    return chunks


def upload_document(library: Path, filename: str, file_bytes: bytes) -> dict:
    filename = Path(filename).name
    if Path(filename).suffix.lower() not in FILE_TYPES:
        raise HTTPException(status_code=400, detail="Unsupported document type.")
    if len(file_bytes) > MAX_DOCUMENT_BYTES:
        raise HTTPException(status_code=413, detail="Documents must be at most 8 MiB.")
    document_id = uploaded_document_id(filename, file_bytes)
    chunks = chunk_document(parse_document(filename, file_bytes, {"source": filename, "document_id": document_id}))
    ids = [f"{document_id}:{number}" for number in range(len(chunks))]
    return {"added": add_passages(library, chunks, ids), "document": {"id": document_id, "name": filename}}
