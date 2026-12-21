"""Bounded local OCR and evidence-preserving table rows."""

from collections import defaultdict
from contextlib import closing
from csv import DictReader
from io import BytesIO, StringIO
from os import environ
import re
from subprocess import PIPE, CalledProcessError, TimeoutExpired, run
from threading import Lock
from time import monotonic, perf_counter

from langchain_core.documents import Document
from PIL import Image, ImageDraw, ImageOps

MAX_SCAN_PAGES = 12
MAX_EDGE = 2300
_raster_lock = Lock()


def tsv(image, timeout):
    data = BytesIO()
    image.save(data, format="PNG")
    result = run(["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "11", "tsv"],
                 input=data.getvalue(), stdout=PIPE, stderr=PIPE, timeout=timeout,
                 env={**environ, "OMP_THREAD_LIMIT": "1"}, check=True)
    return list(DictReader(StringIO(result.stdout.decode()), delimiter="\t"))


def ocr(image, deadline):
    image = ImageOps.grayscale(ImageOps.exif_transpose(image))
    image.thumbnail((MAX_EDGE, MAX_EDGE))
    best = [], 0, image
    for angle in (0, 90, 270, 180):
        seconds = min(7, deadline - monotonic())
        if seconds <= 0:
            break
        oriented = image if angle == 0 else image.rotate(angle, expand=True)
        try:
            words = [row for row in tsv(oriented, seconds) if row.get("text", "").strip()
                     and float(row["conf"]) >= 45]
        except TimeoutExpired:
            continue
        except CalledProcessError as exc:
            raise ValueError("Tesseract could not read the image. Check that English language data is installed.") from exc
        score = sum(sum(c.isalnum() for c in row["text"]) * float(row["conf"]) for row in words)
        if score > sum(sum(c.isalnum() for c in row["text"]) * float(row["conf"]) for row in best[0]):
            best = words, angle, oriented
        if angle == 0 and len(words) >= 8 and sum(float(row["conf"]) for row in words) / len(words) >= 83:
            break
    words, angle, oriented = best
    lines = defaultdict(list)
    for word in words:
        lines[tuple(word[key] for key in ("block_num", "par_num", "line_num"))].append(word)
    text, boxes = [], []
    for line in list(lines.values())[:250]:
        value = " ".join(word["text"] for word in line)
        x, y = min(int(word["left"]) for word in line), min(int(word["top"]) for word in line)
        right = max(int(word["left"]) + int(word["width"]) for word in line)
        bottom = max(int(word["top"]) + int(word["height"]) for word in line)
        text.append(value)
        boxes.append({"text": value, "bbox": [x, y, right, bottom]})
    return "\n".join(text), {"rotation": angle, "image_size": list(oriented.size),
                              "coordinate_space": "oriented_image_pixels", "text_locations": boxes}, words, oriented


def table_rows(rows, metadata, table_id, method, *, header_count=1, caption=None, bbox=None, first_row=1):
    rows = [[str(value).strip() if value is not None else None for value in row] for row in rows]
    if not rows:
        return []
    width = len(rows[0])
    headers = rows[:header_count]
    names = [" / ".join(dict.fromkeys(row[col] for row in headers if col < len(row) and row[col]))
             for col in range(width)]
    labeled = (width >= 2 and all(names) and len(set(name.casefold() for name in names)) == width
               and all(any(c.isalpha() for c in name) for name in names))
    chunks = []
    for number, row in enumerate(rows[header_count:], first_row + header_count):
        if not any(row):
            continue
        exact = labeled and len(row) == width and bool(row[0])
        text = " | ".join(f"{name}: {value}" for name, value in zip(names, row) if value) if exact else (
            " | ".join(value or "" for value in row))
        full = f"{caption}\n{text}" if caption else text
        if len(full) > 3600:
            exact = False
        chunks.append(Document(page_content=full, metadata={
            **metadata, "row": number, "table_id": table_id, "table_method": method,
            "table_headers": headers, "table_columns": names if labeled else [],
            "table_values": row, "table_caption": caption, "table_bbox": bbox, "table_exact": exact,
        }))
    return chunks


def native_tables(page, metadata):
    if len(page.edges) > 1800 or len(page.chars) > 40_000:
        return [], "PDF table extraction skipped on a dense page."
    results = []
    for index, table in enumerate(page.find_tables()[:12], 1):
        cells = table.extract()
        if len(cells) < 2 or not 2 <= len(cells[0]) <= 30:
            continue
        # Merged and missing geometric cells remain raw. Their column ownership is ambiguous.
        complete = not any(cell is None for row in cells for cell in row)
        caption_area = (table.bbox[0], max(page.bbox[1], table.bbox[1] - 42), table.bbox[2], table.bbox[1])
        caption = None
        if caption_area[1] < caption_area[3]:
            nearby = (page.crop(caption_area, strict=False).extract_text() or "").splitlines()
            caption = next((line for line in reversed(nearby) if re.match(r"^Table\s+\w+", line, re.I)), None)
        rows = table_rows(cells[:501], metadata, f"p{metadata['page']}-t{index}", "pdf_grid",
                          header_count=1 if complete else 0, caption=caption, bbox=list(table.bbox))
        results.extend(rows)
    return results, None


def scanned_grid(image, metadata, deadline):
    """Only map OCR words to a clearly ruled rectangular grid. OCR cells are preview-only."""
    import numpy as np

    dark = np.asarray(image) < 100
    xs, ys = np.flatnonzero(dark.any(axis=0)), np.flatnonzero(dark.any(axis=1))
    if len(xs) < 20 or len(ys) < 20:
        return []
    left, right, top, bottom = xs[0], xs[-1], ys[0], ys[-1]
    crop = dark[top:bottom + 1, left:right + 1]

    def runs(vector, origin):
        indexes = np.flatnonzero(vector > .72)
        if not len(indexes):
            return []
        return [origin + int(group.mean()) for group in np.split(indexes, np.where(np.diff(indexes) > 1)[0] + 1)]

    # Use long horizontal rules to find the vertical extent, excluding outside captions.
    ys = runs(crop.mean(axis=1), top)
    if not 3 <= len(ys) <= 50:
        return []
    xs = runs(dark[ys[0]:ys[-1] + 1, left:right + 1].mean(axis=0), left)
    if not 3 <= len(xs) <= 16 or any(b-a < 16 for axis in (xs, ys) for a, b in zip(axis, axis[1:])):
        return []
    if any(dark[y, xs[0]:xs[-1] + 1].mean() < .85 for y in ys):
        return []
    seconds = min(7, deadline - monotonic())
    if seconds <= 0:
        return []
    with image.copy() as clean:
        draw = ImageDraw.Draw(clean)
        for x in xs:
            draw.line((x, ys[0], x, ys[-1]), fill=255, width=7)
        for y in ys:
            draw.line((xs[0], y, xs[-1], y), fill=255, width=7)
        try:
            words = [word for word in tsv(clean, seconds) if word.get("text", "").strip()
                     and float(word["conf"]) >= 65]
        except (TimeoutExpired, CalledProcessError):
            return []
    rows = []
    for top, bottom in zip(ys, ys[1:]):
        row = []
        for left, right in zip(xs, xs[1:]):
            row.append(" ".join(word["text"] for word in words if
                                left < int(word["left"]) and int(word["left"]) + int(word["width"]) < right
                                and top < int(word["top"]) and int(word["top"]) + int(word["height"]) < bottom))
        rows.append(row)
    if not all(rows[0]) or not any(sum(bool(value) for value in row) >= 2 for row in rows[1:]):
        return []
    result = table_rows(rows, metadata, f"p{metadata['page']}-scan-t1", "ocr_grid",
                        bbox=[xs[0], ys[0], xs[-1], ys[-1]])
    for row in result:
        row.metadata["table_exact"] = False
    return result


def parse_visual(data, suffix, metadata, report, progress):
    import pdfplumber

    output = []
    deadline = monotonic() + 75

    def image_page(image, meta):
        report["scanned_pages"] += 1
        start = perf_counter()
        try:
            text, locations, _, oriented = ocr(image, deadline)
            tables = scanned_grid(oriented, {**meta, "extraction_method": "tesseract"}, deadline)
        except FileNotFoundError as exc:
            raise ValueError("Install local Tesseract with English language data to index scans.") from exc
        finally:
            report["ocr_ms"] += round((perf_counter() - start) * 1000, 1)
        if text:
            output.append(Document(page_content=text, metadata={**meta, **locations, "extraction_method": "tesseract"}))
        elif not tables:
            report["warnings"].append(f"Page {meta['page']}: OCR found no readable text.")
        if tables:
            report["warnings"].append(f"Page {meta['page']}: OCR table cells need visual review.")
            output.extend(tables)

    if suffix != ".pdf":
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > 16_000_000:
                raise ValueError("Image exceeds 16 million pixels.")
            progress(1, 1, True)
            image_page(image, {**metadata, "page": 1})
        return output

    import pypdfium2 as pdfium
    from pypdf import PdfReader

    with pdfplumber.open(BytesIO(data)) as layout:
        native = PdfReader(BytesIO(data))
        report["pages"] = len(native.pages)
        if len(native.pages) > 200:
            raise ValueError("PDF exceeds 200 pages.")
        renderer = None
        try:
            for number, (page, geometry) in enumerate(zip(native.pages, layout.pages), 1):
                meta = {**metadata, "page": number}
                text = page.extract_text() or ""
                characters = sum(c.isalnum() for c in text)
                image_area = any(img["width"] * img["height"] >= geometry.width * geometry.height * .35
                                 for img in geometry.images) if characters < 80 else False
                scan = characters == 0 or (image_area and characters < 80)
                progress(number, len(native.pages), scan)
                if text.strip():
                    output.append(Document(page_content=text, metadata={**meta, "extraction_method": "pdf_text"}))
                if scan:
                    if report["scanned_pages"] >= MAX_SCAN_PAGES or monotonic() >= deadline:
                        report["warnings"].append(f"Page {number}: OCR skipped after the document OCR limit.")
                    else:
                        try:
                            with _raster_lock:
                                if renderer is None:
                                    renderer = pdfium.PdfDocument(data)
                                with closing(renderer[number - 1]) as raster:
                                    scale = min(3, MAX_EDGE / max(raster.get_size()))
                                    with closing(raster.render(scale=scale)) as bitmap:
                                        image = bitmap.to_pil().copy()
                            with image:
                                image_page(image, meta)
                        except (ValueError, OSError) as exc:
                            report["warnings"].append(f"Page {number}: {exc}")
                            if "Tesseract" in str(exc):
                                report["ocr_error"] = str(exc)
                elif text.strip():
                    try:
                        tables, warning = native_tables(geometry, {**meta, "extraction_method": "pdf_text"})
                        output.extend(tables)
                        if warning:
                            report["warnings"].append(f"Page {number}: {warning}")
                    except (ValueError, TypeError, IndexError):
                        report["warnings"].append(f"Page {number}: table geometry could not be read; text retained.")
                geometry.close()
        finally:
            if renderer is not None:
                with _raster_lock:
                    renderer.close()
    return output
