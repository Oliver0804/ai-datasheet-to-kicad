"""PDF text, table, and image extraction using PyMuPDF + pdfplumber."""

from __future__ import annotations

import re
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber

from llmediter.core.exceptions import PdfExtractionError
from llmediter.core.models import PdfExtractionResult, TableData


# Keywords that suggest a page contains pinout information
_PINOUT_KEYWORDS = re.compile(
    r"pin\s*(out|assignment|description|function|name|number|config)",
    re.IGNORECASE,
)

# Keywords that suggest a page contains dimension/package information
_DIMENSION_KEYWORDS = re.compile(
    r"(package\s*(information|outline|dimension|drawing|specification|thermal)"
    r"|dimension|mechanical\s*(drawing|specification|data)"
    r"|outline\s*drawing|land\s*pattern|footprint"
    r"|recommended\s*(land|pcb|pad)"
    r"|WLP|WLCSP|BGA|CSP|bump\s*(layout|pitch|diagram)"
    r"|die\s*size|ball\s*(map|pitch|diameter)"
    r"|solder\s*(ball|pad)|package\s*mark)",
    re.IGNORECASE,
)

# Keywords that suggest a page contains a typical application circuit
_APPLICATION_KEYWORDS = re.compile(
    r"(typical\s*application|application\s*(circuit|schematic|diagram|information)"
    r"|reference\s*(design|schematic|circuit)"
    r"|design\s*example|evaluation\s*circuit"
    r"|simplified\s*schematic)",
    re.IGNORECASE,
)


def extract_pdf(path: str) -> PdfExtractionResult:
    """Extract text, tables, and identify key pages from a PDF."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise PdfExtractionError(f"PDF file not found: {path}")

    full_text_parts: list[str] = []
    tables: list[TableData] = []
    pinout_pages: list[int] = []
    dimension_pages: list[int] = []
    application_pages: list[int] = []
    page_images: dict[int, bytes] = {}

    # Use pdfplumber for table extraction
    try:
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_text = page.extract_text() or ""
                full_text_parts.append(page_text)

                # Detect pinout pages
                if _PINOUT_KEYWORDS.search(page_text):
                    pinout_pages.append(page_num)

                # Detect dimension pages
                if _DIMENSION_KEYWORDS.search(page_text):
                    dimension_pages.append(page_num)

                # Detect application circuit pages
                if _APPLICATION_KEYWORDS.search(page_text):
                    application_pages.append(page_num)

                # Extract tables
                page_tables = page.extract_tables() or []
                for table in page_tables:
                    if not table or len(table) < 2:
                        continue
                    headers = [str(cell or "") for cell in table[0]]
                    rows = [
                        [str(cell or "") for cell in row]
                        for row in table[1:]
                        if any(cell for cell in row)
                    ]
                    if rows:
                        tables.append(TableData(
                            page_number=page_num,
                            headers=headers,
                            rows=rows,
                        ))
    except Exception as e:
        raise PdfExtractionError(f"Failed to parse PDF with pdfplumber: {e}") from e

    # Use PyMuPDF to render key pages as images (for multimodal AI)
    try:
        doc = fitz.open(path)
        total_pages = len(doc)

        # Render pinout, dimension, AND application pages as PNG for AI
        important_pages = set(pinout_pages + dimension_pages + application_pages)
        for page_num in important_pages:
            page = doc[page_num]
            mat = fitz.Matrix(2.0, 2.0)  # 144 DPI
            pix = page.get_pixmap(matrix=mat)
            page_images[page_num] = pix.tobytes("png")

        doc.close()
    except Exception as e:
        raise PdfExtractionError(f"Failed to render PDF with PyMuPDF: {e}") from e

    return PdfExtractionResult(
        full_text="\n\n".join(full_text_parts),
        tables=tables,
        pinout_pages=pinout_pages,
        dimension_pages=dimension_pages,
        application_pages=application_pages,
        page_images=page_images,
        total_pages=total_pages,
        pdf_path=path,
    )
