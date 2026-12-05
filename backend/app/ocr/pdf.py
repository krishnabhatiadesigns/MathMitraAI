from __future__ import annotations

import math

import fitz

MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 10
MAX_RENDERED_IMAGE_BYTES = 10 * 1024 * 1024
MAX_RENDERED_PIXELS = 60_000_000
PDF_RENDER_DPI = 200


class PDFInputError(ValueError):
    pass


class PDFLimitError(PDFInputError):
    pass


def render_pdf_pages(pdf_bytes: bytes) -> list[bytes]:
    if not pdf_bytes:
        raise PDFInputError("The uploaded PDF is empty.")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise PDFLimitError("The uploaded PDF must be 20 MB or smaller.")

    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except (fitz.FileDataError, RuntimeError) as exc:
        raise PDFInputError("The uploaded file is not a readable PDF.") from exc

    try:
        if document.needs_pass:
            raise PDFInputError("Password-protected PDFs are not supported.")
        if document.page_count == 0:
            raise PDFInputError("The PDF contains no pages.")
        if document.page_count > MAX_PDF_PAGES:
            raise PDFLimitError(
                f"The PDF has {document.page_count} pages; upload at most "
                f"{MAX_PDF_PAGES} pages at a time."
            )

        scale = PDF_RENDER_DPI / 72
        pages: list[bytes] = []
        for page_number, page in enumerate(document, start=1):
            width = math.ceil(page.rect.width * scale)
            height = math.ceil(page.rect.height * scale)
            if width <= 0 or height <= 0 or width * height > MAX_RENDERED_PIXELS:
                raise PDFLimitError(
                    f"PDF page {page_number} exceeds the allowed render resolution."
                )
            pixmap = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale),
                alpha=False,
                annots=False,
            )
            image_bytes = pixmap.tobytes("png")
            if len(image_bytes) > MAX_RENDERED_IMAGE_BYTES:
                raise PDFLimitError(
                    f"Rendered PDF page {page_number} exceeds 10 MB."
                )
            pages.append(image_bytes)
        return pages
    finally:
        document.close()
