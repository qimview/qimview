from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtPdf import QPdfDocument
from PySide6.QtGui import QImage, QPainter

from qimview.utils.viewer_image import ImageFormat, ViewerImage


PDF_RENDER_DPI = 150


def _load_pdf_document(pdf_filename):
    document = QPdfDocument()
    status = document.load(pdf_filename)
    if status != QPdfDocument.Error.None_ or document.pageCount() == 0:
        raise RuntimeError(f"Failed to load PDF file: {pdf_filename}")
    return document


def pdf_page_count(pdf_filename):
    """Return the number of pages in a PDF file."""
    return _load_pdf_document(pdf_filename).pageCount()


def read_pdf(pdf_filename, image_buffer=None, read_size='full', use_RGB=True,
             verbose=False, page=0):
    """Render one zero-based PDF page as a ViewerImage."""
    del image_buffer, verbose

    document = _load_pdf_document(pdf_filename)
    if page < 0 or page >= document.pageCount():
        raise IndexError(
            f"PDF page index {page} is out of range for {pdf_filename} "
            f"(page count: {document.pageCount()})"
        )

    point_size = document.pagePointSize(page)
    scale = {'full': 1, '1/2': 2, '1/4': 4, '1/8': 8}[read_size]
    dpi_scale = PDF_RENDER_DPI / 72
    width = max(1, round(point_size.width() * dpi_scale / scale))
    height = max(1, round(point_size.height() * dpi_scale / scale))
    rendered = document.render(page, QSize(width, height))
    if rendered.isNull():
        raise RuntimeError(f"Failed to render PDF file: {pdf_filename}")

    # PDF pages may contain transparent regions. Composite them onto white
    # before dropping the alpha channel, otherwise transparent pixels become
    # black in the RGB image.
    composited = QImage(rendered.size(), QImage.Format.Format_RGB32)
    composited.fill(Qt.GlobalColor.white)
    painter = QPainter(composited)
    painter.drawImage(0, 0, rendered)
    painter.end()
    rendered = composited
    rendered = rendered.convertToFormat(QImage.Format.Format_RGB888)
    width = rendered.width()
    height = rendered.height()
    stride = rendered.bytesPerLine()
    data = np.frombuffer(
        rendered.constBits(), dtype=np.uint8, count=stride * height
    ).reshape(height, stride)[:, :width * 3].reshape(height, width, 3).copy()
    if not use_RGB:
        data = data[:, :, ::-1]

    return ViewerImage(
        data,
        precision=8,
        downscale=scale,
        channels=ImageFormat.CH_RGB if use_RGB else ImageFormat.CH_BGR,
    )


def pdf_supported_formats():
    return ['.pdf']
