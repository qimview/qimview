from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtPdf import QPdfDocument
from PySide6.QtGui import QImage, QPainter

from qimview.utils.viewer_image import ImageFormat, ViewerImage


PDF_RENDER_DPI = 150


def read_pdf(pdf_filename, image_buffer=None, read_size='full', use_RGB=True,
             verbose=False):
    """Render the first page of a PDF as a ViewerImage.

    The image reader interface is file based, so PDF files are represented by
    their first page, just like a single-page image file.
    """
    del image_buffer, verbose

    document = QPdfDocument()
    status = document.load(pdf_filename)
    if status != QPdfDocument.Error.None_ or document.pageCount() == 0:
        raise RuntimeError(f"Failed to load PDF file: {pdf_filename}")

    point_size = document.pagePointSize(0)
    scale = {'full': 1, '1/2': 2, '1/4': 4, '1/8': 8}[read_size]
    dpi_scale = PDF_RENDER_DPI / 72
    width = max(1, round(point_size.width() * dpi_scale / scale))
    height = max(1, round(point_size.height() * dpi_scale / scale))
    rendered = document.render(0, QSize(width, height))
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
