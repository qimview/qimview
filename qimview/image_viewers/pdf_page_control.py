import os

from qimview.utils.qt_imports import QtCore, QtWidgets
from qimview.image_readers.pdf_reader import pdf_page_count


class PdfPageControl(QtWidgets.QWidget):
    pageChanged = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._filename = None
        self._page_counts = {}

        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QtWidgets.QLabel("Page", self))

        self._page_spin = QtWidgets.QSpinBox(self)
        self._page_spin.setRange(1, 1)
        self._page_spin.setKeyboardTracking(False)
        self._page_spin.valueChanged.connect(self._on_page_changed)
        layout.addWidget(self._page_spin)

        self._page_count_label = QtWidgets.QLabel("of 1", self)
        layout.addWidget(self._page_count_label)
        self.hide()

    @property
    def page_index(self):
        return self._page_spin.value() - 1

    def set_pdf(self, filename, page_index=0, refresh=False):
        if not isinstance(filename, (str, os.PathLike)) or os.path.splitext(filename)[1].lower() != ".pdf":
            self.clear_pdf()
            return False

        filename = os.path.abspath(filename)
        try:
            if refresh or filename not in self._page_counts:
                self._page_counts[filename] = pdf_page_count(filename)
            page_count = self._page_counts[filename]
        except RuntimeError as error:
            print(f"Failed to read PDF page count for {filename}: {error}")
            self.clear_pdf()
            return False

        page_index = min(max(page_index, 0), page_count - 1)
        self._filename = filename
        self._page_spin.blockSignals(True)
        self._page_spin.setRange(1, page_count)
        self._page_spin.setValue(page_index + 1)
        self._page_spin.blockSignals(False)
        self._page_count_label.setText(f"of {page_count}")
        self.show()
        return True

    def clear_pdf(self):
        self._filename = None
        self.hide()

    def _on_page_changed(self, page_number):
        if self._filename is not None:
            self.pageChanged.emit(page_number - 1)