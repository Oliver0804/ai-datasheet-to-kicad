"""PDF page viewer widget using PyMuPDF for rendering."""

from __future__ import annotations

import fitz  # PyMuPDF
from PySide6.QtCore import Qt, Signal, QRectF
from PySide6.QtGui import QImage, QPixmap, QPainter, QWheelEvent, QColor, QPen
from PySide6.QtWidgets import (
    QGraphicsView,
    QGraphicsScene,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QWidget,
)


class PdfViewer(QGraphicsView):
    """Scrollable, zoomable PDF page viewer."""

    page_changed = Signal(int, int)  # (current_page, total_pages)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        self._doc: fitz.Document | None = None
        self._current_page: int = 0
        self._zoom: float = 1.5  # DPI multiplier for clarity
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._highlight_items: list[QGraphicsRectItem] = []

    @property
    def current_page(self) -> int:
        return self._current_page

    @property
    def total_pages(self) -> int:
        if self._doc is None:
            return 0
        return len(self._doc)

    def load_pdf(self, path: str) -> None:
        """Load a PDF file and display the first page."""
        self._doc = fitz.open(path)
        self._current_page = 0
        self._render_page()

    def go_to_page(self, page_num: int) -> None:
        """Navigate to a specific page (0-indexed)."""
        if self._doc is None:
            return
        page_num = max(0, min(page_num, len(self._doc) - 1))
        self._current_page = page_num
        self._render_page()

    def next_page(self) -> None:
        self.go_to_page(self._current_page + 1)

    def prev_page(self) -> None:
        self.go_to_page(self._current_page - 1)

    def get_page_image(self, page_num: int, dpi: int = 150) -> bytes:
        """Get a page rendered as PNG bytes (for AI analysis)."""
        if self._doc is None:
            return b""
        page = self._doc[page_num]
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat)
        return pix.tobytes("png")

    def highlight_region(self, x: float, y: float, w: float, h: float) -> None:
        """Add a highlight rectangle on the current page (in PDF coordinates)."""
        scale = self._zoom * 72 / 72  # fitz uses 72 DPI base
        rect_item = QGraphicsRectItem(
            QRectF(x * scale, y * scale, w * scale, h * scale)
        )
        rect_item.setPen(QPen(QColor(255, 165, 0, 200), 2))
        rect_item.setBrush(QColor(255, 165, 0, 50))
        self._scene.addItem(rect_item)
        self._highlight_items.append(rect_item)

    def clear_highlights(self) -> None:
        """Remove all highlight rectangles."""
        for item in self._highlight_items:
            self._scene.removeItem(item)
        self._highlight_items.clear()

    def zoom_in(self) -> None:
        self.scale(1.25, 1.25)

    def zoom_out(self) -> None:
        self.scale(1 / 1.25, 1 / 1.25)

    def fit_page(self) -> None:
        """Fit the current page to the viewport."""
        if self._scene.sceneRect().isNull():
            return
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Scroll wheel to zoom, Ctrl+wheel to scroll."""
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(event)
        else:
            factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.scale(factor, factor)

    def _render_page(self) -> None:
        """Render the current page to the scene."""
        if self._doc is None:
            return

        self.clear_highlights()
        page = self._doc[self._current_page]
        mat = fitz.Matrix(self._zoom, self._zoom)
        pix = page.get_pixmap(matrix=mat)

        img = QImage(pix.samples, pix.width, pix.height, pix.stride, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(img)

        self._scene.clear()
        self._highlight_items.clear()
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

        self.page_changed.emit(self._current_page, len(self._doc))
