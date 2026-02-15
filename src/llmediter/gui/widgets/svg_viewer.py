"""Zoomable SVG viewer widget with optional measurement grid."""

from __future__ import annotations

import re

from PySide6.QtCore import Qt, QByteArray, QRectF
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QWheelEvent
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtSvgWidgets import QGraphicsSvgItem
from PySide6.QtWidgets import (
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)


class SvgViewer(QGraphicsView):
    """Zoomable, pannable SVG viewer for KiCad preview.

    Features:
    - Scroll wheel to zoom (no Ctrl needed)
    - Drag to pan
    - Optional mm-scale grid overlay with correct unit detection
    - Fit-to-view on first load (not on every resize)
    """

    def __init__(self, parent: QWidget | None = None, show_grid: bool = False) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setBackgroundBrush(QColor(40, 40, 40))

        self._svg_item: QGraphicsSvgItem | None = None
        self._renderer: QSvgRenderer | None = None
        self._show_grid = show_grid
        self._needs_fit = False  # Only fit on first load
        self._vb_scale = 1.0  # viewBox units per mm (1.0 = viewBox in mm)

    def load_svg_content(self, svg_content: str) -> None:
        """Load SVG from string content."""
        self._scene.clear()
        self._svg_item = None

        data = QByteArray(svg_content.encode("utf-8"))
        self._renderer = QSvgRenderer(data)
        if not self._renderer.isValid():
            return

        self._vb_scale = _parse_vb_scale(svg_content)

        self._svg_item = QGraphicsSvgItem()
        self._svg_item.setSharedRenderer(self._renderer)
        self._scene.addItem(self._svg_item)

        # Add grid lines if enabled
        if self._show_grid:
            self._draw_grid()

        self._scene.setSceneRect(self._svg_item.boundingRect())
        self._needs_fit = True
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def load_svg_file(self, path: str) -> None:
        """Load SVG from a file path."""
        try:
            with open(path, encoding="utf-8") as f:
                self.load_svg_content(f.read())
        except OSError:
            pass

    def clear(self) -> None:
        """Clear the SVG display."""
        self._scene.clear()
        self._svg_item = None
        self._needs_fit = False

    def fit_view(self) -> None:
        """Fit the current SVG content to the view."""
        if self._svg_item is not None:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Scroll wheel to zoom (no modifier needed)."""
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)
        event.accept()

    def resizeEvent(self, event) -> None:
        """Only fit on first display, not on every resize."""
        super().resizeEvent(event)
        if self._needs_fit and self._svg_item is not None:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self._needs_fit = False

    def _draw_grid(self) -> None:
        """Draw mm-scale grid lines behind the SVG content."""
        if self._svg_item is None:
            return

        bounds = self._svg_item.boundingRect()
        if bounds.isEmpty():
            return

        scale = self._vb_scale  # viewBox units per mm

        # Content size in mm
        content_mm = max(bounds.width(), bounds.height()) / scale
        if content_mm <= 0:
            return

        # Choose grid spacing in mm based on actual content size
        if content_mm < 20:
            grid_mm = 1.0
            sub_grid_mm = 0.5
        elif content_mm < 100:
            grid_mm = 5.0
            sub_grid_mm = 1.0
        else:
            grid_mm = 10.0
            sub_grid_mm = 5.0

        # Convert mm spacing to viewBox units
        grid_vb = grid_mm * scale
        sub_grid_vb = sub_grid_mm * scale

        # Grid pens (line width scaled to viewBox units)
        sub_pen = QPen(QColor(60, 60, 60), 0.02 * scale)
        main_pen = QPen(QColor(80, 80, 80), 0.04 * scale)
        label_color = QColor(120, 120, 120)

        # Expand grid beyond SVG bounds
        margin = grid_vb * 2
        x_start = (bounds.left() // grid_vb - 1) * grid_vb - margin
        x_end = (bounds.right() // grid_vb + 2) * grid_vb + margin
        y_start = (bounds.top() // grid_vb - 1) * grid_vb - margin
        y_end = (bounds.bottom() // grid_vb + 2) * grid_vb + margin

        # Draw sub-grid lines
        x = x_start
        while x <= x_end:
            self._scene.addLine(x, y_start, x, y_end, sub_pen)
            x += sub_grid_vb
        y = y_start
        while y <= y_end:
            self._scene.addLine(x_start, y, x_end, y, sub_pen)
            y += sub_grid_vb

        # Draw main grid lines with mm labels
        font = QFont("sans-serif")
        font.setPointSizeF(grid_vb * 0.3)

        x = x_start
        while x <= x_end:
            self._scene.addLine(x, y_start, x, y_end, main_pen)
            mm_val = x / scale
            label = self._scene.addText(f"{mm_val:.1f}", font)
            label.setDefaultTextColor(label_color)
            label.setPos(x + 0.1 * scale, y_start + 0.1 * scale)
            label.setZValue(-1)
            x += grid_vb

        y = y_start
        while y <= y_end:
            self._scene.addLine(x_start, y, x_end, y, main_pen)
            y += grid_vb

        # Scale bar at bottom-right
        bar_y = y_end - grid_vb
        bar_x = x_end - grid_vb * 3
        bar_pen = QPen(QColor(200, 200, 200), 0.08 * scale)
        self._scene.addLine(bar_x, bar_y, bar_x + grid_vb, bar_y, bar_pen)
        # End ticks
        tick = grid_vb * 0.15
        self._scene.addLine(bar_x, bar_y - tick, bar_x, bar_y + tick, bar_pen)
        self._scene.addLine(
            bar_x + grid_vb, bar_y - tick, bar_x + grid_vb, bar_y + tick, bar_pen
        )
        bar_label = self._scene.addText(f"{grid_mm:.0f}mm", font)
        bar_label.setDefaultTextColor(QColor(200, 200, 200))
        bar_label.setPos(bar_x + grid_vb * 0.2, bar_y + 0.1 * scale)
        bar_label.setZValue(-1)


def _parse_vb_scale(svg_content: str) -> float:
    """Determine viewBox units per mm from SVG attributes.

    Parses the SVG's viewBox width and the width attribute (in mm) to
    calculate how many viewBox units correspond to 1 mm.
    Returns 1.0 if both use the same unit system (viewBox is in mm).
    """
    vb_match = re.search(
        r'viewBox="([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)"',
        svg_content,
    )
    if not vb_match:
        return 1.0

    vb_w = float(vb_match.group(3))
    if vb_w <= 0:
        return 1.0

    # Try width in mm
    w_match = re.search(r'width="([\d.]+)\s*mm"', svg_content)
    if w_match:
        width_mm = float(w_match.group(1))
        if width_mm > 0:
            return vb_w / width_mm

    # Try width in inches (some older KiCad exports)
    w_match = re.search(r'width="([\d.]+)\s*in"', svg_content)
    if w_match:
        width_in = float(w_match.group(1))
        if width_in > 0:
            width_mm = width_in * 25.4
            return vb_w / width_mm

    # No unit suffix — assume viewBox is in mm
    return 1.0
