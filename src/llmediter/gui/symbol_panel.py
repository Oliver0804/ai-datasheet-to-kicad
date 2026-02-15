"""Bottom-right panel: Symbol SVG preview."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from llmediter.gui.widgets.svg_viewer import SvgViewer


class SymbolPanel(QWidget):
    """Symbol preview panel showing rendered .kicad_sym as SVG."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._viewer = SvgViewer()
        self._title = QLabel("Symbol")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._setup_ui()

    @property
    def viewer(self) -> SvgViewer:
        return self._viewer

    def load_svg(self, svg_content: str) -> None:
        """Display symbol SVG content."""
        self._viewer.load_svg_content(svg_content)

    def clear(self) -> None:
        self._viewer.clear()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        layout.addWidget(self._title)
        layout.addWidget(self._viewer, stretch=1)
