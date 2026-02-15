"""Left panel: PDF viewer with page navigation."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from llmediter.gui.widgets.pdf_viewer import PdfViewer


class PdfPanel(QWidget):
    """PDF viewer panel with page navigation controls."""

    pdf_loaded = Signal(str)  # emits file path

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._viewer = PdfViewer()
        self._page_label = QLabel("No PDF loaded")
        self._page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._setup_ui()

    @property
    def viewer(self) -> PdfViewer:
        return self._viewer

    def load_pdf(self, path: str) -> None:
        """Load and display a PDF file."""
        self._viewer.load_pdf(path)
        self._update_page_label()
        self.pdf_loaded.emit(path)

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        layout.addWidget(self._viewer, stretch=1)

        # Navigation + zoom bar
        nav_layout = QHBoxLayout()

        btn_zoom_out = QPushButton("-")
        btn_zoom_out.setFixedWidth(30)
        btn_zoom_out.setToolTip("Zoom out")
        btn_zoom_out.clicked.connect(self._viewer.zoom_out)

        btn_zoom_in = QPushButton("+")
        btn_zoom_in.setFixedWidth(30)
        btn_zoom_in.setToolTip("Zoom in")
        btn_zoom_in.clicked.connect(self._viewer.zoom_in)

        btn_fit = QPushButton("Fit")
        btn_fit.setFixedWidth(40)
        btn_fit.setToolTip("Fit to page")
        btn_fit.clicked.connect(self._viewer.fit_page)

        btn_prev = QPushButton("<")
        btn_prev.setFixedWidth(30)
        btn_prev.clicked.connect(self._on_prev)

        btn_next = QPushButton(">")
        btn_next.setFixedWidth(30)
        btn_next.clicked.connect(self._on_next)

        nav_layout.addWidget(btn_zoom_out)
        nav_layout.addWidget(btn_zoom_in)
        nav_layout.addWidget(btn_fit)
        nav_layout.addStretch()
        nav_layout.addWidget(btn_prev)
        nav_layout.addWidget(self._page_label)
        nav_layout.addWidget(btn_next)
        nav_layout.addStretch()

        layout.addLayout(nav_layout)

    def _on_prev(self) -> None:
        self._viewer.prev_page()
        self._update_page_label()

    def _on_next(self) -> None:
        self._viewer.next_page()
        self._update_page_label()

    def _update_page_label(self) -> None:
        total = self._viewer.total_pages
        if total == 0:
            self._page_label.setText("No PDF loaded")
        else:
            self._page_label.setText(f"{self._viewer.current_page + 1} / {total}")
