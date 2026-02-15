"""Top-right panel: Footprint SVG preview."""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from llmediter.generators.footprint_gen import FootprintTuning
from llmediter.gui.widgets.svg_viewer import SvgViewer


class FootprintPanel(QWidget):
    """Footprint preview panel showing rendered .kicad_mod as SVG."""

    tuning_changed = Signal(object)  # emits FootprintTuning

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._viewer = SvgViewer(show_grid=True)
        self._title = QLabel("Footprint")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._tuning = FootprintTuning()
        self._target_combo = QComboBox()
        self._pad_combo = QComboBox()
        self._status = QLabel("")
        self._reset_btn = QPushButton("Reset Tune")
        self._setup_ui()
        self._viewer.viewport().installEventFilter(self)

    @property
    def viewer(self) -> SvgViewer:
        return self._viewer

    def load_svg(self, svg_content: str) -> None:
        """Display footprint SVG content."""
        self._viewer.load_svg_content(svg_content)

    def clear(self) -> None:
        self._viewer.clear()

    def set_pad_numbers(self, pad_numbers: list[str]) -> None:
        """Update selectable pad list for single-pad tuning."""
        current = self._pad_combo.currentText()
        self._pad_combo.blockSignals(True)
        self._pad_combo.clear()
        for num in pad_numbers:
            self._pad_combo.addItem(num)
        idx = self._pad_combo.findText(current)
        if idx >= 0:
            self._pad_combo.setCurrentIndex(idx)
        self._pad_combo.blockSignals(False)
        self._update_status()

    def set_tuning(self, tuning: FootprintTuning) -> None:
        """Set tuning state from caller and refresh status label."""
        self._tuning = FootprintTuning(
            all_pad_scale=tuning.all_pad_scale,
            per_pad_scale=dict(tuning.per_pad_scale),
            silk_scale=tuning.silk_scale,
            fab_scale=tuning.fab_scale,
            courtyard_scale=tuning.courtyard_scale,
        )
        self._update_status()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if watched is self._viewer.viewport() and event.type() == QEvent.Type.Wheel:
            mode = str(self._target_combo.currentData() or "zoom")
            if mode == "zoom":
                return False  # keep default zoom behavior
            delta = event.angleDelta().y()
            if delta == 0:
                event.accept()
                return True
            steps = max(1, abs(delta) // 120)
            base = 1.02
            factor = (base ** steps) if delta > 0 else (1.0 / (base ** steps))
            self._apply_tuning_factor(factor)
            event.accept()
            return True
        return super().eventFilter(watched, event)

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        layout.addWidget(self._title)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(4)

        self._target_combo.addItem("Wheel: Zoom", "zoom")
        self._target_combo.addItem("Wheel: All Pads", "all_pads")
        self._target_combo.addItem("Wheel: Single Pad", "single_pad")
        self._target_combo.addItem("Wheel: Silk", "silk")
        self._target_combo.addItem("Wheel: Fab", "fab")
        self._target_combo.addItem("Wheel: Courtyard", "courtyard")
        self._target_combo.currentIndexChanged.connect(self._on_target_changed)
        controls.addWidget(self._target_combo, stretch=2)

        self._pad_combo.setEnabled(False)
        self._pad_combo.setMinimumWidth(90)
        self._pad_combo.currentIndexChanged.connect(self._update_status)
        controls.addWidget(self._pad_combo, stretch=1)

        self._reset_btn.clicked.connect(self._on_reset_tuning)
        controls.addWidget(self._reset_btn)

        layout.addLayout(controls)

        self._status.setStyleSheet("color: #999; font-size: 11px;")
        layout.addWidget(self._status)
        layout.addWidget(self._viewer, stretch=1)
        self._update_status()

    def _on_target_changed(self, _index: int) -> None:
        is_single = str(self._target_combo.currentData() or "") == "single_pad"
        self._pad_combo.setEnabled(is_single)
        self._update_status()

    def _on_reset_tuning(self) -> None:
        self._tuning = FootprintTuning()
        self._emit_tuning_changed()
        self._update_status()

    def _apply_tuning_factor(self, factor: float) -> None:
        target = str(self._target_combo.currentData() or "zoom")
        if target == "all_pads":
            self._tuning.all_pad_scale = self._bounded(self._tuning.all_pad_scale * factor)
        elif target == "single_pad":
            pad_num = self._pad_combo.currentText().strip()
            if not pad_num:
                return
            current = self._tuning.per_pad_scale.get(pad_num, 1.0)
            value = self._bounded(current * factor)
            if abs(value - 1.0) < 0.001:
                self._tuning.per_pad_scale.pop(pad_num, None)
            else:
                self._tuning.per_pad_scale[pad_num] = value
        elif target == "silk":
            self._tuning.silk_scale = self._bounded(self._tuning.silk_scale * factor)
        elif target == "fab":
            self._tuning.fab_scale = self._bounded(self._tuning.fab_scale * factor)
        elif target == "courtyard":
            self._tuning.courtyard_scale = self._bounded(self._tuning.courtyard_scale * factor)
        else:
            return
        self._emit_tuning_changed()
        self._update_status()

    def _emit_tuning_changed(self) -> None:
        self.tuning_changed.emit(FootprintTuning(
            all_pad_scale=self._tuning.all_pad_scale,
            per_pad_scale=dict(self._tuning.per_pad_scale),
            silk_scale=self._tuning.silk_scale,
            fab_scale=self._tuning.fab_scale,
            courtyard_scale=self._tuning.courtyard_scale,
        ))

    def _update_status(self) -> None:
        mode = str(self._target_combo.currentData() or "zoom")
        if mode == "zoom":
            self._status.setText("Wheel mode: Zoom view")
            return
        if mode == "all_pads":
            self._status.setText(f"All pad scale: {self._tuning.all_pad_scale:.3f}x")
            return
        if mode == "single_pad":
            pad_num = self._pad_combo.currentText().strip()
            value = self._tuning.per_pad_scale.get(pad_num, 1.0) if pad_num else 1.0
            self._status.setText(f"Pad {pad_num or '-'} scale: {value:.3f}x")
            return
        if mode == "silk":
            self._status.setText(f"Silk frame scale: {self._tuning.silk_scale:.3f}x")
            return
        if mode == "fab":
            self._status.setText(f"Fab frame scale: {self._tuning.fab_scale:.3f}x")
            return
        if mode == "courtyard":
            self._status.setText(f"Courtyard frame scale: {self._tuning.courtyard_scale:.3f}x")
            return
        self._status.setText("")

    @staticmethod
    def _bounded(value: float) -> float:
        return max(0.2, min(5.0, float(value)))
