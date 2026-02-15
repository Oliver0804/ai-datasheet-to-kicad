"""Progress dialog for generation pipeline."""

from __future__ import annotations

import logging
import tempfile

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from llmediter.ai.pipeline import TOTAL_STEPS, GenerationPipeline
from llmediter.core.models import AIProviderConfig, ComponentData, PdfExtractionResult
from llmediter.generators.footprint_gen import generate_footprint
from llmediter.generators.symbol_gen import generate_symbol
from llmediter.kicad.renderer import KicadRenderer

logger = logging.getLogger(__name__)


class GenerationWorker(QThread):
    """Background worker thread for running the AI pipeline.

    Runs: AI analysis → file generation → rendering → AI review.
    """

    progress_updated = Signal(str, int)  # (step_name, completed_steps)
    finished = Signal(object)            # ComponentData or None
    error = Signal(str)

    def __init__(
        self,
        ai_config: AIProviderConfig,
        extraction: PdfExtractionResult,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._ai_config = ai_config
        self._extraction = extraction

    def _on_pipeline_progress(self, step: str, completed: int) -> None:
        """Callback from pipeline — emits Qt signal to UI thread."""
        self.progress_updated.emit(step, completed)

    def run(self) -> None:
        try:
            pipeline = GenerationPipeline(
                self._ai_config,
                on_progress=self._on_pipeline_progress,
            )
            # Steps 1-7: AI analysis
            component = pipeline.run(self._extraction)

            # Steps 8-9: Generate files, render, and AI review
            review_issues: list[dict] = []
            pin_corrections: list[dict] = []
            dim_corrections: dict | None = None

            with tempfile.TemporaryDirectory() as tmpdir:
                self.progress_updated.emit(
                    f"Step 8/{TOTAL_STEPS}: Generating files for review...", 7
                )
                fp_path = generate_footprint(component, tmpdir)
                sym_path = generate_symbol(component, tmpdir)

                # Render to SVG
                renderer = KicadRenderer()
                sym_svg: str | None = None
                fp_svg: str | None = None

                if renderer.is_available():
                    try:
                        fp_svg = renderer.render_footprint_svg(fp_path)
                    except Exception as e:
                        logger.warning(f"Footprint render for review failed: {e}")
                    try:
                        sym_svg = renderer.render_symbol_svg(
                            sym_path, component.part_number
                        )
                    except Exception as e:
                        logger.warning(f"Symbol render for review failed: {e}")

                # AI review (Step 9)
                if sym_svg or fp_svg:
                    review_issues, pin_corrections, dim_corrections = (
                        pipeline.review_generated_files(
                            component, symbol_svg=sym_svg, footprint_svg=fp_svg
                        )
                    )

                # Auto-correction: apply review corrections and re-generate once
                has_corrections = bool(pin_corrections) or bool(dim_corrections)
                if has_corrections:
                    self.progress_updated.emit(
                        "Applying IEEE/IPC corrections and re-generating...",
                        TOTAL_STEPS,
                    )
                    component = GenerationPipeline.apply_corrections(
                        component, pin_corrections, dim_corrections
                    )
                    # Re-generate with corrected data
                    fp_path = generate_footprint(component, tmpdir)
                    sym_path = generate_symbol(component, tmpdir)
                    self.progress_updated.emit(
                        "Re-generation with corrections complete",
                        TOTAL_STEPS,
                    )

            # Emit review issues as progress log
            for issue in review_issues:
                severity = issue.get("severity", "info").upper()
                target = issue.get("target", "")
                desc = issue.get("description", "")
                self.progress_updated.emit(
                    f"[{severity}] {target}: {desc}", TOTAL_STEPS
                )

            # Emit pipeline warnings/errors
            for warning in pipeline.progress.warnings:
                self.progress_updated.emit(f"Warning: {warning}", TOTAL_STEPS)
            for err in pipeline.progress.errors:
                self.progress_updated.emit(f"Error: {err}", TOTAL_STEPS)

            self.finished.emit(component)
        except Exception as e:
            self.error.emit(str(e))


class ProgressDialog(QDialog):
    """Shows generation progress with step details and live log."""

    generation_complete = Signal(object)  # ComponentData

    def __init__(
        self,
        ai_config: AIProviderConfig,
        extraction: PdfExtractionResult,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generating...")
        self.setMinimumWidth(450)
        self.setMinimumHeight(350)
        self.setModal(True)

        self._result: ComponentData | None = None
        self._setup_ui()

        self._worker = GenerationWorker(ai_config, extraction)
        self._worker.progress_updated.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)

    def start(self) -> None:
        """Start the generation pipeline."""
        self._close_btn.setEnabled(False)
        self._worker.start()

    def closeEvent(self, event) -> None:  # noqa: N802
        """Ensure worker thread is stopped before dialog is destroyed."""
        if self._worker.isRunning():
            self._worker.wait()
        super().closeEvent(event)

    @property
    def result(self) -> ComponentData | None:
        return self._result

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        self._status_label = QLabel("Starting generation pipeline...")
        self._status_label.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(self._status_label)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, TOTAL_STEPS)
        self._progress_bar.setValue(0)
        self._progress_bar.setTextVisible(True)
        self._progress_bar.setFormat("%v / %m steps")
        layout.addWidget(self._progress_bar)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setStyleSheet("font-family: monospace; font-size: 12px;")
        layout.addWidget(self._log, stretch=1)

        self._close_btn = QPushButton("Close")
        self._close_btn.clicked.connect(self.accept)
        layout.addWidget(self._close_btn)

    def _on_progress(self, step_name: str, completed: int) -> None:
        self._status_label.setText(step_name)
        self._progress_bar.setValue(completed)
        self._log.append(step_name)

    def _on_finished(self, component: ComponentData | None) -> None:
        self._worker.wait()  # Ensure QThread is fully stopped before proceeding
        self._result = component
        self._progress_bar.setValue(TOTAL_STEPS)
        self._status_label.setText("Generation complete!")
        self._log.append("\nDone! You can close this dialog.")
        self._close_btn.setEnabled(True)
        self.generation_complete.emit(component)

    def _on_error(self, error_msg: str) -> None:
        self._worker.wait()  # Ensure QThread is fully stopped
        self._status_label.setText("Error occurred!")
        self._status_label.setStyleSheet("font-weight: bold; font-size: 13px; color: red;")
        self._log.append(f"\nERROR: {error_msg}")
        self._close_btn.setEnabled(True)
