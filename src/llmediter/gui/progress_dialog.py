"""Progress dialog for generation pipeline."""

from __future__ import annotations

import logging
import tempfile
import time

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from llmediter.ai.pipeline import TOTAL_STEPS, GenerationPipeline
from llmediter.core.exceptions import AIValidationError, GenerationCancelledError
from llmediter.core.models import ValidationIssue
from llmediter.core.models import AIProviderConfig, ComponentData, PdfExtractionResult
from llmediter.generators.footprint_gen import build_component_with_pads, generate_footprint
from llmediter.generators.symbol_gen import generate_symbol
from llmediter.kicad.renderer import KicadRenderer
from llmediter.validators.component_validator import validate_symbol
from llmediter.validators.dfm_validator import (
    evaluate_footprint_geometry,
    issues_to_router_context,
)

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
        self.elapsed_seconds: float = 0.0
        self.total_tokens: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self._stop_requested = False
        self._pipeline: GenerationPipeline | None = None

    def request_stop(self) -> None:
        """Ask the worker to stop at the next safe checkpoint."""
        self._stop_requested = True
        if self._pipeline is not None:
            self._pipeline.request_cancel()

    def _raise_if_stop_requested(self) -> None:
        if self._stop_requested:
            raise GenerationCancelledError("Generation cancelled by user")

    def _on_pipeline_progress(self, step: str, completed: int) -> None:
        """Callback from pipeline — emits Qt signal to UI thread."""
        self.progress_updated.emit(step, completed)

    def _has_critical_evidence(self) -> bool:
        """True when pinout+dimension evidence pages and images are available."""
        has_pin_pages = bool(self._extraction.pinout_pages)
        has_dim_pages = bool(self._extraction.dimension_pages)
        has_pin_img = any(
            p in self._extraction.page_images for p in self._extraction.pinout_pages
        )
        has_dim_img = any(
            p in self._extraction.page_images for p in self._extraction.dimension_pages
        )
        return has_pin_pages and has_dim_pages and has_pin_img and has_dim_img

    @staticmethod
    def _symbol_issues_to_router_context(issues: list[ValidationIssue]) -> list[dict]:
        out: list[dict] = []
        for issue in issues:
            out.append({
                "target": "symbol",
                "severity": issue.level,
                "code": issue.code or "unspecified",
                "description": issue.message,
                "field": issue.field,
            })
        return out

    def run(self) -> None:
        start_ts = time.perf_counter()
        pipeline: GenerationPipeline | None = None
        try:
            self._raise_if_stop_requested()
            pipeline = GenerationPipeline(
                self._ai_config,
                on_progress=self._on_pipeline_progress,
            )
            self._pipeline = pipeline
            if self._stop_requested:
                pipeline.request_cancel()
            # Steps 1-7: AI analysis
            component = pipeline.run(self._extraction)

            # Steps 8-9 loop: generate -> render -> AI review -> route -> continue
            max_loops = max(1, self._ai_config.max_loop_iterations)
            critical_evidence_available = self._has_critical_evidence()
            all_review_issues: list[dict] = []
            with tempfile.TemporaryDirectory() as tmpdir:
                renderer = KicadRenderer()
                for loop_idx in range(1, max_loops + 1):
                    self._raise_if_stop_requested()
                    self.progress_updated.emit(
                        f"Loop {loop_idx}/{max_loops}: generating files for review...",
                        7,
                    )

                    fp_path = generate_footprint(component, tmpdir)
                    sym_path = generate_symbol(component, tmpdir)

                    # Hard geometry gate (before AI visual scoring/review)
                    component_with_pads = build_component_with_pads(component)
                    fp_precheck_issues, fp_precheck_score = evaluate_footprint_geometry(
                        component_with_pads
                    )
                    sym_precheck_issues = validate_symbol(component)
                    structured_findings = (
                        issues_to_router_context(fp_precheck_issues, target="footprint")
                        + self._symbol_issues_to_router_context(sym_precheck_issues)
                    )
                    for issue in structured_findings:
                        if issue.get("severity") in {"error", "warning"}:
                            all_review_issues.append({
                                "target": issue.get("target", "unknown"),
                                "severity": issue.get("severity", "info"),
                                "description": (
                                    f"[precheck:{issue.get('code', 'unspecified')}] "
                                    f"{issue.get('description', '')}"
                                ),
                            })
                    hard_geometry_fail = any(i.level == "error" for i in fp_precheck_issues)
                    if hard_geometry_fail:
                        err_count = sum(1 for i in fp_precheck_issues if i.level == "error")
                        self.progress_updated.emit(
                            f"Loop {loop_idx}/{max_loops}: geometry precheck failed "
                            f"({err_count} error(s), score={fp_precheck_score:.1f})",
                            8,
                        )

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

                    if not sym_svg and not fp_svg:
                        self.progress_updated.emit(
                            "No SVG available for AI review. Finalizing current result.",
                            TOTAL_STEPS,
                        )
                        break

                    review_issues: list[dict] = []
                    pin_corrections: list[dict] = []
                    dim_corrections: dict | None = None
                    if not hard_geometry_fail:
                        review_issues, pin_corrections, dim_corrections = (
                            pipeline.review_generated_files(
                                component,
                                symbol_svg=sym_svg,
                                footprint_svg=fp_svg,
                                extraction=self._extraction,
                            )
                        )
                        all_review_issues.extend(review_issues)
                    else:
                        self.progress_updated.emit(
                            "Skipping AI quality scoring due to hard geometry failures.",
                            9,
                        )
                        # Force a dimension-flow retry path when geometry is broken.
                        dim_corrections = {
                            "body_width": None,
                            "body_height": None,
                            "reason": "Hard geometry precheck failed",
                        }

                    route = pipeline.decide_next_step_from_generated_images(
                        component=component,
                        review_issues=review_issues,
                        structured_findings=structured_findings,
                        pin_corrections=pin_corrections,
                        dim_corrections=dim_corrections,
                        symbol_svg=sym_svg,
                        footprint_svg=fp_svg,
                        extraction=self._extraction,
                        critical_evidence_available=critical_evidence_available,
                        precheck_score=fp_precheck_score,
                    )
                    next_step = str(route.get("next_step", "finalize"))

                    if next_step == "stop_missing_info":
                        missing = route.get("missing_information") or [
                            "critical datasheet information is missing",
                        ]
                        raise AIValidationError(
                            "Pipeline stopped due to missing critical information",
                            errors=[str(item) for item in missing],
                        )

                    needs_continue = (
                        next_step != "finalize"
                        or bool(pin_corrections)
                        or bool(dim_corrections)
                    )
                    if not needs_continue:
                        self.progress_updated.emit(
                            f"Loop {loop_idx}/{max_loops}: quality accepted.",
                            TOTAL_STEPS,
                        )
                        break

                    if loop_idx >= max_loops:
                        if pin_corrections or dim_corrections:
                            component = GenerationPipeline.apply_corrections(
                                component,
                                pin_corrections,
                                dim_corrections,
                            )
                        self.progress_updated.emit(
                            f"Reached max loops ({max_loops}); returning best result.",
                            TOTAL_STEPS,
                        )
                        break

                    self.progress_updated.emit(
                        f"Loop {loop_idx}/{max_loops}: continue from {next_step}",
                        TOTAL_STEPS,
                    )
                    component = pipeline.continue_from_step(
                        component=component,
                        extraction=self._extraction,
                        next_step=next_step,
                        pin_corrections=pin_corrections,
                        dim_corrections=dim_corrections,
                    )

            # Emit review issues as progress log
            for issue in all_review_issues:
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

            self.elapsed_seconds = time.perf_counter() - start_ts
            self.total_tokens = pipeline.progress.total_tokens
            self.total_prompt_tokens = pipeline.progress.total_prompt_tokens
            self.total_completion_tokens = pipeline.progress.total_completion_tokens
            self.progress_updated.emit(
                "Summary: "
                f"{self.elapsed_seconds:.1f}s, "
                f"{self.total_tokens} tokens total "
                f"({self.total_prompt_tokens} in + {self.total_completion_tokens} out)",
                TOTAL_STEPS,
            )

            self.finished.emit(component)
        except GenerationCancelledError:
            self.elapsed_seconds = time.perf_counter() - start_ts
            if pipeline is not None:
                self.total_tokens = pipeline.progress.total_tokens
                self.total_prompt_tokens = pipeline.progress.total_prompt_tokens
                self.total_completion_tokens = pipeline.progress.total_completion_tokens
                completed = pipeline.progress.completed_steps
            else:
                completed = 0
            self.progress_updated.emit("Generation cancelled by user.", completed)
            self.finished.emit(None)
        except Exception as e:
            self.elapsed_seconds = time.perf_counter() - start_ts
            self.error.emit(str(e))
        finally:
            self._pipeline = None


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
        self._stop_clicked = False
        self._setup_ui()

        self._worker = GenerationWorker(ai_config, extraction)
        self._worker.progress_updated.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)

    def start(self) -> None:
        """Start the generation pipeline."""
        self._close_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._worker.start()

    def closeEvent(self, event) -> None:  # noqa: N802
        """Ensure worker thread is stopped before dialog is destroyed."""
        if self._worker.isRunning():
            self._on_stop()
            event.ignore()
            return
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

        btn_row = QHBoxLayout()
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.clicked.connect(self._on_stop)
        btn_row.addWidget(self._stop_btn)
        btn_row.addStretch()

        self._close_btn = QPushButton("Close")
        self._close_btn.clicked.connect(self.accept)
        btn_row.addWidget(self._close_btn)
        layout.addLayout(btn_row)

    def _on_stop(self) -> None:
        if self._stop_clicked:
            return
        if not self._worker.isRunning():
            return
        self._stop_clicked = True
        self._stop_btn.setEnabled(False)
        self._status_label.setText("Stopping...")
        self._log.append("Stop requested. Waiting for current step to finish...")
        self._worker.request_stop()

    def _on_progress(self, step_name: str, completed: int) -> None:
        self._status_label.setText(step_name)
        self._progress_bar.setValue(completed)
        self._log.append(step_name)

    def _on_finished(self, component: ComponentData | None) -> None:
        self._worker.wait()  # Ensure QThread is fully stopped before proceeding
        self._result = component
        self._stop_btn.setEnabled(False)
        self._close_btn.setEnabled(True)

        if component is None:
            self._status_label.setText("Generation stopped.")
            self._log.append("\nStopped by user.")
            self.generation_complete.emit(component)
            return

        self._progress_bar.setValue(TOTAL_STEPS)
        elapsed = self._worker.elapsed_seconds
        total_tokens = self._worker.total_tokens
        if total_tokens > 0:
            self._status_label.setText(
                f"Generation complete! ({elapsed:.1f}s, {total_tokens} tokens)"
            )
            self._log.append(
                "\nDone! "
                f"Elapsed: {elapsed:.1f}s | Tokens: {total_tokens} "
                f"({self._worker.total_prompt_tokens} in + "
                f"{self._worker.total_completion_tokens} out)"
            )
        else:
            self._status_label.setText(f"Generation complete! ({elapsed:.1f}s)")
            self._log.append(f"\nDone! Elapsed: {elapsed:.1f}s")
        self.generation_complete.emit(component)

    def _on_error(self, error_msg: str) -> None:
        self._worker.wait()  # Ensure QThread is fully stopped
        self._stop_btn.setEnabled(False)
        self._status_label.setText("Error occurred!")
        self._status_label.setStyleSheet("font-weight: bold; font-size: 13px; color: red;")
        self._log.append(f"\nERROR: {error_msg}")
        self._close_btn.setEnabled(True)
