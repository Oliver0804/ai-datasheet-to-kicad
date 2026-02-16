"""Main window with three-panel splitter layout, toolbar, and status bar."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStatusBar,
    QToolBar,
    QWidget,
)

from llmediter.core.models import AIProviderConfig, ComponentData, GenerationResult
from llmediter.generators.footprint_gen import (
    FootprintTuning,
    build_component_with_pads,
    generate_footprint,
)
from llmediter.generators.symbol_gen import generate_symbol
from llmediter.gui.footprint_panel import FootprintPanel
from llmediter.gui.pdf_panel import PdfPanel
from llmediter.gui.progress_dialog import ProgressDialog
from llmediter.gui.settings_dialog import SettingsDialog, _load_settings
from llmediter.gui.symbol_panel import SymbolPanel
from llmediter.kicad.renderer import KicadRenderer
from llmediter.pdf.extractor import extract_pdf
from llmediter.validators.component_validator import validate_symbol
from llmediter.validators.dfm_validator import validate_footprint

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Three-panel main window: PDF (left), Footprint (top-right), Symbol (bottom-right)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ai-datasheet-to-kicad - KiCad Auto Generator")
        self.setMinimumSize(1200, 800)

        self._pdf_panel = PdfPanel()
        self._fp_panel = FootprintPanel()
        self._sym_panel = SymbolPanel()

        self._status_provider = QLabel("Provider: --")
        self._status_package = QLabel("Package: --")
        self._status_dfm = QLabel("")

        self._pdf_path: str | None = None
        self._ai_config: AIProviderConfig = _load_settings()
        self._renderer = KicadRenderer()
        self._last_result: GenerationResult | None = None
        self._current_component: ComponentData | None = None
        self._footprint_tuning = FootprintTuning()

        self._setup_toolbar()
        self._setup_panels()
        self._setup_statusbar()
        self._update_provider_status()
        self._fp_panel.tuning_changed.connect(self._on_footprint_tuning_changed)

    @property
    def pdf_panel(self) -> PdfPanel:
        return self._pdf_panel

    @property
    def footprint_panel(self) -> FootprintPanel:
        return self._fp_panel

    @property
    def symbol_panel(self) -> SymbolPanel:
        return self._sym_panel

    def _update_provider_status(self) -> None:
        self._status_provider.setText(
            f"Provider: {self._ai_config.provider_key} ({self._ai_config.model})"
        )

    def _setup_toolbar(self) -> None:
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        open_action = toolbar.addAction("Open PDF")
        open_action.triggered.connect(self._on_open_pdf)

        self._generate_action = toolbar.addAction("Generate")
        self._generate_action.setEnabled(False)
        self._generate_action.triggered.connect(self._on_generate)

        toolbar.addSeparator()

        settings_action = toolbar.addAction("Settings")
        settings_action.triggered.connect(self._on_settings)

        toolbar.addSeparator()

        self._export_action = toolbar.addAction("Export")
        self._export_action.setEnabled(False)
        self._export_action.triggered.connect(self._on_export)

    def _setup_panels(self) -> None:
        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        self._pdf_panel.setMinimumWidth(400)

        right_splitter = QSplitter(Qt.Orientation.Vertical)
        right_splitter.addWidget(self._fp_panel)
        right_splitter.addWidget(self._sym_panel)

        main_splitter.addWidget(self._pdf_panel)
        main_splitter.addWidget(right_splitter)
        main_splitter.setSizes([500, 700])

        self.setCentralWidget(main_splitter)

    def _setup_statusbar(self) -> None:
        status_bar = QStatusBar()
        status_bar.addWidget(QLabel("Ready"))
        status_bar.addPermanentWidget(self._status_provider)
        status_bar.addPermanentWidget(self._status_package)
        status_bar.addPermanentWidget(self._status_dfm)
        self.setStatusBar(status_bar)

    def _on_open_pdf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Datasheet PDF", "", "PDF Files (*.pdf)"
        )
        if path:
            self._pdf_path = path
            self._pdf_panel.load_pdf(path)
            self._generate_action.setEnabled(True)

    def _on_generate(self) -> None:
        if not self._pdf_path:
            return

        if not self._ai_config.api_key:
            QMessageBox.warning(
                self, "No API Key",
                "Please configure your AI provider in Settings first."
            )
            self._on_settings()
            return

        try:
            extraction = extract_pdf(self._pdf_path)
        except Exception as e:
            QMessageBox.critical(self, "PDF Error", f"Failed to parse PDF: {e}")
            return

        # Highlight pinout and dimension pages
        if extraction.pinout_pages:
            self._pdf_panel.viewer.go_to_page(extraction.pinout_pages[0])

        dialog = ProgressDialog(self._ai_config, extraction, self)
        dialog.generation_complete.connect(self._on_generation_complete)
        dialog.start()
        dialog.exec()

    def _on_generation_complete(self, component: ComponentData) -> None:
        if component is None:
            return

        self.setWindowTitle(f"ai-datasheet-to-kicad — {component.part_number}")
        self._status_package.setText(f"{component.part_number} | {component.package_type}")
        self._current_component = component
        self._footprint_tuning = FootprintTuning()
        self._fp_panel.set_tuning(self._footprint_tuning)

        with tempfile.TemporaryDirectory() as tmpdir:
            # Generate footprint
            fp_path = generate_footprint(component, tmpdir, tuning=self._footprint_tuning)

            # Generate symbol
            sym_path = generate_symbol(component, tmpdir)

            # Validate
            component_with_pads = build_component_with_pads(
                component,
                tuning=self._footprint_tuning,
            )
            fp_issues = validate_footprint(component_with_pads)
            sym_issues = validate_symbol(component)
            all_issues = fp_issues + sym_issues

            has_errors = any(i.level == "error" for i in all_issues)
            self._status_dfm.setText("DFM: FAIL" if has_errors else "DFM: PASS")
            self._fp_panel.set_pad_numbers([p.number for p in component_with_pads.pads])

            # Render and display
            if self._renderer.is_available():
                try:
                    fp_svg = self._renderer.render_footprint_svg(fp_path)
                    self._fp_panel.load_svg(fp_svg)
                except Exception as e:
                    logger.warning(f"Footprint render failed: {e}")

                try:
                    sym_svg = self._renderer.render_symbol_svg(
                        sym_path, component.part_number
                    )
                    self._sym_panel.load_svg(sym_svg)
                except Exception as e:
                    logger.warning(f"Symbol render failed: {e}")

            # Store result for export
            self._last_result = GenerationResult(
                component=component,
                symbol_path=sym_path,
                footprint_path=fp_path,
                issues=all_issues,
            )
            self._export_action.setEnabled(True)

    def _on_footprint_tuning_changed(self, tuning: FootprintTuning) -> None:
        """Apply interactive footprint tuning and refresh footprint preview."""
        self._footprint_tuning = FootprintTuning(
            all_pad_scale=tuning.all_pad_scale,
            per_pad_scale=dict(tuning.per_pad_scale),
            silk_scale=tuning.silk_scale,
            fab_scale=tuning.fab_scale,
            courtyard_scale=tuning.courtyard_scale,
        )
        component = self._current_component
        if component is None:
            return

        with tempfile.TemporaryDirectory() as tmpdir:
            fp_path = generate_footprint(component, tmpdir, tuning=self._footprint_tuning)
            component_with_pads = build_component_with_pads(
                component,
                tuning=self._footprint_tuning,
            )
            fp_issues = validate_footprint(component_with_pads)
            sym_issues = validate_symbol(component)
            all_issues = fp_issues + sym_issues
            has_errors = any(i.level == "error" for i in all_issues)
            self._status_dfm.setText("DFM: FAIL" if has_errors else "DFM: PASS")
            self._fp_panel.set_pad_numbers([p.number for p in component_with_pads.pads])

            if self._renderer.is_available():
                try:
                    fp_svg = self._renderer.render_footprint_svg(fp_path)
                    self._fp_panel.load_svg(fp_svg)
                except Exception as e:
                    logger.warning(f"Footprint re-render after tuning failed: {e}")

            if self._last_result is not None:
                self._last_result = GenerationResult(
                    component=component,
                    symbol_path=self._last_result.symbol_path,
                    footprint_path=fp_path,
                    issues=all_issues,
                )

    def _on_settings(self) -> None:
        dialog = SettingsDialog(self)
        if dialog.exec() == SettingsDialog.DialogCode.Accepted:
            self._ai_config = dialog.get_config()
            self._update_provider_status()

    def _on_export(self) -> None:
        if self._last_result is None:
            return

        part = self._last_result.component.part_number or "UNKNOWN"
        export_dir = QFileDialog.getExistingDirectory(
            self, f"Export {part} — Select Directory"
        )
        if not export_dir:
            return

        # Create a subfolder named after the part number
        target_dir = str(Path(export_dir) / part)

        try:
            component = self._last_result.component
            fp_path = generate_footprint(
                component,
                target_dir,
                tuning=self._footprint_tuning,
            )
            sym_path = generate_symbol(component, target_dir)
            QMessageBox.information(
                self, "Export Complete",
                f"Exported to: {target_dir}\n\n"
                f"Footprint: {Path(fp_path).name}\n"
                f"Symbol: {Path(sym_path).name}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Export failed: {e}")
