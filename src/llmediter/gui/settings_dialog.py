"""API settings dialog for configuring AI providers."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from llmediter.ai.provider import AIProvider
from llmediter.core.models import AIProviderConfig, PROVIDER_PRESETS

logger = logging.getLogger(__name__)

_SETTINGS_FILE = Path.home() / ".ai-datasheet-to-kicad" / "settings.json"
_LEGACY_SETTINGS_FILE = Path.home() / ".llmediter" / "settings.json"


class _FetchModelsWorker(QThread):
    """Background worker to fetch model list from API."""

    models_fetched = Signal(list)  # list[str]
    fetch_failed = Signal(str)

    def __init__(self, base_url: str, api_key: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._base_url = base_url
        self._api_key = api_key

    def run(self) -> None:
        try:
            import httpx

            headers = {"Authorization": f"Bearer {self._api_key}"}
            url = self._base_url.rstrip("/") + "/models"
            resp = httpx.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            models: list[str] = []
            for item in data.get("data", []):
                model_id = item.get("id", "")
                if model_id:
                    models.append(model_id)

            models.sort()
            self.models_fetched.emit(models)
        except ImportError:
            # httpx not available, try with openai client
            try:
                from openai import OpenAI

                client = OpenAI(api_key=self._api_key, base_url=self._base_url)
                result = client.models.list()
                models = sorted(m.id for m in result.data)
                self.models_fetched.emit(models)
            except Exception as e:
                self.fetch_failed.emit(str(e))
        except Exception as e:
            self.fetch_failed.emit(str(e))


class SettingsDialog(QDialog):
    """Dialog for configuring AI provider settings."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("API Settings")
        self.setMinimumWidth(520)

        self._config = _load_settings()
        self._fetch_worker: _FetchModelsWorker | None = None
        self._setup_ui()
        self._populate_from_config()

    def get_config(self) -> AIProviderConfig:
        """Get the current configuration from the dialog."""
        return AIProviderConfig(
            provider_key=self._get_provider_key(),
            api_key=self._api_key_input.text().strip(),
            base_url=self._base_url_input.text().strip(),
            model=self._model_input.currentText().strip()
            or self._model_input.currentData()
            or "",
            max_loop_iterations=self._max_loops_spin.value(),
        )

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Provider selector
        form = QFormLayout()

        self._provider_combo = QComboBox()
        for key, preset in PROVIDER_PRESETS.items():
            self._provider_combo.addItem(preset.name, key)
        self._provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        form.addRow("Provider:", self._provider_combo)

        # API Key
        key_layout = QHBoxLayout()
        self._api_key_input = QLineEdit()
        self._api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self._api_key_input.setPlaceholderText("Enter your API key")
        self._toggle_key_btn = QPushButton("Show")
        self._toggle_key_btn.setFixedWidth(50)
        self._toggle_key_btn.clicked.connect(self._toggle_key_visibility)
        key_layout.addWidget(self._api_key_input)
        key_layout.addWidget(self._toggle_key_btn)
        form.addRow("API Key:", key_layout)

        # Base URL
        self._base_url_input = QLineEdit()
        self._base_url_input.setPlaceholderText("https://api.openai.com/v1")
        form.addRow("Base URL:", self._base_url_input)

        # Model selector with fetch button
        model_layout = QHBoxLayout()
        self._model_input = QComboBox()
        self._model_input.setEditable(True)
        self._model_input.setMinimumWidth(300)
        self._fetch_models_btn = QPushButton("Fetch Models")
        self._fetch_models_btn.setFixedWidth(100)
        self._fetch_models_btn.clicked.connect(self._on_fetch_models)
        model_layout.addWidget(self._model_input)
        model_layout.addWidget(self._fetch_models_btn)
        form.addRow("Model:", model_layout)

        # Iteration control
        self._max_loops_spin = QSpinBox()
        self._max_loops_spin.setRange(1, 10)
        self._max_loops_spin.setValue(2)
        self._max_loops_spin.setToolTip(
            "Maximum optimization loops (generate -> AI review -> correction)."
        )
        form.addRow("Max Loops:", self._max_loops_spin)

        layout.addLayout(form)

        # Info label
        self._info_label = QLabel("")
        self._info_label.setWordWrap(True)
        self._info_label.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(self._info_label)

        # Buttons
        btn_layout = QHBoxLayout()

        test_btn = QPushButton("Test Connection")
        test_btn.clicked.connect(self._on_test)
        btn_layout.addWidget(test_btn)

        btn_layout.addStretch()

        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self._on_save)
        btn_layout.addWidget(save_btn)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        layout.addLayout(btn_layout)

    def _populate_from_config(self) -> None:
        """Fill dialog fields from saved config."""
        for i in range(self._provider_combo.count()):
            if self._provider_combo.itemData(i) == self._config.provider_key:
                self._provider_combo.setCurrentIndex(i)
                break

        self._api_key_input.setText(self._config.api_key)
        self._base_url_input.setText(self._config.base_url)

        idx = self._model_input.findText(self._config.model)
        if idx >= 0:
            self._model_input.setCurrentIndex(idx)
        else:
            self._model_input.setEditText(self._config.model)

        self._max_loops_spin.setValue(self._config.max_loop_iterations)

    def _get_provider_key(self) -> str:
        return self._provider_combo.currentData() or "custom"

    def _on_provider_changed(self, _index: int) -> None:
        """Update fields when provider selection changes."""
        key = self._get_provider_key()
        preset = PROVIDER_PRESETS.get(key)
        if preset is None:
            return

        if key != "custom":
            self._base_url_input.setText(preset.base_url)
            self._base_url_input.setReadOnly(True)
        else:
            self._base_url_input.setReadOnly(False)
            self._base_url_input.clear()

        # Update model dropdown
        self._model_input.clear()
        for model in preset.available_models:
            self._model_input.addItem(model)
        if preset.default_model:
            idx = self._model_input.findText(preset.default_model)
            if idx >= 0:
                self._model_input.setCurrentIndex(idx)

        # Update info text
        info_map = {
            "openai": "OpenAI API. Get your key at platform.openai.com",
            "glm_cn": "Zhipu AI (China). Get your key at open.bigmodel.cn",
            "glm_intl": "Zhipu AI (International). Get your key at z.ai",
            "openrouter": (
                "OpenRouter - 400+ models via one API. "
                "Get your key at openrouter.ai/keys. "
                "Click 'Fetch Models' to load all available models."
            ),
            "custom": "Any OpenAI-compatible API. Enter your base URL and model.",
        }
        self._info_label.setText(info_map.get(key, ""))

    def _toggle_key_visibility(self) -> None:
        if self._api_key_input.echoMode() == QLineEdit.EchoMode.Password:
            self._api_key_input.setEchoMode(QLineEdit.EchoMode.Normal)
            self._toggle_key_btn.setText("Hide")
        else:
            self._api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
            self._toggle_key_btn.setText("Show")

    def _on_fetch_models(self) -> None:
        """Fetch available models from the API."""
        api_key = self._api_key_input.text().strip()
        base_url = self._base_url_input.text().strip()

        if not api_key:
            QMessageBox.warning(self, "Error", "Please enter an API key first.")
            return
        if not base_url:
            QMessageBox.warning(self, "Error", "Base URL is empty.")
            return

        self._fetch_models_btn.setEnabled(False)
        self._fetch_models_btn.setText("Loading...")

        self._fetch_worker = _FetchModelsWorker(base_url, api_key, self)
        self._fetch_worker.models_fetched.connect(self._on_models_fetched)
        self._fetch_worker.fetch_failed.connect(self._on_fetch_failed)
        self._fetch_worker.start()

    def _on_models_fetched(self, models: list[str]) -> None:
        """Handle fetched models list."""
        self._fetch_models_btn.setEnabled(True)
        self._fetch_models_btn.setText("Fetch Models")

        current_model = self._model_input.currentText()
        self._model_input.clear()
        for model in models:
            self._model_input.addItem(model)

        # Restore previous selection if it exists in the new list
        idx = self._model_input.findText(current_model)
        if idx >= 0:
            self._model_input.setCurrentIndex(idx)
        elif current_model:
            self._model_input.setEditText(current_model)

        self._info_label.setText(f"Loaded {len(models)} models from API.")

    def _on_fetch_failed(self, error: str) -> None:
        """Handle fetch failure."""
        self._fetch_models_btn.setEnabled(True)
        self._fetch_models_btn.setText("Fetch Models")
        self._info_label.setText(f"Failed to fetch models: {error}")
        logger.warning(f"Model fetch failed: {error}")

    def _on_test(self) -> None:
        """Test the API connection."""
        config = self.get_config()
        if not config.api_key:
            QMessageBox.warning(self, "Error", "Please enter an API key.")
            return

        provider = AIProvider(config)
        if provider.test_connection():
            QMessageBox.information(self, "Success", "Connection successful!")
        else:
            QMessageBox.warning(self, "Failed", "Connection failed. Check your settings.")

    def _on_save(self) -> None:
        """Save settings and close."""
        config = self.get_config()
        _save_settings(config)
        self._config = config
        self.accept()


def _load_settings() -> AIProviderConfig:
    """Load settings from disk."""
    candidates = [_SETTINGS_FILE, _LEGACY_SETTINGS_FILE]
    for settings_file in candidates:
        if not settings_file.exists():
            continue
        try:
            data = json.loads(settings_file.read_text(encoding="utf-8"))
            return AIProviderConfig(**data)
        except (json.JSONDecodeError, Exception):
            continue
    return AIProviderConfig()


def _save_settings(config: AIProviderConfig) -> None:
    """Save settings to disk."""
    _SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    _SETTINGS_FILE.write_text(
        config.model_dump_json(indent=2),
        encoding="utf-8",
    )
