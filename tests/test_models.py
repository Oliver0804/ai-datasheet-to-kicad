"""Tests for core data models."""

import pytest
from pydantic import ValidationError

from llmediter.core.models import (
    AIProviderConfig,
    ComponentData,
    GenerationResult,
    PackageDimensions,
    PackageFamily,
    PadInfo,
    PadShape,
    PadType,
    PdfExtractionResult,
    PinInfo,
    PinSide,
    PinType,
    ProviderPreset,
    PROVIDER_PRESETS,
    TableData,
    ValidationIssue,
)


class TestPinInfo:
    def test_create_with_defaults(self):
        pin = PinInfo(number="1", name="VCC")
        assert pin.pin_type == PinType.UNSPECIFIED
        assert pin.side == PinSide.LEFT
        assert pin.description == ""

    def test_create_with_all_fields(self):
        pin = PinInfo(
            number="3",
            name="SDA",
            pin_type=PinType.BIDIRECTIONAL,
            side=PinSide.RIGHT,
            description="I2C data",
        )
        assert pin.number == "3"
        assert pin.name == "SDA"
        assert pin.pin_type == PinType.BIDIRECTIONAL
        assert pin.side == PinSide.RIGHT

    def test_pin_types_cover_kicad(self):
        kicad_types = {
            "input", "output", "bidirectional", "tri_state",
            "power_in", "power_out", "passive", "open_collector",
            "open_emitter", "no_connect", "unspecified",
        }
        model_types = {t.value for t in PinType}
        assert kicad_types == model_types


class TestPadInfo:
    def test_smd_pad(self):
        pad = PadInfo(number="1", x=-2.25, y=-1.0, width=0.3, height=0.8)
        assert pad.shape == PadShape.RECT
        assert pad.pad_type == PadType.SMD
        assert "F.Cu" in pad.layers

    def test_roundrect_pad(self):
        pad = PadInfo(
            number="EP",
            x=0, y=0,
            width=3.45, height=3.45,
            shape=PadShape.ROUNDRECT,
            roundrect_ratio=0.1,
        )
        assert pad.roundrect_ratio == 0.1


class TestPackageDimensions:
    def test_minimal(self):
        dims = PackageDimensions(body_width=5.0, body_height=5.0, lead_count=32)
        assert dims.lead_pitch is None
        assert dims.thermal_pad_width is None

    def test_full_qfn(self, sample_qfn32_dimensions):
        dims = sample_qfn32_dimensions
        assert dims.body_width == 5.0
        assert dims.lead_pitch == 0.5
        assert dims.lead_count == 32
        assert dims.thermal_pad_width == 3.45


class TestComponentData:
    def test_create(self, sample_component):
        assert sample_component.part_number == "ESP32-S3"
        assert len(sample_component.pins) == 32
        assert sample_component.package_family == PackageFamily.QFN

    def test_empty_pads_default(self, sample_qfn32_pins, sample_qfn32_dimensions):
        comp = ComponentData(
            part_number="TEST",
            package_type="QFN-8",
            pins=sample_qfn32_pins[:8],
            dimensions=PackageDimensions(body_width=3.0, body_height=3.0, lead_count=8),
        )
        assert comp.pads == []
        assert comp.package_family == PackageFamily.CUSTOM


class TestTableData:
    def test_create(self):
        table = TableData(
            page_number=5,
            headers=["Pin", "Name", "Type"],
            rows=[["1", "VCC", "Power"], ["2", "GND", "Power"]],
        )
        assert len(table.rows) == 2
        assert table.headers[0] == "Pin"


class TestPdfExtractionResult:
    def test_defaults(self):
        result = PdfExtractionResult(full_text="test")
        assert result.tables == []
        assert result.pinout_pages == []
        assert result.total_pages == 0


class TestGenerationResult:
    def test_no_issues(self, sample_component):
        result = GenerationResult(component=sample_component)
        assert not result.has_errors
        assert result.errors == []
        assert result.warnings == []

    def test_with_errors(self, sample_component):
        result = GenerationResult(
            component=sample_component,
            issues=[
                ValidationIssue(level="error", message="Pad overlap", field="pads"),
                ValidationIssue(level="warning", message="Large courtyard"),
            ],
        )
        assert result.has_errors
        assert len(result.errors) == 1
        assert len(result.warnings) == 1

    def test_with_paths(self, sample_component):
        result = GenerationResult(
            component=sample_component,
            symbol_path="/tmp/test.kicad_sym",
            footprint_path="/tmp/test.kicad_mod",
        )
        assert result.symbol_path is not None
        assert result.footprint_path is not None


class TestAIProviderConfig:
    def test_defaults(self):
        config = AIProviderConfig()
        assert config.provider_key == "openai"
        assert config.temperature == 0.1
        assert config.max_loop_iterations == 2

    def test_custom_provider(self):
        config = AIProviderConfig(
            provider_key="custom",
            api_key="test-key",
            base_url="http://localhost:8080/v1",
            model="local-model",
            max_loop_iterations=4,
        )
        assert config.base_url == "http://localhost:8080/v1"
        assert config.max_loop_iterations == 4


class TestProviderPresets:
    def test_all_presets_exist(self):
        assert "openai" in PROVIDER_PRESETS
        assert "glm_cn" in PROVIDER_PRESETS
        assert "glm_intl" in PROVIDER_PRESETS
        assert "custom" in PROVIDER_PRESETS

    def test_openai_preset(self):
        preset = PROVIDER_PRESETS["openai"]
        assert preset.base_url == "https://api.openai.com/v1"
        assert "gpt-5.2" in preset.available_models

    def test_glm_preset(self):
        preset = PROVIDER_PRESETS["glm_cn"]
        assert "bigmodel.cn" in preset.base_url
        assert "glm-4.7" in preset.available_models
