"""Tests for AI pipeline utility functions."""

import pytest

from llmediter.ai.pipeline import GenerationPipeline, _infer_package_family, _rule_based_side
from llmediter.core.exceptions import AIValidationError, GenerationCancelledError
from llmediter.core.models import (
    AIProviderConfig,
    ComponentData,
    PackageDimensions,
    PackageFamily,
    PdfExtractionResult,
    PinInfo,
    PinSide,
    PinType,
)


class TestInferPackageFamily:
    """Test package family inference from package type strings."""

    @pytest.mark.parametrize(
        "pkg_type, expected",
        [
            ("QFN-32", PackageFamily.QFN),
            ("DFN-8", PackageFamily.DFN),
            ("SOIC-8", PackageFamily.SOIC),
            ("SOIC-16W", PackageFamily.SOIC),
            ("SOP-8", PackageFamily.SOP),
            ("SSOP-20", PackageFamily.SSOP),
            ("TSSOP-14", PackageFamily.TSSOP),
            ("MSOP-8", PackageFamily.MSOP),
            ("QFP-100", PackageFamily.QFP),
            ("LQFP-48", PackageFamily.LQFP),
            ("TQFP-32", PackageFamily.TQFP),
            ("BGA-256", PackageFamily.BGA),
            ("WLP-30", PackageFamily.WLP),
            ("WLCSP-30", PackageFamily.WLP),
            ("CSP-48", PackageFamily.CSP),
            ("SOT-23", PackageFamily.SOT),
            ("SOD-123", PackageFamily.SOD),
        ],
    )
    def test_smd_families(self, pkg_type: str, expected: PackageFamily):
        assert _infer_package_family(pkg_type) == expected

    @pytest.mark.parametrize(
        "pkg_type, expected",
        [
            ("DIP-8", PackageFamily.DIP),
            ("DIP-28", PackageFamily.DIP),
            ("PDIP-16", PackageFamily.DIP),
            ("CDIP-14", PackageFamily.DIP),
            ("CERDIP-40", PackageFamily.DIP),
            ("SPDIP-8", PackageFamily.DIP),
        ],
    )
    def test_dip_variants(self, pkg_type: str, expected: PackageFamily):
        assert _infer_package_family(pkg_type) == expected

    @pytest.mark.parametrize(
        "pkg_type, expected",
        [
            ("TO-220", PackageFamily.TO),
            ("TO-252", PackageFamily.TO),
            ("TO-263", PackageFamily.TO),
            ("TO-92", PackageFamily.TO),
            ("TO-247", PackageFamily.TO),
            ("D2PAK", PackageFamily.TO),
            ("DPAK", PackageFamily.TO),
        ],
    )
    def test_to_variants(self, pkg_type: str, expected: PackageFamily):
        assert _infer_package_family(pkg_type) == expected

    def test_plcc(self):
        assert _infer_package_family("PLCC-44") == PackageFamily.PLCC

    def test_sip(self):
        assert _infer_package_family("SIP-10") == PackageFamily.SIP

    def test_unknown_is_custom(self):
        assert _infer_package_family("UNKNOWN-PKG") == PackageFamily.CUSTOM

    def test_tssop_not_ssop(self):
        """TSSOP should match TSSOP, not SSOP."""
        assert _infer_package_family("TSSOP-20") == PackageFamily.TSSOP

    def test_lqfp_not_qfp(self):
        """LQFP should match LQFP, not QFP."""
        assert _infer_package_family("LQFP-48") == PackageFamily.LQFP


class TestRuleBasedSide:
    """Test rule-based pin side classification."""

    def test_gnd_bottom(self):
        pin = PinInfo(number="1", name="GND", pin_type=PinType.POWER_IN)
        assert _rule_based_side(pin) == PinSide.BOTTOM

    def test_agnd_bottom(self):
        pin = PinInfo(number="1", name="AGND", pin_type=PinType.POWER_IN)
        assert _rule_based_side(pin) == PinSide.BOTTOM

    def test_ep_bottom(self):
        pin = PinInfo(number="33", name="EP", pin_type=PinType.PASSIVE)
        assert _rule_based_side(pin) == PinSide.BOTTOM

    def test_nc_bottom(self):
        pin = PinInfo(number="5", name="NC", pin_type=PinType.NO_CONNECT)
        assert _rule_based_side(pin) == PinSide.BOTTOM

    def test_vcc_top(self):
        pin = PinInfo(number="1", name="VCC", pin_type=PinType.POWER_IN)
        assert _rule_based_side(pin) == PinSide.TOP

    def test_vin_top(self):
        pin = PinInfo(number="1", name="VIN", pin_type=PinType.POWER_IN)
        assert _rule_based_side(pin) == PinSide.TOP

    def test_vbat_top(self):
        pin = PinInfo(number="1", name="VBAT", pin_type=PinType.POWER_IN)
        assert _rule_based_side(pin) == PinSide.TOP

    def test_out_right(self):
        pin = PinInfo(number="3", name="OUT", pin_type=PinType.OUTPUT)
        assert _rule_based_side(pin) == PinSide.RIGHT

    def test_vout_right(self):
        pin = PinInfo(number="3", name="VOUT", pin_type=PinType.OUTPUT)
        assert _rule_based_side(pin) == PinSide.RIGHT

    def test_vsense_right(self):
        """Feedback pins should be on RIGHT (output side)."""
        pin = PinInfo(number="4", name="VSENSE", pin_type=PinType.INPUT)
        assert _rule_based_side(pin) == PinSide.RIGHT

    def test_fb_right(self):
        pin = PinInfo(number="4", name="FB", pin_type=PinType.INPUT)
        assert _rule_based_side(pin) == PinSide.RIGHT

    def test_comp_right(self):
        pin = PinInfo(number="5", name="COMP", pin_type=PinType.PASSIVE)
        assert _rule_based_side(pin) == PinSide.RIGHT

    def test_en_left(self):
        pin = PinInfo(number="2", name="EN", pin_type=PinType.INPUT)
        assert _rule_based_side(pin) == PinSide.LEFT

    def test_generic_input_left(self):
        pin = PinInfo(number="6", name="SDA", pin_type=PinType.BIDIRECTIONAL)
        assert _rule_based_side(pin) == PinSide.LEFT


class TestApplyCorrections:
    """Test the apply_corrections static method."""

    @pytest.fixture()
    def sample_component(self) -> ComponentData:
        return ComponentData(
            part_number="TEST-IC",
            package_type="QFN-8",
            package_family=PackageFamily.QFN,
            pins=[
                PinInfo(number="1", name="VIN", pin_type=PinType.POWER_IN, side=PinSide.LEFT),
                PinInfo(number="2", name="GND", pin_type=PinType.POWER_IN, side=PinSide.LEFT),
                PinInfo(number="3", name="OUT", pin_type=PinType.OUTPUT, side=PinSide.LEFT),
                PinInfo(number="4", name="EN", pin_type=PinType.INPUT, side=PinSide.RIGHT),
            ],
            dimensions=PackageDimensions(
                body_width=3.0, body_height=3.0, lead_count=8
            ),
        )

    def test_pin_side_corrections(self, sample_component: ComponentData):
        corrections = [
            {"pin_number": "1", "correct_side": "top", "reason": "VIN is power"},
            {"pin_number": "2", "correct_side": "bottom", "reason": "GND goes bottom"},
            {"pin_number": "3", "correct_side": "right", "reason": "OUT is output"},
            {"pin_number": "4", "correct_side": "left", "reason": "EN is input"},
        ]
        result = GenerationPipeline.apply_corrections(sample_component, corrections, None)
        assert result.pins[0].side == PinSide.TOP
        assert result.pins[1].side == PinSide.BOTTOM
        assert result.pins[2].side == PinSide.RIGHT
        assert result.pins[3].side == PinSide.LEFT

    def test_dimension_corrections(self, sample_component: ComponentData):
        dim_corr = {"body_width": 4.0, "body_height": None, "reason": "wider"}
        result = GenerationPipeline.apply_corrections(sample_component, [], dim_corr)
        assert result.dimensions.body_width == 4.0
        assert result.dimensions.body_height == 3.0  # unchanged

    def test_no_corrections_returns_equivalent(self, sample_component: ComponentData):
        result = GenerationPipeline.apply_corrections(sample_component, [], None)
        assert result.part_number == sample_component.part_number
        assert len(result.pins) == len(sample_component.pins)
        for orig, updated in zip(sample_component.pins, result.pins):
            assert orig.number == updated.number
            assert orig.side == updated.side

    def test_partial_pin_corrections(self, sample_component: ComponentData):
        corrections = [{"pin_number": "1", "correct_side": "top", "reason": ""}]
        result = GenerationPipeline.apply_corrections(sample_component, corrections, None)
        assert result.pins[0].side == PinSide.TOP
        assert result.pins[1].side == PinSide.LEFT  # unchanged
        assert result.pins[2].side == PinSide.LEFT  # unchanged
        assert result.pins[3].side == PinSide.RIGHT  # unchanged


class TestLoopRouting:
    def test_merge_route_prefers_stop_on_missing_info(self):
        decisions = [
            {
                "next_step": "step4_dimensions",
                "confidence": 0.8,
                "reason": "footprint mismatch",
                "missing_information": [],
            },
            {
                "next_step": "stop_missing_info",
                "confidence": 0.6,
                "reason": "looks okay",
                "missing_information": ["dimension page is unreadable"],
            },
        ]
        merged = GenerationPipeline._merge_route_decisions(
            decisions=decisions,
            review_issues=[],
            structured_findings=[],
            pin_corrections=[],
            dim_corrections=None,
            critical_evidence_available=False,
        )
        assert merged["next_step"] == "stop_missing_info"

    def test_merge_route_does_not_stop_on_weak_missing_when_evidence_available(self):
        decisions = [
            {
                "next_step": "stop_missing_info",
                "confidence": 0.7,
                "reason": "quality is poor",
                "missing_information": ["more precise land pattern would help"],
            },
        ]
        merged = GenerationPipeline._merge_route_decisions(
            decisions=decisions,
            review_issues=[{"severity": "error", "target": "footprint"}],
            structured_findings=[],
            pin_corrections=[],
            dim_corrections=None,
            critical_evidence_available=True,
        )
        assert merged["next_step"] == "step4_dimensions"

    def test_merge_route_uses_pin_correction_heuristic(self):
        merged = GenerationPipeline._merge_route_decisions(
            decisions=[],
            review_issues=[],
            structured_findings=[],
            pin_corrections=[{"pin_number": "1", "correct_side": "top"}],
            dim_corrections=None,
            critical_evidence_available=False,
        )
        assert merged["next_step"] == "step5_pin_classification"

    def test_merge_route_uses_footprint_error_heuristic(self):
        merged = GenerationPipeline._merge_route_decisions(
            decisions=[],
            review_issues=[{"severity": "error", "target": "footprint"}],
            structured_findings=[],
            pin_corrections=[],
            dim_corrections=None,
            critical_evidence_available=False,
        )
        assert merged["next_step"] == "step4_dimensions"


class TestCriticalInfoStop:
    def test_missing_critical_info_stops_pipeline(self):
        pipeline = GenerationPipeline(AIProviderConfig(api_key="dummy"))
        extraction = PdfExtractionResult(
            full_text="short text",
            pinout_pages=[],
            dimension_pages=[],
            page_images={},
            total_pages=1,
        )
        with pytest.raises(AIValidationError):
            pipeline._ensure_critical_data_available(extraction, checklist=[])


class TestDimensionCandidateScoring:
    def test_out_of_range_dimension_scores_low(self):
        pipeline = GenerationPipeline(AIProviderConfig(api_key="dummy"))
        score, reasons = pipeline._score_dimension_candidate(
            {
                "package_type": "TQFP-32",
                "body_width": 120.0,
                "body_height": 1.0,
                "lead_pitch": 5.0,
                "lead_width": 2.5,
                "lead_count": 8,
            },
            fallback_family=PackageFamily.TQFP,
            pin_count_hint=32,
        )
        assert score < 40
        assert reasons


class TestStructuredRouting:
    def test_structured_footprint_error_routes_to_step4(self):
        merged = GenerationPipeline._merge_route_decisions(
            decisions=[],
            review_issues=[],
            structured_findings=[
                {
                    "target": "footprint",
                    "severity": "error",
                    "code": "pad_overlap",
                    "description": "Pads overlap",
                },
            ],
            pin_corrections=[],
            dim_corrections=None,
            critical_evidence_available=True,
        )
        assert merged["next_step"] == "step4_dimensions"

    def test_structured_symbol_error_routes_to_step5(self):
        merged = GenerationPipeline._merge_route_decisions(
            decisions=[],
            review_issues=[],
            structured_findings=[
                {
                    "target": "symbol",
                    "severity": "error",
                    "code": "pin_number_duplicate",
                    "description": "Duplicate pin number",
                },
            ],
            pin_corrections=[],
            dim_corrections=None,
            critical_evidence_available=True,
        )
        assert merged["next_step"] == "step5_pin_classification"


class TestReviewReferenceSelection:
    def test_symbol_reference_prefers_application_then_pinout(self):
        extraction = PdfExtractionResult(
            full_text="",
            application_pages=[10],
            pinout_pages=[2],
            page_images={2: b"pinout", 10: b"app"},
            total_pages=20,
        )
        image, src = GenerationPipeline._select_symbol_review_reference(extraction)
        assert image == b"app"
        assert src == "application circuit page 11"

    def test_symbol_reference_falls_back_to_pinout(self):
        extraction = PdfExtractionResult(
            full_text="",
            application_pages=[10],
            pinout_pages=[2],
            page_images={2: b"pinout"},
            total_pages=20,
        )
        image, src = GenerationPipeline._select_symbol_review_reference(extraction)
        assert image == b"pinout"
        assert src == "pinout page 3"

    def test_footprint_reference_prefers_dimension(self):
        extraction = PdfExtractionResult(
            full_text="",
            dimension_pages=[30, 40],
            page_images={40: b"dim40", 30: b"dim30"},
            total_pages=50,
        )
        image, src = GenerationPipeline._select_footprint_review_reference(extraction)
        assert image == b"dim30"
        assert src == "dimension page 31"


class _SpyProvider:
    def __init__(self) -> None:
        self.last_usage = type("Usage", (), {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        })()
        self.total_usage = type("Usage", (), {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        })()
        self.calls: list[dict] = []

    def chat_json_with_images(
        self,
        system_prompt: str,
        user_text: str,
        images: list[bytes],
        image_labels: list[str] | None = None,
    ) -> dict:
        self.calls.append({
            "system_prompt": system_prompt,
            "user_text": user_text,
            "image_count": len(images),
            "image_labels": image_labels or [],
        })
        if "schematic symbol" in user_text:
            return {
                "overall_quality": "acceptable",
                "issues": [],
                "suggestions": [],
                "pin_corrections": [],
            }
        return {
            "overall_quality": "acceptable",
            "issues": [],
            "suggestions": [],
            "dimension_corrections": {
                "body_width": None,
                "body_height": None,
                "reason": None,
            },
        }


class TestDualImageReview:
    def test_review_uses_datasheet_and_generated_images(self, monkeypatch):
        pipeline = GenerationPipeline(AIProviderConfig(api_key="dummy"))
        pipeline._provider = _SpyProvider()
        monkeypatch.setattr("llmediter.ai.pipeline._svg_to_png", lambda _svg: b"generated")

        component = ComponentData(
            part_number="TEST",
            package_type="QFN-8",
            package_family=PackageFamily.QFN,
            pins=[PinInfo(number="1", name="VDD", pin_type=PinType.POWER_IN)],
            dimensions=PackageDimensions(body_width=3.0, body_height=3.0, lead_count=8),
        )
        extraction = PdfExtractionResult(
            full_text="",
            application_pages=[4],
            dimension_pages=[8],
            page_images={4: b"app_ref", 8: b"dim_ref"},
            total_pages=10,
        )

        pipeline.review_generated_files(
            component,
            symbol_svg="<svg/>",
            footprint_svg="<svg/>",
            extraction=extraction,
        )

        assert len(pipeline._provider.calls) == 2
        assert pipeline._provider.calls[0]["image_count"] == 2
        assert pipeline._provider.calls[1]["image_count"] == 2


class TestCancellation:
    def test_pipeline_cancel_flag_raises(self):
        pipeline = GenerationPipeline(AIProviderConfig(api_key="dummy"))
        pipeline.request_cancel()
        with pytest.raises(GenerationCancelledError):
            pipeline._check_cancelled()
