"""Tests for footprint geometry precheck and router context conversion."""

from llmediter.core.models import (
    ComponentData,
    PackageDimensions,
    PackageFamily,
    PadInfo,
    PinInfo,
    PinType,
)
from llmediter.validators.dfm_validator import (
    evaluate_footprint_geometry,
    issues_to_router_context,
)


def _base_component() -> ComponentData:
    return ComponentData(
        part_number="TEST",
        package_type="QFN-2",
        package_family=PackageFamily.QFN,
        pins=[
            PinInfo(number="1", name="A", pin_type=PinType.INPUT),
            PinInfo(number="2", name="B", pin_type=PinType.OUTPUT),
        ],
        dimensions=PackageDimensions(
            body_width=1.0,
            body_height=1.0,
            lead_pitch=0.5,
            lead_width=0.2,
            lead_length=0.3,
            lead_count=2,
        ),
    )


def test_geometry_precheck_detects_overlap_error():
    component = _base_component()
    component = component.model_copy(update={
        "pads": [
            PadInfo(number="1", x=0.0, y=0.0, width=0.8, height=0.8),
            PadInfo(number="2", x=0.1, y=0.1, width=0.8, height=0.8),
        ]
    })

    issues, score = evaluate_footprint_geometry(component)

    assert any(i.code == "pad_overlap" and i.level == "error" for i in issues)
    assert score < 80


def test_geometry_issues_convert_to_router_context():
    component = _base_component()
    component = component.model_copy(update={
        "pads": [
            PadInfo(number="1", x=0.0, y=0.0, width=0.8, height=0.8),
            PadInfo(number="2", x=0.1, y=0.1, width=0.8, height=0.8),
        ]
    })
    issues, _ = evaluate_footprint_geometry(component)
    context = issues_to_router_context(issues, target="footprint")

    assert context
    assert all("code" in item for item in context)
    assert any(item["target"] == "footprint" for item in context)
