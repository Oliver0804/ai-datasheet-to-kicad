"""Tests for symbol generator."""

import tempfile
from pathlib import Path

from llmediter.core.models import (
    ComponentData,
    PackageDimensions,
    PackageFamily,
    PinInfo,
    PinSide,
    PinType,
)
from llmediter.generators.symbol_gen import generate_symbol


def _make_component_with_classified_pins() -> ComponentData:
    """Create a component with pins assigned to sides."""
    pins = [
        PinInfo(number="1", name="VCC", pin_type=PinType.POWER_IN, side=PinSide.TOP),
        PinInfo(number="2", name="GND", pin_type=PinType.POWER_IN, side=PinSide.BOTTOM),
        PinInfo(number="3", name="SDA", pin_type=PinType.BIDIRECTIONAL, side=PinSide.LEFT),
        PinInfo(number="4", name="SCL", pin_type=PinType.INPUT, side=PinSide.LEFT),
        PinInfo(number="5", name="OUT1", pin_type=PinType.OUTPUT, side=PinSide.RIGHT),
        PinInfo(number="6", name="OUT2", pin_type=PinType.OUTPUT, side=PinSide.RIGHT),
        PinInfo(number="7", name="NC", pin_type=PinType.NO_CONNECT, side=PinSide.BOTTOM),
        PinInfo(number="8", name="EN", pin_type=PinType.INPUT, side=PinSide.LEFT),
    ]
    return ComponentData(
        part_number="TEST-IC",
        package_type="SOIC-8",
        package_family=PackageFamily.SOIC,
        pins=pins,
        dimensions=PackageDimensions(
            body_width=3.9,
            body_height=4.9,
            lead_pitch=1.27,
            lead_width=0.41,
            lead_length=0.72,
            lead_count=8,
        ),
    )


class TestGenerateSymbol:
    def test_writes_file(self):
        comp = _make_component_with_classified_pins()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = generate_symbol(comp, tmpdir)
            assert Path(path).exists()
            content = Path(path).read_text()
            assert "(kicad_symbol_lib" in content

    def test_contains_all_pins(self):
        comp = _make_component_with_classified_pins()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = generate_symbol(comp, tmpdir)
            content = Path(path).read_text()
            for pin in comp.pins:
                assert f'"{pin.name}"' in content
                assert f'"{pin.number}"' in content

    def test_contains_rectangle(self):
        comp = _make_component_with_classified_pins()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = generate_symbol(comp, tmpdir)
            content = Path(path).read_text()
            assert "(rectangle" in content

    def test_pin_types_correct(self):
        comp = _make_component_with_classified_pins()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = generate_symbol(comp, tmpdir)
            content = Path(path).read_text()
            assert "(pin power_in line" in content
            assert "(pin output line" in content
            assert "(pin input line" in content
            assert "(pin bidirectional line" in content
