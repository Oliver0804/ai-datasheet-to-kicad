"""Shared test fixtures."""

from pathlib import Path

import pytest

from llmediter.core.models import (
    ComponentData,
    PackageDimensions,
    PadShape,
    PadType,
    PinInfo,
    PinSide,
    PinType,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_qfn32_pins() -> list[PinInfo]:
    """Sample QFN-32 pin list."""
    pins = []
    for i in range(1, 33):
        if i in (7, 15, 31):
            pins.append(PinInfo(number=str(i), name="VCC", pin_type=PinType.POWER_IN))
        elif i in (8, 16, 32):
            pins.append(PinInfo(number=str(i), name="GND", pin_type=PinType.POWER_IN))
        else:
            pins.append(PinInfo(number=str(i), name=f"IO{i}", pin_type=PinType.BIDIRECTIONAL))
    return pins


@pytest.fixture
def sample_qfn32_dimensions() -> PackageDimensions:
    """Sample QFN-32 package dimensions."""
    return PackageDimensions(
        body_width=5.0,
        body_height=5.0,
        lead_pitch=0.5,
        lead_width=0.25,
        lead_length=0.4,
        lead_count=32,
        thermal_pad_width=3.45,
        thermal_pad_height=3.45,
    )


@pytest.fixture
def sample_component(
    sample_qfn32_pins: list[PinInfo],
    sample_qfn32_dimensions: PackageDimensions,
) -> ComponentData:
    """Sample QFN-32 component data."""
    return ComponentData(
        part_number="ESP32-S3",
        package_type="QFN-32",
        package_family="QFN",
        manufacturer="Espressif",
        description="WiFi + BLE SoC",
        pins=sample_qfn32_pins,
        dimensions=sample_qfn32_dimensions,
    )
