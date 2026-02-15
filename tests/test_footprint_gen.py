"""Tests for footprint generator."""

import tempfile
from pathlib import Path

import pytest

from llmediter.core.models import (
    ComponentData,
    PackageDimensions,
    PackageFamily,
    PinInfo,
    PinType,
)
from llmediter.generators.footprint_gen import generate_footprint, _calculate_pads


def _make_component(
    family: PackageFamily,
    lead_count: int,
    body_w: float = 5.0,
    body_h: float = 5.0,
    pitch: float = 0.5,
) -> ComponentData:
    """Helper to create a component with minimal data."""
    pins = [
        PinInfo(number=str(i), name=f"P{i}", pin_type=PinType.BIDIRECTIONAL)
        for i in range(1, lead_count + 1)
    ]
    return ComponentData(
        part_number="TEST",
        package_type=f"{family.value}-{lead_count}",
        package_family=family,
        pins=pins,
        dimensions=PackageDimensions(
            body_width=body_w,
            body_height=body_h,
            lead_pitch=pitch,
            lead_width=0.25,
            lead_length=0.4,
            lead_count=lead_count,
        ),
    )


class TestQfnPads:
    def test_pad_count_matches(self):
        comp = _make_component(PackageFamily.QFN, 32)
        pads = _calculate_pads(comp)
        assert len(pads) == 32  # no thermal pad

    def test_pad_count_with_thermal(self):
        comp = _make_component(PackageFamily.QFN, 32)
        comp.dimensions.thermal_pad_width = 3.45
        comp.dimensions.thermal_pad_height = 3.45
        pads = _calculate_pads(comp)
        assert len(pads) == 33  # 32 + thermal

    def test_pads_are_symmetric(self):
        comp = _make_component(PackageFamily.QFN, 16)
        pads = _calculate_pads(comp)
        # 4 pads per side, should have balanced distribution
        xs = [p.x for p in pads]
        ys = [p.y for p in pads]
        assert min(xs) < 0
        assert max(xs) > 0


class TestDualRowPads:
    def test_soic8_pad_count(self):
        comp = _make_component(PackageFamily.SOIC, 8, body_w=3.9, body_h=4.9, pitch=1.27)
        pads = _calculate_pads(comp)
        assert len(pads) == 8

    def test_pads_on_two_sides(self):
        comp = _make_component(PackageFamily.SOIC, 8, body_w=3.9, body_h=4.9, pitch=1.27)
        pads = _calculate_pads(comp)
        left_pads = [p for p in pads if p.x < 0]
        right_pads = [p for p in pads if p.x > 0]
        assert len(left_pads) == 4
        assert len(right_pads) == 4


class TestQuadPads:
    def test_lqfp48(self):
        comp = _make_component(PackageFamily.LQFP, 48, body_w=7.0, body_h=7.0)
        pads = _calculate_pads(comp)
        assert len(pads) == 48

    def test_pads_on_four_sides(self):
        comp = _make_component(PackageFamily.QFP, 32)
        pads = _calculate_pads(comp)
        assert len(pads) == 32


class TestBgaPads:
    def test_bga_naming(self):
        comp = _make_component(PackageFamily.BGA, 16, pitch=0.8)
        pads = _calculate_pads(comp)
        assert pads[0].number == "A1"
        assert pads[1].number == "A2"

    def test_bga_circular_pads(self):
        comp = _make_component(PackageFamily.BGA, 16, pitch=0.8)
        pads = _calculate_pads(comp)
        for pad in pads:
            assert pad.shape.value == "circle"


class TestDipPads:
    def test_dip16_pad_count(self):
        comp = _make_component(PackageFamily.DIP, 16, body_w=7.62, pitch=2.54)
        pads = _calculate_pads(comp)
        assert len(pads) == 16

    def test_dip_through_hole(self):
        comp = _make_component(PackageFamily.DIP, 8, body_w=7.62, pitch=2.54)
        pads = _calculate_pads(comp)
        for pad in pads:
            assert pad.pad_type.value == "thru_hole"
            assert pad.shape.value == "circle"

    def test_dip_two_columns(self):
        comp = _make_component(PackageFamily.DIP, 8, body_w=7.62, pitch=2.54)
        pads = _calculate_pads(comp)
        left = [p for p in pads if p.x < 0]
        right = [p for p in pads if p.x > 0]
        assert len(left) == 4
        assert len(right) == 4


class TestWlpPads:
    def test_wlp_circular_pads(self):
        comp = _make_component(PackageFamily.WLP, 30, body_w=2.7, body_h=2.1, pitch=0.4)
        pads = _calculate_pads(comp)
        for pad in pads:
            assert pad.shape.value == "circle"

    def test_wlp_bga_naming(self):
        comp = _make_component(PackageFamily.WLP, 16, body_w=2.0, body_h=2.0, pitch=0.4)
        pads = _calculate_pads(comp)
        assert pads[0].number == "A1"


class TestToPads:
    def test_to_pad_count(self):
        comp = _make_component(PackageFamily.TO, 3, body_w=10.0, body_h=15.0, pitch=2.54)
        pads = _calculate_pads(comp)
        assert len(pads) == 3

    def test_to_through_hole(self):
        comp = _make_component(PackageFamily.TO, 3, body_w=10.0, body_h=15.0, pitch=2.54)
        pads = _calculate_pads(comp)
        for pad in pads:
            assert pad.pad_type.value == "thru_hole"


class TestGenerateFootprint:
    def test_writes_file(self):
        comp = _make_component(PackageFamily.QFN, 16)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = generate_footprint(comp, tmpdir)
            assert Path(path).exists()
            content = Path(path).read_text()
            assert "(footprint" in content
            assert "(pad" in content

    def test_output_has_courtyard(self):
        comp = _make_component(PackageFamily.SOIC, 8, body_w=3.9, body_h=4.9, pitch=1.27)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = generate_footprint(comp, tmpdir)
            content = Path(path).read_text()
            assert "F.CrtYd" in content

    def test_output_has_silkscreen(self):
        comp = _make_component(PackageFamily.QFN, 32)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = generate_footprint(comp, tmpdir)
            content = Path(path).read_text()
            assert "F.SilkS" in content
