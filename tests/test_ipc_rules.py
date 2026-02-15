"""Tests for IPC-7351 rules."""

from llmediter.core.models import PackageDimensions, PackageFamily
from llmediter.generators.ipc_rules import (
    DENSITY_LEAST,
    DENSITY_MOST,
    DENSITY_NOMINAL,
    calculate_land_pattern,
)


class TestIpcLandPattern:
    def test_qfn_nominal(self):
        dims = PackageDimensions(
            body_width=5.0, body_height=5.0,
            lead_pitch=0.5, lead_width=0.25, lead_length=0.4,
            lead_count=32,
        )
        land = calculate_land_pattern(dims, PackageFamily.QFN, DENSITY_NOMINAL)
        assert land.pad_width > 0
        assert land.pad_height > 0
        assert land.courtyard_margin == 0.25

    def test_soic_most_land(self):
        dims = PackageDimensions(
            body_width=3.9, body_height=4.9,
            lead_pitch=1.27, lead_width=0.41, lead_length=0.72,
            lead_count=8,
        )
        land = calculate_land_pattern(dims, PackageFamily.SOIC, DENSITY_MOST)
        assert land.courtyard_margin == 0.50

    def test_least_density_smaller_courtyard(self):
        dims = PackageDimensions(
            body_width=5.0, body_height=5.0,
            lead_pitch=0.5, lead_width=0.25, lead_length=0.4,
            lead_count=32,
        )
        most = calculate_land_pattern(dims, PackageFamily.QFN, DENSITY_MOST)
        least = calculate_land_pattern(dims, PackageFamily.QFN, DENSITY_LEAST)
        assert most.courtyard_margin > least.courtyard_margin

    def test_pad_dimensions_positive(self):
        dims = PackageDimensions(
            body_width=7.0, body_height=7.0,
            lead_pitch=0.5, lead_width=0.3, lead_length=0.6,
            lead_count=48,
        )
        for family in [PackageFamily.QFP, PackageFamily.LQFP, PackageFamily.BGA]:
            land = calculate_land_pattern(dims, family)
            assert land.pad_width > 0
            assert land.pad_height > 0
