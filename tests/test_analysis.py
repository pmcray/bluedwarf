"""Unit tests for survey volume, completeness, and Poisson space-density upper limits."""

from __future__ import annotations

import math

import pytest

from bluedwarf.analysis import (
    LOCAL_M_DWARF_DENSITY_PC3,
    compute_space_density_upper_limit,
    disk_effective_volume_pc3,
    poisson_upper_limit,
    spherical_shell_volume_pc3,
)


def test_poisson_upper_limit_exact_zero_and_positive_detections() -> None:
    # For k=0 at 95% CL, exact limit is -ln(0.05) = 2.99573227...
    assert math.isclose(poisson_upper_limit(0, 0.95), -math.log(0.05), rel_tol=1e-6)
    # Strictly increasing with k and with confidence level
    assert poisson_upper_limit(1, 0.95) > poisson_upper_limit(0, 0.95)
    assert poisson_upper_limit(0, 0.99) > poisson_upper_limit(0, 0.95)

    with pytest.raises(ValueError, match="n_detections"):
        poisson_upper_limit(-1)
    with pytest.raises(ValueError, match="confidence_level"):
        poisson_upper_limit(0, 1.5)


def test_spherical_and_disk_effective_volumes() -> None:
    v100 = spherical_shell_volume_pc3(100.0)
    assert math.isclose(v100, (4.0 / 3.0) * math.pi * (100.0**3), rel_tol=1e-9)

    # Galactic latitude cut |b| >= 30 deg leaves sin(30) = 0.5 removed -> 50% of sky
    v100_lat30 = spherical_shell_volume_pc3(100.0, min_abs_gal_lat_deg=30.0)
    assert math.isclose(v100_lat30, 0.5 * v100, rel_tol=1e-9)

    # Exponential disk effective volume approaches spherical volume when h_z >> d_max,
    # and is strictly smaller than geometric volume when d_max ~ h_z
    v_disk_huge_hz = disk_effective_volume_pc3(100.0, scale_height_pc=1.0e6)
    assert math.isclose(v_disk_huge_hz, v100, rel_tol=1e-3)

    v_disk_400 = disk_effective_volume_pc3(400.0, scale_height_pc=300.0)
    v_geom_400 = spherical_shell_volume_pc3(400.0)
    assert 0.3 * v_geom_400 < v_disk_400 < 0.8 * v_geom_400


def test_compute_space_density_upper_limit_for_null_blue_dwarf_survey() -> None:
    res = compute_space_density_upper_limit(
        "blue-dwarf",
        n_detections=0,
        distance_max_pc=400.0,
        completeness=0.85,
        scale_height_pc=300.0,
        reference_density_pc3=LOCAL_M_DWARF_DENSITY_PC3,
        reference_label="local M-dwarf density",
    )
    assert res.n_detections == 0
    assert res.effective_volume_pc3 > 1.0e8
    assert res.density_upper_limit_pc3 < 5.0e-8
    assert res.fraction_of_reference is not None
    assert res.fraction_of_reference < 1.0e-6


def test_upper_limit_without_disk_scale_height_and_validation() -> None:
    res_sphere = compute_space_density_upper_limit(
        "black-dwarf",
        n_detections=0,
        distance_max_pc=100.0,
        completeness=0.5,
        scale_height_pc=None,
    )
    assert math.isclose(
        res_sphere.effective_volume_pc3, 0.5 * res_sphere.geometric_volume_pc3, rel_tol=1e-9
    )

    with pytest.raises(ValueError, match="completeness"):
        compute_space_density_upper_limit(
            "blue-dwarf", n_detections=0, distance_max_pc=100.0, completeness=0.0
        )
    with pytest.raises(ValueError, match="Invalid distance bounds"):
        spherical_shell_volume_pc3(50.0, distance_min_pc=60.0)
    with pytest.raises(ValueError, match="scale_height_pc"):
        disk_effective_volume_pc3(100.0, scale_height_pc=-10.0)
    with pytest.raises(ValueError, match="sky_fraction"):
        spherical_shell_volume_pc3(100.0, sky_fraction=1.5)
    with pytest.raises(ValueError, match="min_abs_gal_lat_deg"):
        spherical_shell_volume_pc3(100.0, min_abs_gal_lat_deg=95.0)

