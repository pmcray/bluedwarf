"""Unit tests for SED assembly, Vega flux conversion, and blackbody fitting."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from bluedwarf.sed import (
    BANDS,
    Sed,
    blackbody_flux_jy,
    build_seds_from_dataframe,
    fit_single_blackbody,
    fit_two_component_blackbody,
    flux_jy_to_mag,
    ir_excess_significance,
    mag_to_flux_jy,
)

PC_TO_M = 3.0856775814913673e16
R_SUN_M = 6.957e8


def _synthetic_catalog_row(
    *,
    source_id: int,
    teff_k: float,
    radius_rsun: float,
    distance_pc: float,
    bands: tuple[str, ...] = ("BP", "G", "RP", "J", "H", "Ks", "W1", "W2", "W3", "W4"),
    ir_teff_k: float | None = None,
    ir_gamma: float = 0.0,
) -> dict[str, float | int]:
    """Generate noiseless synthetic Vega photometry for a blackbody (or star + Dyson shell)."""
    theta_star = (radius_rsun * R_SUN_M) / (distance_pc * PC_TO_M)
    row: dict[str, float | int] = {
        "source_id": source_id,
        "parallax": 1000.0 / distance_pc,
        "parallax_error": 0.05,
    }

    theta_ir = 0.0
    if ir_teff_k is not None and ir_gamma > 0.0:
        ratio = ir_gamma / (1.0 - ir_gamma)
        theta_ir = theta_star * math.sqrt(ratio * ((teff_k / ir_teff_k) ** 4))

    for bname in bands:
        band = BANDS[bname]
        flux = float(blackbody_flux_jy(band.wavelength_um, teff_k, theta_star))
        if ir_teff_k is not None and theta_ir > 0.0:
            flux += float(blackbody_flux_jy(band.wavelength_um, ir_teff_k, theta_ir))
        mag = flux_jy_to_mag(flux, band.zero_point_jy)
        row[band.mag_columns[0]] = mag
        if band.err_columns:
            row[band.err_columns[0]] = 0.02

    return row


def test_mag_flux_roundtrip() -> None:
    zp = BANDS["G"].zero_point_jy
    flux = mag_to_flux_jy(10.0, zp)
    assert math.isclose(flux, zp * 1e-4, rel_tol=1e-12)
    assert math.isclose(flux_jy_to_mag(flux, zp), 10.0, abs_tol=1e-12)

    with pytest.raises(ValueError, match="positive"):
        flux_jy_to_mag(0.0, zp)


def test_sed_from_mapping_drops_wise_upper_limits() -> None:
    row = {
        "source_id": 123,
        "parallax": 50.0,
        "parallax_error": 0.5,
        "phot_g_mean_mag": 10.0,
        "phot_bp_mean_mag": 10.4,
        "phot_rp_mean_mag": 9.5,
        "w1mpro": 8.0,
        "w1mpro_error": 0.02,
        "w3mpro": 7.5,
        "w3mpro_error": None,  # WISE 95% upper limit
    }
    sed = Sed.from_mapping(row)
    assert sed.source_id == 123
    assert math.isclose(sed.distance_pc or 0.0, 20.0)
    assert "W1" in sed.band_names
    assert "W3" not in sed.band_names

    sed_keep = Sed.from_mapping(row, drop_wise_upper_limits=False)
    assert "W3" in sed_keep.band_names


def test_fit_single_blackbody_recovers_sun_and_blue_dwarf() -> None:
    # 1. Solar analog at 10 pc (IAU 2015 nominal T_eff = 5772 K -> 1.000 L_sun)
    sun_row = _synthetic_catalog_row(
        source_id=1, teff_k=5772.0, radius_rsun=1.0, distance_pc=10.0
    )
    sun_sed = Sed.from_mapping(sun_row)
    sun_fit = fit_single_blackbody(sun_sed)

    assert math.isclose(sun_fit.teff_k, 5772.0, rel_tol=1e-3)
    assert sun_fit.radius_rsun is not None
    assert math.isclose(sun_fit.radius_rsun, 1.0, rel_tol=1e-3)
    assert sun_fit.luminosity_lsun is not None
    assert math.isclose(sun_fit.luminosity_lsun, 1.0, rel_tol=2e-3)
    assert sun_fit.reduced_chi2 < 1e-6

    # 2. Theoretical Blue Dwarf (hot, compact low-mass star)
    bd_row = _synthetic_catalog_row(
        source_id=2, teff_k=5600.0, radius_rsun=0.14, distance_pc=25.0
    )
    bd_fit = fit_single_blackbody(Sed.from_mapping(bd_row))
    assert math.isclose(bd_fit.teff_k, 5600.0, rel_tol=1e-3)
    assert bd_fit.radius_rsun is not None
    assert math.isclose(bd_fit.radius_rsun, 0.14, rel_tol=1e-3)


def test_fit_single_blackbody_recovers_cold_black_dwarf() -> None:
    cold_row = _synthetic_catalog_row(
        source_id=3,
        teff_k=1400.0,
        radius_rsun=0.011,
        distance_pc=5.0,
        bands=("RP", "J", "H", "Ks", "W1", "W2", "W3"),
    )
    fit = fit_single_blackbody(Sed.from_mapping(cold_row))
    assert math.isclose(fit.teff_k, 1400.0, rel_tol=2e-3)
    assert fit.radius_rsun is not None
    assert math.isclose(fit.radius_rsun, 0.011, rel_tol=2e-3)


def test_fit_two_component_blackbody_detects_dyson_swarm_ir_excess() -> None:
    dyson_row = _synthetic_catalog_row(
        source_id=42,
        teff_k=5800.0,
        radius_rsun=1.0,
        distance_pc=50.0,
        ir_teff_k=300.0,
        ir_gamma=0.15,
    )
    sed = Sed.from_mapping(dyson_row, rel_error_floor=0.02)
    single = fit_single_blackbody(sed)
    excess = ir_excess_significance(single, bands=("W3", "W4"))

    assert excess["W3"] > 5.0
    assert excess["W4"] > 10.0

    two = fit_two_component_blackbody(sed, single_fit=single)
    assert two.delta_bic > 100.0
    assert math.isclose(two.star_teff_k, 5800.0, rel_tol=0.02)
    assert math.isclose(two.ir_teff_k, 300.0, rel_tol=0.05)
    assert math.isclose(two.gamma_dyson, 0.15, rel_tol=0.08)
    assert np.all(np.isfinite(two.model_flux_jy(sed.wavelengths_um)))


def test_build_seds_from_dataframe() -> None:
    rows = [
        _synthetic_catalog_row(source_id=10, teff_k=5000.0, radius_rsun=0.8, distance_pc=20.0),
        _synthetic_catalog_row(source_id=11, teff_k=3500.0, radius_rsun=0.3, distance_pc=15.0),
    ]
    df = pl.DataFrame(rows)
    seds = build_seds_from_dataframe(df)
    assert len(seds) == 2
    assert [s.source_id for s in seds] == [10, 11]


def test_sed_edge_cases_and_validation() -> None:
    # Unknown band rejected
    with pytest.raises(ValueError, match="Unknown photometric band"):
        Sed.from_mapping({"source_id": 1}, bands=("NOT_A_BAND",))

    # Distance falls back to distance_gspphot when parallax is missing or negative
    sed_fallback = Sed.from_mapping(
        {
            "source_id": 99,
            "parallax": -0.5,
            "distance_gspphot": 120.0,
            "phot_g_mean_mag": 12.0,
            "phot_rp_mean_mag": 11.4,
        }
    )
    assert sed_fallback.distance_pc == 120.0
    assert sed_fallback.get_point("G") is not None
    assert sed_fallback.get_point("W4") is None

    # Fitting with < 2 bands raises ValueError
    one_band = Sed.from_mapping({"source_id": 1, "phot_g_mean_mag": 12.0})
    with pytest.raises(ValueError, match="at least 2 photometric bands"):
        fit_single_blackbody(one_band)

    # Two-component fitting with < 4 bands raises ValueError
    two_band = Sed.from_mapping(
        {"source_id": 1, "phot_bp_mean_mag": 12.5, "phot_rp_mean_mag": 11.5}
    )
    with pytest.raises(ValueError, match="at least 4 photometric bands"):
        fit_two_component_blackbody(two_band)

    # Invalid temperature bounds raise ValueError
    with pytest.raises(ValueError, match="Invalid teff_bounds"):
        fit_single_blackbody(two_band, teff_bounds=(5000.0, 2000.0))


def test_sed_reads_2mass_xsc_aperture_columns() -> None:
    row = {
        "designation": "2MASX_TEST",
        "j_m_k20fe": 11.5,
        "j_msig_k20fe": 0.03,
        "h_m_k20fe": 10.8,
        "h_msig_k20fe": 0.03,
        "k_m_k20fe": 10.5,
        "k_msig_k20fe": 0.03,
        "w1mpro": 10.4,
        "w1sigmpro": 0.03,
    }
    sed = Sed.from_mapping(row)
    assert sed.source_id == "2MASX_TEST"
    assert sed.band_names == ("J", "H", "Ks", "W1")

