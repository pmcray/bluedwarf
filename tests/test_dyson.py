"""Unit tests for the Dyson Swarm / Kardashev Type II IR-excess pipeline."""

from __future__ import annotations

import math

import polars as pl
import pytest

from bluedwarf.pipelines import (
    build_gaia_dyson_adql,
    compute_wise_colors,
    match_star_forming_region,
    select_dyson_swarm_candidates,
)
from bluedwarf.sed import BANDS, blackbody_flux_jy, flux_jy_to_mag

PC_TO_M = 3.0856775814913673e16
R_SUN_M = 6.957e8


def _make_dyson_row(
    *,
    source_id: int,
    star_teff_k: float,
    star_radius_rsun: float,
    distance_pc: float,
    ir_teff_k: float | None = None,
    gamma: float = 0.0,
    cc_flags: str = "0000",
    ext_flag: int = 0,
    var_flag: str = "0000",
    ruwe: float = 1.0,
    n_neighbours: int = 1,
) -> dict[str, object]:
    """Build a synthetic Gaia x AllWISE row with optional Dyson waste-heat blackbody."""
    theta_star = (star_radius_rsun * R_SUN_M) / (distance_pc * PC_TO_M)
    theta_ir = 0.0
    if ir_teff_k is not None and gamma > 0.0:
        ratio = gamma / (1.0 - gamma)
        theta_ir = theta_star * math.sqrt(ratio * ((star_teff_k / ir_teff_k) ** 4))

    mags: dict[str, float] = {}
    for bname in ("BP", "G", "RP", "W1", "W2", "W3", "W4"):
        band = BANDS[bname]
        flux = float(blackbody_flux_jy(band.wavelength_um, star_teff_k, theta_star))
        if ir_teff_k is not None and theta_ir > 0.0:
            flux += float(blackbody_flux_jy(band.wavelength_um, ir_teff_k, theta_ir))
        mags[bname] = flux_jy_to_mag(flux, band.zero_point_jy)

    plx = 1000.0 / distance_pc
    return {
        "source_id": source_id,
        "ra": 192.0 + source_id * 0.01,
        "dec": 27.0,
        "parallax": plx,
        "parallax_error": plx / 50.0,
        "parallax_over_error": 50.0,
        "pmra": 15.0,
        "pmdec": -10.0,
        "ruwe": ruwe,
        "phot_g_mean_mag": mags["G"],
        "phot_bp_mean_mag": mags["BP"],
        "phot_rp_mean_mag": mags["RP"],
        "bp_rp": mags["BP"] - mags["RP"],
        "allwise_n_neighbours": n_neighbours,
        "w1mpro": mags["W1"],
        "w1mpro_error": 0.02,
        "w2mpro": mags["W2"],
        "w2mpro_error": 0.02,
        "w3mpro": mags["W3"],
        "w3mpro_error": 0.03,
        "w4mpro": mags["W4"],
        "w4mpro_error": 0.05,
        "cc_flags": cc_flags,
        "ext_flag": ext_flag,
        "var_flag": var_flag,
    }


def test_build_gaia_dyson_adql_and_validation() -> None:
    sql = build_gaia_dyson_adql(
        release="gaiadr3",
        include_2mass=True,
        limit=250,
        min_parallax_mas=5.0,
        max_parallax_mas=10.0,
        min_w1_minus_w3=0.7,
        require_w4=True,
    )
    assert "SELECT TOP 250" in sql
    assert "INNER JOIN gaiadr3.allwise_best_neighbour" in sql
    assert "LEFT OUTER JOIN gaiadr3.tmass_psc_xsc_best_neighbour" in sql
    assert "g.parallax < 10.0" in sql
    assert "(w.w1mpro - w.w3mpro) >= 0.7" in sql
    assert "w.w4mpro IS NOT NULL" in sql
    assert "w.cc_flags = '0000'" in sql
    assert "xm.number_of_neighbours = 1" in sql

    with pytest.raises(ValueError, match="Unsupported Gaia x AllWISE release"):
        build_gaia_dyson_adql(release="gaiadr4")


def test_select_dyson_swarm_candidates_ranks_clean_swarm_above_contaminants() -> None:
    rows = [
        # 1. Normal solar-type star with no IR excess (rejected)
        _make_dyson_row(source_id=1, star_teff_k=5772.0, star_radius_rsun=1.0, distance_pc=30.0),
        # 2. Clean G2V partial Dyson swarm (T_ir = 320 K, gamma = 12%)
        _make_dyson_row(
            source_id=100,
            star_teff_k=5772.0,
            star_radius_rsun=1.0,
            distance_pc=40.0,
            ir_teff_k=320.0,
            gamma=0.12,
        ),
        # 3. Dusty red giant / AGB star (same IR excess, but luminous giant R = 12 R_sun)
        _make_dyson_row(
            source_id=200,
            star_teff_k=4000.0,
            star_radius_rsun=12.0,
            distance_pc=120.0,
            ir_teff_k=320.0,
            gamma=0.12,
        ),
        # 4. Extended/contaminated WISE artifact (rejected by cc_flags / ext_flag)
        _make_dyson_row(
            source_id=300,
            star_teff_k=5500.0,
            star_radius_rsun=1.0,
            distance_pc=50.0,
            ir_teff_k=300.0,
            gamma=0.15,
            cc_flags="H000",
        ),
        # 5. Variable YSO / pre-MS star sitting well above the main sequence
        _make_dyson_row(
            source_id=400,
            star_teff_k=4800.0,
            star_radius_rsun=2.2,
            distance_pc=80.0,
            ir_teff_k=350.0,
            gamma=0.10,
            var_flag="8870",
        ),
    ]

    df = pl.DataFrame(rows)
    colored = compute_wise_colors(df)
    assert "w1_minus_w3" in colored.columns

    res = select_dyson_swarm_candidates(df, fit_sed=True)
    ids = res["source_id"].to_list()
    assert 1 not in ids
    assert 300 not in ids
    assert ids[0] == 100

    top = res.row(0, named=True)
    assert top["contaminant_flags"] == "clean"
    assert top["dyson_score"] > 0.75
    assert math.isclose(top["dyson_ir_teff_k"], 320.0, rel_tol=0.06)
    assert math.isclose(top["dyson_gamma"], 0.12, rel_tol=0.10)
    assert top["dyson_delta_bic"] > 50.0

    by_id = {r["source_id"]: r for r in res.iter_rows(named=True)}
    if 200 in by_id:
        assert "giant_or_agb_dust_shell" in by_id[200]["contaminant_flags"]
        assert by_id[200]["dyson_score"] < top["dyson_score"]
    if 400 in by_id:
        assert "above_ms_possible_yso_or_pms_disk" in by_id[400]["contaminant_flags"]
        assert "high_wise_variability" in by_id[400]["contaminant_flags"]
        assert by_id[400]["dyson_score"] < top["dyson_score"]


def test_dyson_sfr_and_galactic_plane_vetting() -> None:
    assert match_star_forming_region(68.5, 24.5, 140.0) == "taurus_auriga"
    assert match_star_forming_region(68.5, 24.5, 40.0) is None
    assert match_star_forming_region(192.8, 27.1, 140.0) is None

    taurus_yso = _make_dyson_row(
        source_id=500,
        star_teff_k=4200.0,
        star_radius_rsun=0.7,
        distance_pc=140.0,
        ir_teff_k=300.0,
        gamma=0.10,
    )
    taurus_yso["ra"] = 68.2
    taurus_yso["dec"] = 24.1

    res = select_dyson_swarm_candidates(pl.DataFrame([taurus_yso]), fit_sed=True)
    assert res["sfr_association"][0] == "taurus_auriga"
    assert "in_star_forming_region:taurus_auriga" in res["contaminant_flags"][0]


def test_dyson_galactic_plane_crowding_and_empty_inputs() -> None:
    # Galactic center sightline (RA=266.4, Dec=-29.0 -> b ~ 0 deg)
    gp_star = _make_dyson_row(
        source_id=600,
        star_teff_k=5500.0,
        star_radius_rsun=1.0,
        distance_pc=50.0,
        ir_teff_k=300.0,
        gamma=0.10,
    )
    gp_star["ra"] = 266.4
    gp_star["dec"] = -29.0
    gp_star["ipd_frac_multi_peak"] = 8

    res = select_dyson_swarm_candidates(pl.DataFrame([gp_star]), fit_sed=True)
    assert "low_galactic_latitude_crowding" in res["contaminant_flags"][0]
    assert "ipd_multi_peak_blend" in res["contaminant_flags"][0]

    empty_df = pl.DataFrame([gp_star]).clear()
    res_empty = select_dyson_swarm_candidates(empty_df, fit_sed=True)
    assert res_empty.is_empty()
    assert "dyson_score" in res_empty.columns

