"""Unit tests for Blue Dwarf and Black Dwarf candidate filtering pipelines."""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl
import pytest

from bluedwarf.pipelines import (
    build_gaia_black_dwarf_adql,
    build_gaia_blue_dwarf_adql,
    compute_hr_features,
    select_black_dwarf_candidates,
    select_blue_dwarf_candidates,
    select_catwise_black_dwarf_candidates,
)
from bluedwarf.sed import BANDS, blackbody_flux_jy, flux_jy_to_mag

PC_TO_M = 3.0856775814913673e16
R_SUN_M = 6.957e8


def _make_star_row(
    *,
    source_id: int,
    teff_k: float,
    radius_rsun: float,
    distance_pc: float,
    pmra: float = 20.0,
    pmdec: float = -15.0,
    ruwe: float = 1.0,
    parallax_over_error: float = 50.0,
    companion_teff_k: float | None = None,
    companion_radius_rsun: float = 0.0,
) -> dict[str, float | int]:
    """Build a synthetic Gaia x AllWISE catalog row from blackbody physics."""
    theta = (radius_rsun * R_SUN_M) / (distance_pc * PC_TO_M)
    theta_comp = (companion_radius_rsun * R_SUN_M) / (distance_pc * PC_TO_M)
    plx = 1000.0 / distance_pc

    mags: dict[str, float] = {}
    for bname in ("BP", "G", "RP", "W1", "W2", "W3"):
        band = BANDS[bname]
        f = float(blackbody_flux_jy(band.wavelength_um, teff_k, theta))
        if companion_teff_k is not None and theta_comp > 0.0:
            f += float(blackbody_flux_jy(band.wavelength_um, companion_teff_k, theta_comp))
        mags[bname] = flux_jy_to_mag(f, band.zero_point_jy)

    return {
        "source_id": source_id,
        "ra": 180.0 + source_id * 0.01,
        "dec": 10.0,
        "parallax": plx,
        "parallax_error": plx / parallax_over_error,
        "parallax_over_error": parallax_over_error,
        "pmra": pmra,
        "pmdec": pmdec,
        "ruwe": ruwe,
        "phot_g_mean_mag": mags["G"],
        "phot_bp_mean_mag": mags["BP"],
        "phot_rp_mean_mag": mags["RP"],
        "bp_rp": mags["BP"] - mags["RP"],
        "w1mpro": mags["W1"],
        "w1mpro_error": 0.02,
        "w2mpro": mags["W2"],
        "w2mpro_error": 0.02,
        "w3mpro": mags["W3"],
        "w3mpro_error": 0.04,
    }


def test_compute_hr_features_calculates_abs_mag_vtan_and_loci() -> None:
    sun = _make_star_row(
        source_id=1, teff_k=5778.0, radius_rsun=1.0, distance_pc=10.0, pmra=30.0, pmdec=40.0
    )
    df = compute_hr_features(pl.DataFrame([sun]))

    assert math.isclose(df["distance_pc"][0], 10.0, rel_tol=1e-6)
    assert math.isclose(df["pm_total_mas_yr"][0], 50.0, rel_tol=1e-6)
    # 50 mas/yr at 10 pc -> 2.37 km/s
    assert math.isclose(df["v_tan_km_s"][0], 4.74047 * 50.0 / 100.0, rel_tol=1e-5)
    # Solar blackbody sits very close to the empirical MS locus
    assert abs(df["delta_mg_below_ms"][0]) < 0.6
    assert df["delta_mg_above_wd"][0] > 8.0


def test_select_blue_dwarf_candidates_ranks_true_blue_dwarf_above_contaminants() -> None:
    rows = [
        # 1. Normal solar-type main-sequence star (should be rejected)
        _make_star_row(source_id=1, teff_k=5778.0, radius_rsun=1.0, distance_pc=20.0),
        # 2. Normal M dwarf (should be rejected)
        _make_star_row(source_id=2, teff_k=3300.0, radius_rsun=0.35, distance_pc=10.0),
        # 3. Normal 8000 K white dwarf (should be rejected: on WD sequence)
        _make_star_row(source_id=3, teff_k=8000.0, radius_rsun=0.012, distance_pc=15.0),
        # 4. True theoretical Blue Dwarf (T=5600 K, R=0.14 R_sun, clean disk kinematics)
        _make_star_row(source_id=100, teff_k=5600.0, radius_rsun=0.14, distance_pc=25.0),
        # 5. Halo-kinematics extreme subdwarf in gap (high v_tan > 200 km/s)
        _make_star_row(
            source_id=200,
            teff_k=5400.0,
            radius_rsun=0.28,
            distance_pc=40.0,
            pmra=1100.0,
            pmdec=400.0,
        ),
        # 6. Unresolved WD (15000 K, 0.013 R_sun) + M-dwarf (3000 K, 0.16 R_sun) binary
        #    falling in the HR gap, with terrible single-blackbody SED fit!
        _make_star_row(
            source_id=300,
            teff_k=15000.0,
            radius_rsun=0.013,
            distance_pc=30.0,
            companion_teff_k=3000.0,
            companion_radius_rsun=0.16,
        ),
    ]
    df = pl.DataFrame(rows)
    res = select_blue_dwarf_candidates(df, fit_sed=True)

    selected_ids = res["source_id"].to_list()
    assert 1 not in selected_ids
    assert 2 not in selected_ids
    assert 3 not in selected_ids
    # The genuine Blue Dwarf must rank #1 and be flagged clean
    assert selected_ids[0] == 100
    assert res["contaminant_flags"][0] == "clean"
    assert res["blue_dwarf_score"][0] > 0.75
    assert math.isclose(res["sed_teff_k"][0], 5600.0, rel_tol=0.02)
    assert math.isclose(res["sed_radius_rsun"][0], 0.14, rel_tol=0.02)

    # Check contaminant flags on the halo star and composite WD+M binary
    by_id = {row["source_id"]: row for row in res.iter_rows(named=True)}
    if 200 in by_id:
        assert "high_vtan_halo_subdwarf" in by_id[200]["contaminant_flags"]
    if 300 in by_id:
        assert "poor_single_bb_fit_possible_binary" in by_id[300]["contaminant_flags"]
        assert by_id[300]["blue_dwarf_score"] < by_id[100]["blue_dwarf_score"]


def test_select_black_dwarf_candidates_separates_degenerate_from_brown_dwarf() -> None:
    rows = [
        # 1. Normal warm white dwarf (6500 K, M_G ~ 13.5 -> rejected by M_G threshold)
        _make_star_row(source_id=1, teff_k=6500.0, radius_rsun=0.012, distance_pc=15.0),
        # 2. Old cosmic-age cool white dwarf (~3600 K, R=0.011 R_sun)
        _make_star_row(
            source_id=2, teff_k=3600.0, radius_rsun=0.011, distance_pc=10.0, pmra=500.0, pmdec=200.0
        ),
        # 3. Anomalous ultra-cool Black Dwarf (2200 K, R=0.011 R_sun, high PM)
        _make_star_row(
            source_id=99,
            teff_k=2200.0,
            radius_rsun=0.011,
            distance_pc=5.0,
            pmra=1200.0,
            pmdec=-800.0,
        ),
        # 4. Ultra-cool brown dwarf (2200 K, R=0.10 R_sun) — ~10x larger radius!
        _make_star_row(
            source_id=50,
            teff_k=2200.0,
            radius_rsun=0.10,
            distance_pc=8.0,
            pmra=400.0,
            pmdec=100.0,
        ),
    ]
    df = pl.DataFrame(rows)
    res = select_black_dwarf_candidates(df, fit_sed=True)

    assert not res.is_empty()
    assert res["source_id"][0] == 99
    assert res["contaminant_flags"][0] == "clean"
    assert res["sed_radius_rsun"][0] < 0.02
    assert res["sed_teff_k"][0] < 2500.0

    # Normal warm WD rejected; cool 3600 K WD flagged as above cosmic cooling floor
    by_id = {row["source_id"]: row for row in res.iter_rows(named=True)}
    assert 1 not in by_id
    if 2 in by_id:
        assert "above_cosmic_cooling_floor" in by_id[2]["contaminant_flags"]
        assert by_id[99]["black_dwarf_score"] > by_id[2]["black_dwarf_score"]
    if 50 in by_id:
        assert "non_degenerate_radius_possible_brown_dwarf" in by_id[50]["contaminant_flags"]


def test_select_catwise_black_dwarf_candidates_flags_optical_dropouts() -> None:
    catwise_df = pl.DataFrame(
        {
            "source_name": [
                "J01_SLOW_GAL",
                "J02_COLD_WITH_GAIA",
                "J03_COLD_DROPOUT",
                "J04_W1_DROP",
            ],
            "ra": [10.0, 20.0, 30.0, 40.0],
            "dec": [5.0, 5.0, 5.0, 5.0],
            "w1mpro": [16.5, 16.2, 16.8, None],
            "w2mpro": [15.0, 14.8, 14.5, 15.2],
            "w2snr": [12.0, 15.0, 18.0, 10.0],
            "pmra": [0.01, 0.30, 0.45, 0.60],
            "pmdec": [0.01, -0.10, 0.25, -0.20],
            "sigpmra": [0.02, 0.02, 0.02, 0.03],
            "sigpmdec": [0.02, 0.02, 0.02, 0.03],
            "cc_flags": ["0000", "0000", "0000", "0000"],
        }
    )
    gaia_df = pl.DataFrame({"source_id": [1], "ra": [20.0002], "dec": [5.0001]})

    res = select_catwise_black_dwarf_candidates(catwise_df, gaia_df=gaia_df)
    names = res["source_name"].to_list()
    assert "J01_SLOW_GAL" not in names
    assert set(names) == {"J02_COLD_WITH_GAIA", "J03_COLD_DROPOUT", "J04_W1_DROP"}

    by_name = {r["source_name"]: r for r in res.iter_rows(named=True)}
    assert by_name["J02_COLD_WITH_GAIA"]["has_gaia_counterpart"] is True
    assert by_name["J03_COLD_DROPOUT"]["has_gaia_counterpart"] is False
    assert by_name["J04_W1_DROP"]["has_gaia_counterpart"] is False
    # W1-dropout + no Gaia counterpart should score highest
    assert names[0] == "J04_W1_DROP"


def test_archive_adql_builders() -> None:
    blue_sql = build_gaia_blue_dwarf_adql(
        release="gaiadr3",
        include_allwise=True,
        include_2mass=True,
        min_parallax_mas=5.0,
        max_parallax_mas=10.0,
        limit=100,
    )
    assert "SELECT TOP 100" in blue_sql
    assert "INNER JOIN gaiadr3.allwise_best_neighbour" in blue_sql
    assert "LEFT OUTER JOIN gaiadr3.tmass_psc_xsc_best_neighbour" in blue_sql
    assert "g.parallax < 10.0" in blue_sql
    assert "LOG10(g.parallax)" in blue_sql

    black_sql = build_gaia_black_dwarf_adql(release="gaiadr4", include_allwise=False, limit=50)
    assert "FROM gaiadr4.gaia_source AS g" in black_sql

    black_ir_sql = build_gaia_black_dwarf_adql(
        release="gaiadr3", include_allwise=True, include_2mass=True, left_join_ir=True
    )
    assert "LEFT OUTER JOIN gaiadr3.allwise_best_neighbour" in black_ir_sql
    assert "LEFT OUTER JOIN gaiadr3.tmass_psc_xsc_best_neighbour" in black_ir_sql

    with pytest.raises(ValueError, match="Unsupported release"):
        build_gaia_blue_dwarf_adql(release="gaiadr4", include_allwise=True)


def test_bp_rp_excess_and_ipd_multi_peak_flags() -> None:
    bd_noisy = _make_star_row(source_id=501, teff_k=5600.0, radius_rsun=0.14, distance_pc=25.0)
    bd_noisy["phot_bp_rp_excess_factor"] = 2.4
    bd_noisy["ipd_frac_multi_peak"] = 12
    res = select_blue_dwarf_candidates(pl.DataFrame([bd_noisy]), fit_sed=True)
    assert "bp_rp_excess_blend_or_noise" in res["contaminant_flags"][0]
    assert "ipd_multi_peak_blend" in res["contaminant_flags"][0]


def test_empty_inputs_across_dwarf_pipelines() -> None:
    sample = pl.DataFrame(
        [_make_star_row(source_id=1, teff_k=5772.0, radius_rsun=1.0, distance_pc=10.0)]
    ).clear()
    assert compute_hr_features(sample).is_empty()
    assert select_blue_dwarf_candidates(sample, fit_sed=True).is_empty()
    assert select_black_dwarf_candidates(sample, fit_sed=True).is_empty()

    cw_empty = pl.DataFrame(
        schema={
            "source_name": pl.Utf8,
            "ra": pl.Float64,
            "dec": pl.Float64,
            "w2mpro": pl.Float64,
            "w2snr": pl.Float64,
            "pmra": pl.Float64,
            "pmdec": pl.Float64,
        }
    )
    res_cw = select_catwise_black_dwarf_candidates(cw_empty)
    assert res_cw.is_empty()
    assert "black_dwarf_ir_score" in res_cw.columns


def test_run_blue_and_black_dwarf_census_end_to_end_mocked(tmp_path: Path) -> None:
    from astropy.table import Table

    from bluedwarf.catalogs import GaiaCatalog, TapClient
    from bluedwarf.pipelines import run_black_dwarf_census, run_blue_dwarf_census

    bd_row = _make_star_row(source_id=701, teff_k=5600.0, radius_rsun=0.14, distance_pc=25.0)
    bk_row = _make_star_row(
        source_id=702, teff_k=2100.0, radius_rsun=0.011, distance_pc=5.0, pmra=1000.0, pmdec=-800.0
    )

    class _MockSvc:
        def __init__(self, tables: list[Table]) -> None:
            self._tables = list(tables)

        def _pop(self) -> object:
            tbl = self._tables.pop(0)

            class _R:
                def to_table(self) -> Table:
                    return tbl

            return _R()

        def run_sync(self, *_a: object, **_kw: object) -> object:
            return self._pop()

        def run_async(self, *_a: object, **_kw: object) -> object:
            return self._pop()

    gaia_cols = [
        "source_id",
        "ra",
        "dec",
        "parallax",
        "parallax_error",
        "parallax_over_error",
        "pmra",
        "pmdec",
        "ruwe",
        "phot_g_mean_mag",
        "phot_bp_mean_mag",
        "phot_rp_mean_mag",
        "bp_rp",
    ]
    bd_gaia_tbl = Table({k: [bd_row[k]] for k in gaia_cols})
    bd_aw_tbl = Table(
        {
            "source_id": [701],
            "w1mpro": [bd_row["w1mpro"]],
            "w1mpro_error": [0.02],
            "w2mpro": [bd_row["w2mpro"]],
            "w2mpro_error": [0.02],
            "w3mpro": [bd_row["w3mpro"]],
            "w3mpro_error": [0.04],
        }
    )
    bd_tm_tbl = Table({"source_id": [701], "j_m": [bd_row["phot_rp_mean_mag"] - 0.5]})
    bd_ap_tbl = Table({"source_id": [701], "classprob_dsc_combmod_whitedwarf": [0.01]})

    gaia_bd = GaiaCatalog(
        client=TapClient(
            "gaia",
            cache_dir=tmp_path / "bd",
            service=_MockSvc([bd_gaia_tbl, bd_aw_tbl, bd_tm_tbl, bd_ap_tbl]),
        )
    )
    bd_res = run_blue_dwarf_census(
        gaia_bd, parallax_shells_mas=((10.0, None),), include_2mass=True, fetch_gaia_ap=True
    )
    assert bd_res.raw_count == 1
    assert bd_res.clean_count == 1
    assert bd_res.candidates["source_id"][0] == 701

    bk_gaia_tbl = Table({k: [bk_row[k]] for k in gaia_cols})
    bk_aw_tbl = Table(
        {
            "source_id": [702],
            "w1mpro": [bk_row["w1mpro"]],
            "w1mpro_error": [0.02],
            "w2mpro": [bk_row["w2mpro"]],
            "w2mpro_error": [0.02],
        }
    )
    bk_tm_tbl = Table({"source_id": [702], "j_m": [bk_row["phot_rp_mean_mag"] - 1.0]})
    gaia_bk = GaiaCatalog(
        client=TapClient(
            "gaia",
            cache_dir=tmp_path / "bk",
            service=_MockSvc([bk_gaia_tbl, bk_aw_tbl, bk_tm_tbl]),
        )
    )
    bk_res = run_black_dwarf_census(
        gaia_bk, parallax_shells_mas=((20.0, None),), include_ir=True
    )
    assert bk_res.raw_count == 1
    assert bk_res.clean_count == 1
    assert bk_res.candidates["source_id"][0] == 702


