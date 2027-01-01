"""Unit tests for TAP client, Gaia/WISE query builders, adapters, and cross-matching."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from astropy.table import MaskedColumn, Table
from pyvo.dal.exceptions import DALServiceError

from bluedwarf.catalogs import (
    TAP_ENDPOINTS,
    GaiaCatalog,
    SimbadCatalog,
    TapClient,
    TmassCatalog,
    WiseCatalog,
    annotate_with_simbad,
    astropy_table_to_polars,
    build_allwise_cone_adql,
    build_catwise_cone_adql,
    build_gaia_allwise_adql,
    build_gaia_astrophysical_params_adql,
    build_gaia_cone_adql,
    build_gaia_tmass_allwise_adql,
    build_simbad_cone_adql,
    build_simbad_gaia_ids_adql,
    build_tmass_psc_cone_adql,
    build_tmass_xsc_cone_adql,
    cache_path_for_query,
    classify_simbad_otype,
    crossmatch_sky,
    resolve_endpoint,
)


class _FakeTapResult:
    def __init__(self, table: Table) -> None:
        self._table = table

    def to_table(self) -> Table:
        return self._table


class _FakeTapService:
    def __init__(self, responses: list[Table | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def _next(self, mode: str, query: str, kwargs: dict[str, Any]) -> _FakeTapResult:
        self.calls.append((mode, query, kwargs))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeTapResult(item)

    def run_sync(self, query: str, **kwargs: Any) -> _FakeTapResult:
        return self._next("sync", query, kwargs)

    def run_async(self, query: str, **kwargs: Any) -> _FakeTapResult:
        return self._next("async", query, kwargs)


def test_resolve_endpoint_known_and_custom() -> None:
    assert resolve_endpoint("gaia") == TAP_ENDPOINTS["gaia"]
    assert resolve_endpoint("irsa") == TAP_ENDPOINTS["irsa"]

    custom = resolve_endpoint("https://example.org/tap")
    assert custom.url == "https://example.org/tap"

    with pytest.raises(ValueError, match="Unknown TAP endpoint"):
        resolve_endpoint("not-a-tap")


def test_astropy_table_to_polars_handles_masks_bytes_and_endianness() -> None:
    table = Table(
        {
            "source_id": np.array([101, 202], dtype=">i8"),
            "designation": MaskedColumn([b"J0100+0200 ", b"J0200-0300"], mask=[False, True]),
            "w3mpro": MaskedColumn([8.5, 99.9], mask=[False, True], dtype=np.float64),
        }
    )

    df = astropy_table_to_polars(table)
    assert df.shape == (2, 3)
    assert df["source_id"].to_list() == [101, 202]
    assert df["designation"].to_list() == ["J0100+0200", None]
    assert df["w3mpro"].to_list() == [8.5, None]


def test_astropy_table_to_polars_empty() -> None:
    empty = Table({"ra": np.array([], dtype=np.float64), "dec": np.array([], dtype=np.float64)})
    df = astropy_table_to_polars(empty)
    assert df.is_empty()
    assert df.columns == ["ra", "dec"]


def test_tap_client_caches_parquet_and_supports_force_refresh(tmp_path: Path) -> None:
    t1 = Table({"source_id": [1, 2], "ra": [10.0, 20.0]})
    t2 = Table({"source_id": [3], "ra": [30.0]})
    fake = _FakeTapService([t1, t2])
    client = TapClient("gaia", cache_dir=tmp_path, service=fake)

    adql = "SELECT TOP 2 source_id, ra FROM gaiadr3.gaia_source"
    df1 = client.query(adql)
    df2 = client.query("  SELECT   TOP 2 source_id, ra\nFROM gaiadr3.gaia_source ")

    assert len(fake.calls) == 1
    assert df1.equals(df2)
    assert cache_path_for_query(tmp_path, TAP_ENDPOINTS["gaia"].url, adql).exists()

    df3 = client.query(adql, force_refresh=True)
    assert len(fake.calls) == 2
    assert df3["source_id"].to_list() == [3]


def test_tap_client_retries_transient_503_and_stops_on_400(tmp_path: Path) -> None:
    sleep_delays: list[float] = []
    t_ok = Table({"source_id": [42]})
    fake = _FakeTapService(
        [
            DALServiceError("503 Server Error: Service Unavailable"),
            DALServiceError("503 Server Error: Service Unavailable"),
            t_ok,
        ]
    )
    client = TapClient(
        "gaia",
        cache_dir=tmp_path,
        max_retries=4,
        backoff_seconds=0.5,
        service=fake,
        sleep_fn=sleep_delays.append,
    )

    df = client.query("SELECT TOP 1 source_id FROM gaiadr3.gaia_source", mode="async")
    assert df["source_id"].to_list() == [42]
    assert len(fake.calls) == 3
    assert fake.calls[0][0] == "async"
    assert sleep_delays == [0.5, 1.0]

    # Non-transient 400 error must not be retried
    bad_fake = _FakeTapService([DALServiceError("400 Bad Request: syntax error")])
    bad_client = TapClient(
        "gaia",
        cache_dir=tmp_path,
        max_retries=4,
        service=bad_fake,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(DALServiceError, match="400 Bad Request"):
        bad_client.query("SELECT BAD SYNTAX", cache=False)
    assert len(bad_fake.calls) == 1


def test_build_gaia_cone_adql_dr3_and_dr4() -> None:
    adql = build_gaia_cone_adql(
        266.4168,
        -29.0078,
        0.5,
        release="gaiadr4",
        limit=100,
        min_parallax_mas=10.0,
        min_parallax_over_error=5.0,
        max_ruwe=1.4,
        max_g_mag=18.0,
    )
    assert "SELECT TOP 100" in adql
    assert "FROM gaiadr4.gaia_source AS g" in adql
    assert "CIRCLE('ICRS', 266.41680000, -29.00780000, 0.50000000)" in adql
    assert "g.parallax >= 10.0" in adql
    assert "g.parallax_over_error >= 5.0" in adql
    assert "g.ruwe <= 1.4" in adql
    assert "g.phot_g_mean_mag <= 18.0" in adql

    with pytest.raises(ValueError, match="ra_deg"):
        build_gaia_cone_adql(400.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="Unsupported Gaia release"):
        build_gaia_cone_adql(10.0, 10.0, 1.0, release="gaiadr99")


def test_build_gaia_allwise_adql_filters_and_validation() -> None:
    adql = build_gaia_allwise_adql(
        ra_deg=56.75,
        dec_deg=24.1167,
        radius_deg=1.0,
        limit=250,
        min_parallax_mas=5.0,
        require_w3=True,
        require_w4=True,
        clean_cc_flags=True,
        max_ext_flag=0,
        ph_qual_like="AAA%",
    )
    assert "INNER JOIN gaiadr3.allwise_best_neighbour AS xm" in adql
    assert "INNER JOIN gaiadr1.allwise_original_valid AS w" in adql
    assert "w.w3mpro IS NOT NULL" in adql
    assert "w.w4mpro IS NOT NULL" in adql
    assert "w.cc_flags = '0000'" in adql
    assert "w.ext_flag <= 0" in adql
    assert "w.ph_qual LIKE 'AAA%'" in adql

    # gaiadr4 does not have a server-side allwise_best_neighbour table
    with pytest.raises(ValueError, match="Unsupported Gaia release"):
        build_gaia_allwise_adql(release="gaiadr4")

    # Partial cone coordinates rejected
    with pytest.raises(ValueError, match="all be set or all be None"):
        build_gaia_allwise_adql(ra_deg=10.0)


def test_build_wise_cone_adql_allwise_and_catwise() -> None:
    allwise = build_allwise_cone_adql(
        56.75,
        24.1167,
        0.25,
        limit=200,
        min_w3_snr=5.0,
        min_w4_snr=3.0,
        clean_cc_flags=True,
        max_ext_flg=0,
        ph_qual_like="AA%",
    )
    assert "FROM allwise_p3as_psd" in allwise
    assert "w3snr >= 5.0" in allwise
    assert "w4snr >= 3.0" in allwise
    assert "cc_flags = '0000'" in allwise
    assert "ext_flg <= 0" in allwise
    assert "ph_qual LIKE 'AA%'" in allwise

    catwise = build_catwise_cone_adql(
        56.75,
        24.1167,
        0.5,
        limit=300,
        min_w1_snr=5.0,
        min_w2_snr=5.0,
        min_w1_minus_w2=0.8,
        min_total_pm_arcsec_yr=0.2,
        clean_cc_flags=True,
    )
    assert "FROM catwise_2020" in catwise
    assert "(w1mpro - w2mpro) >= 0.8" in catwise
    assert "SQRT(POWER(pmra, 2) + POWER(pmdec, 2)) >= 0.2" in catwise


def test_gaia_and_wise_catalog_wrappers(tmp_path: Path) -> None:
    gaia_tbl = Table({"source_id": [1], "ra": [56.75], "dec": [24.1167]})
    gaia_fake = _FakeTapService([gaia_tbl])
    gaia = GaiaCatalog(client=TapClient("gaia", cache_dir=tmp_path, service=gaia_fake))
    res_g = gaia.cone_search(56.75, 24.1167, 0.1, limit=5)
    assert res_g["source_id"].to_list() == [1]

    wise_tbl = Table({"designation": ["J034700.00+240700.0"], "ra": [56.75], "dec": [24.1167]})
    wise_fake = _FakeTapService([wise_tbl])
    wise = WiseCatalog(client=TapClient("irsa", cache_dir=tmp_path, service=wise_fake))
    res_w = wise.allwise_cone_search(56.75, 24.1167, 0.1, limit=5)
    assert res_w["designation"].to_list() == ["J034700.00+240700.0"]


def test_crossmatch_sky_matches_within_radius_and_prefixes_collisions() -> None:
    gaia_df = pl.DataFrame(
        {
            "source_id": [1, 2, 3],
            "ra": [10.0000, 20.0000, None],
            "dec": [5.0000, -5.0000, 0.0],
        }
    )
    # W_CLOSE is ~0.72 arcsec from source_id=1; W_FAR is ~36 arcsec from source_id=2
    wise_df = pl.DataFrame(
        {
            "designation": ["W_CLOSE", "W_FAR"],
            "ra": [10.0002, 20.0100],
            "dec": [5.0000, -5.0000],
            "w1mpro": [11.2, 12.5],
        }
    )

    matched = crossmatch_sky(gaia_df, wise_df, max_sep_arcsec=2.0)
    assert matched.height == 1
    assert matched["source_id"].to_list() == [1]
    assert matched["designation"].to_list() == ["W_CLOSE"]
    assert "wise_ra" in matched.columns
    assert "wise_dec" in matched.columns
    assert matched["match_sep_arcsec"][0] < 1.0

    # Empty input returns empty DataFrame with expected columns
    empty_matched = crossmatch_sky(gaia_df.clear(), wise_df, max_sep_arcsec=2.0)
    assert empty_matched.is_empty()
    assert "match_sep_arcsec" in empty_matched.columns
    assert "wise_ra" in empty_matched.columns


def test_gaia_10band_tmass_allwise_and_astrophysical_params_builders() -> None:
    sql_left = build_gaia_tmass_allwise_adql(
        min_parallax_mas=5.0,
        max_parallax_mas=10.0,
        require_2mass=False,
        clean_cc_flags=True,
        limit=100,
    )
    assert "LEFT OUTER JOIN gaiadr3.tmass_psc_xsc_best_neighbour" in sql_left
    assert "g.phot_bp_rp_excess_factor" in sql_left
    assert "g.parallax >= 5.0" in sql_left
    assert "g.parallax < 10.0" in sql_left

    sql_inner = build_gaia_tmass_allwise_adql(require_2mass=True)
    assert "INNER JOIN gaiadr3.tmass_psc_xsc_best_neighbour" in sql_inner

    ap_sql = build_gaia_astrophysical_params_adql([111, 222])
    assert "gaiadr3.astrophysical_parameters AS ap" in ap_sql
    assert "g.source_id IN (111, 222)" in ap_sql

    with pytest.raises(ValueError, match="numeric Gaia source_id"):
        build_gaia_astrophysical_params_adql(["not-an-id"])


def test_tmass_psc_and_xsc_builders_and_wrapper(tmp_path: Path) -> None:
    psc_sql = build_tmass_psc_cone_adql(
        180.0, 10.0, 0.5, limit=50, max_k_mag=14.0, ph_qual_like="AAA", clean_cc_flg=True
    )
    assert "FROM fp_psc" in psc_sql
    assert "k_m <= 14.0" in psc_sql
    assert "ph_qual LIKE 'AAA'" in psc_sql
    assert "cc_flg = '000'" in psc_sql

    xsc_sql = build_tmass_xsc_cone_adql(
        187.7, 12.39, 2.0, limit=100, max_k_ext_mag=13.5, min_r_k20fe_arcsec=10.0
    )
    assert "FROM fp_xsc" in xsc_sql
    assert "k_m_ext <= 13.5" in xsc_sql
    assert "r_k20fe >= 10.0" in xsc_sql

    fake = _FakeTapService([Table({"designation": ["2MASX_J1230"], "ra": [187.7], "dec": [12.39]})])
    tmass = TmassCatalog(client=TapClient("irsa", cache_dir=tmp_path, service=fake))
    df = tmass.xsc_cone_search(187.7, 12.39, 1.0, limit=5)
    assert df["designation"].to_list() == ["2MASX_J1230"]


def test_simbad_classification_mirror_fallback_and_offline_vetting(tmp_path: Path) -> None:
    assert classify_simbad_otype("WD*") == "white_dwarf"
    assert classify_simbad_otype("CV*") == "binary_or_cv"
    assert classify_simbad_otype("Y*O") == "yso_or_pms"
    assert classify_simbad_otype("BD*") == "brown_dwarf"
    assert classify_simbad_otype("Sy1") == "galaxy_or_agn"
    assert classify_simbad_otype(None) == "unmatched"

    id_sql = build_simbad_gaia_ids_adql([101, 202])
    assert "'Gaia DR3 101', 'Gaia DR3 202'" in id_sql
    cone_sql = build_simbad_cone_adql(10.0, 20.0, 0.1, limit=25)
    assert "SELECT TOP 25" in cone_sql

    # Primary mirror fails with 404, secondary mirror succeeds
    failing_client = TapClient(
        "simbad",
        cache_dir=tmp_path,
        max_retries=1,
        service=_FakeTapService([DALServiceError("404 Not Found")]),
    )
    ok_table = Table(
        {
            "oid": [1],
            "main_id": ["WD 1234+567"],
            "ra": [10.0],
            "dec": [20.0],
            "otype": ["WD*"],
            "sp_type": ["DA"],
            "rvz_redshift": [0.0],
            "matched_id": ["Gaia DR3 101"],
        }
    )
    ok_client = TapClient(
        "simbad-cfa",
        cache_dir=tmp_path,
        max_retries=1,
        service=_FakeTapService([ok_table]),
    )
    simbad = SimbadCatalog(clients=[failing_client, ok_client])

    cand_df = pl.DataFrame({"source_id": [101, 202], "ra": [10.0, 11.0], "dec": [20.0, 21.0]})
    annotated = annotate_with_simbad(cand_df, simbad=simbad)
    by_id = {r["source_id"]: r for r in annotated.iter_rows(named=True)}
    assert by_id[101]["simbad_category"] == "white_dwarf"
    assert by_id[101]["simbad_main_id"] == "WD 1234+567"
    assert by_id[202]["simbad_category"] == "unmatched"

    # Graceful offline fallback if all SIMBAD mirrors fail
    dead = SimbadCatalog(
        clients=[
            TapClient(
                "simbad",
                cache_dir=tmp_path,
                max_retries=1,
                service=_FakeTapService([DALServiceError("503 Service Unavailable")]),
            )
        ]
    )
    offline_df = annotate_with_simbad(cand_df, simbad=dead, allow_offline_fallback=True)
    assert offline_df["simbad_category"].to_list() == ["simbad_unavailable", "simbad_unavailable"]


def test_tap_client_retries_remote_disconnected_errors(tmp_path: Path) -> None:
    from pyvo.dal.exceptions import DALFormatError

    delays: list[float] = []
    fake = _FakeTapService(
        [
            DALFormatError("ConnectionError: RemoteDisconnected"),
            DALServiceError("Connection aborted: RemoteDisconnected"),
            Table({"source_id": [777]}),
        ]
    )
    client = TapClient(
        "gaia",
        cache_dir=tmp_path,
        max_retries=4,
        backoff_seconds=0.25,
        service=fake,
        sleep_fn=delays.append,
    )
    df = client.query("SELECT TOP 1 source_id FROM gaiadr3.gaia_source", cache=False)
    assert df["source_id"].to_list() == [777]
    assert delays == [0.25, 0.5]


def test_gaia_indexed_id_enrichment_helpers(tmp_path: Path) -> None:
    from bluedwarf.catalogs import build_gaia_allwise_by_ids_adql, build_gaia_tmass_by_ids_adql

    aw_sql = build_gaia_allwise_by_ids_adql([11, 22])
    assert "WHERE xm.source_id IN (11, 22)" in aw_sql
    tm_sql = build_gaia_tmass_by_ids_adql([11, 22])
    assert "WHERE txm.source_id IN (11, 22)" in tm_sql

    fake = _FakeTapService(
        [
            Table({"source_id": [11], "w1mpro": [10.5]}),
            Table({"source_id": [11], "j_m": [11.2]}),
            Table({"source_id": [11], "teff_gspphot": [5600.0]}),
        ]
    )
    gaia = GaiaCatalog(client=TapClient("gaia", cache_dir=tmp_path, service=fake))
    aw = gaia.fetch_allwise_for_sources([11, 11])
    tm = gaia.fetch_tmass_for_sources([11])
    ap = gaia.fetch_astrophysical_parameters([11])
    assert aw["w1mpro"].to_list() == [10.5]
    assert tm["j_m"].to_list() == [11.2]
    assert ap["teff_gspphot"].to_list() == [5600.0]
    assert gaia.fetch_allwise_for_sources([]).is_empty()
    assert gaia.fetch_tmass_for_sources([]).is_empty()
    assert gaia.fetch_astrophysical_parameters([]).is_empty()

