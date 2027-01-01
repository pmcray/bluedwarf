"""Gaia Archive TAP query builders and adapter (Gaia DR3/DR4 and Gaia x AllWISE)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import polars as pl

from bluedwarf.catalogs.tap import DEFAULT_CACHE_DIR, TapClient, TapEndpoint

SUPPORTED_GAIA_RELEASES = ("gaiadr2", "gaiaedr3", "gaiadr3", "gaiadr4")
ALLWISE_XMATCH_RELEASES = ("gaiadr2", "gaiaedr3", "gaiadr3")

# Core columns present across both gaiadr3.gaia_source and gaiadr4.gaia_source
CORE_GAIA_COLUMNS: tuple[str, ...] = (
    "source_id",
    "ra",
    "dec",
    "parallax",
    "parallax_error",
    "parallax_over_error",
    "pmra",
    "pmdec",
    "ruwe",
    "astrometric_gof_al",
    "ipd_frac_multi_peak",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "bp_rp",
    "phot_bp_rp_excess_factor",
    "radial_velocity",
    "distance_gspphot",
)

GAIA_ALLWISE_SELECT_EXPRESSIONS: tuple[str, ...] = (
    "g.source_id",
    "g.ra",
    "g.dec",
    "g.parallax",
    "g.parallax_error",
    "g.parallax_over_error",
    "g.pmra",
    "g.pmdec",
    "g.ruwe",
    "g.astrometric_gof_al",
    "g.ipd_frac_multi_peak",
    "g.phot_g_mean_mag",
    "g.phot_bp_mean_mag",
    "g.phot_rp_mean_mag",
    "g.bp_rp",
    "g.phot_bp_rp_excess_factor",
    "g.radial_velocity",
    "g.distance_gspphot",
    "xm.angular_distance AS allwise_ang_dist_arcsec",
    "xm.number_of_neighbours AS allwise_n_neighbours",
    "xm.number_of_mates AS allwise_n_mates",
    "w.designation AS wise_designation",
    "w.ra AS wise_ra",
    "w.dec AS wise_dec",
    "w.w1mpro",
    "w.w1mpro_error",
    "w.w2mpro",
    "w.w2mpro_error",
    "w.w3mpro",
    "w.w3mpro_error",
    "w.w4mpro",
    "w.w4mpro_error",
    "w.ph_qual",
    "w.cc_flags",
    "w.ext_flag",
    "w.var_flag",
)

GAIA_TMASS_ALLWISE_SELECT_EXPRESSIONS: tuple[str, ...] = (
    *GAIA_ALLWISE_SELECT_EXPRESSIONS,
    "txm.angular_distance AS tmass_ang_dist_arcsec",
    "t.designation AS tmass_designation",
    "t.j_m",
    "t.j_msigcom",
    "t.h_m",
    "t.h_msigcom",
    "t.ks_m",
    "t.ks_msigcom",
    "t.ph_qual AS tmass_ph_qual",
)


def validate_cone(ra_deg: float, dec_deg: float, radius_deg: float) -> None:
    """Validate ICRS cone-search parameters in degrees."""
    if not math.isfinite(ra_deg) or not (0.0 <= ra_deg <= 360.0):
        raise ValueError(f"ra_deg must be in [0, 360], got {ra_deg!r}")
    if not math.isfinite(dec_deg) or not (-90.0 <= dec_deg <= 90.0):
        raise ValueError(f"dec_deg must be in [-90, 90], got {dec_deg!r}")
    if not math.isfinite(radius_deg) or not (0.0 < radius_deg <= 180.0):
        raise ValueError(f"radius_deg must be in (0, 180], got {radius_deg!r}")


def validate_limit(limit: int | None) -> None:
    """Validate optional ADQL TOP row limit."""
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError(f"limit must be a positive integer or None, got {limit!r}")


def _validate_release(release: str, *, allowed: tuple[str, ...]) -> str:
    if release not in allowed:
        choices = ", ".join(allowed)
        raise ValueError(f"Unsupported Gaia release {release!r}. Expected one of: {choices}")
    return release


def _validate_like_pattern(pattern: str) -> str:
    if "'" in pattern or ";" in pattern:
        raise ValueError(f"Invalid SQL LIKE pattern: {pattern!r}")
    return pattern


def build_gaia_cone_adql(
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    *,
    release: str = "gaiadr3",
    limit: int | None = 5000,
    columns: Sequence[str] = CORE_GAIA_COLUMNS,
    min_parallax_mas: float | None = None,
    min_parallax_over_error: float | None = None,
    max_ruwe: float | None = None,
    max_g_mag: float | None = None,
    extra_where: Sequence[str] = (),
) -> str:
    """Build an ADQL cone-search query against `{release}.gaia_source`."""
    validate_cone(ra_deg, dec_deg, radius_deg)
    validate_limit(limit)
    _validate_release(release, allowed=SUPPORTED_GAIA_RELEASES)
    if not columns:
        raise ValueError("columns must not be empty")

    top_clause = f"TOP {limit} " if limit is not None else ""
    select_cols = ",\n    ".join(f"g.{col}" if "." not in col else col for col in columns)

    where_clauses = [
        "1 = CONTAINS(POINT('ICRS', g.ra, g.dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.8f}))"
    ]
    if min_parallax_mas is not None:
        where_clauses.append(f"g.parallax >= {float(min_parallax_mas)}")
    if min_parallax_over_error is not None:
        where_clauses.append(f"g.parallax_over_error >= {float(min_parallax_over_error)}")
    if max_ruwe is not None:
        where_clauses.append(f"g.ruwe <= {float(max_ruwe)}")
    if max_g_mag is not None:
        where_clauses.append(f"g.phot_g_mean_mag <= {float(max_g_mag)}")
    where_clauses.extend(extra_where)

    where_sql = "\n    AND ".join(where_clauses)
    return (
        f"SELECT {top_clause}\n"
        f"    {select_cols}\n"
        f"FROM {release}.gaia_source AS g\n"
        f"WHERE\n"
        f"    {where_sql}"
    )


def build_gaia_allwise_adql(
    *,
    release: str = "gaiadr3",
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    radius_deg: float | None = None,
    limit: int | None = 5000,
    min_parallax_mas: float | None = None,
    min_parallax_over_error: float | None = 5.0,
    max_ruwe: float | None = 1.4,
    max_angular_distance_arcsec: float | None = 2.0,
    require_w3: bool = False,
    require_w4: bool = False,
    clean_cc_flags: bool = False,
    max_ext_flag: int | None = None,
    ph_qual_like: str | None = None,
    extra_where: Sequence[str] = (),
) -> str:
    """Build an ADQL query joining Gaia with the pre-computed AllWISE best-neighbour table."""
    validate_limit(limit)
    _validate_release(release, allowed=ALLWISE_XMATCH_RELEASES)

    cone_args = (ra_deg, dec_deg, radius_deg)
    if any(v is not None for v in cone_args):
        if not all(v is not None for v in cone_args):
            raise ValueError(
                "ra_deg, dec_deg, and radius_deg must either all be set or all be None"
            )
        assert ra_deg is not None and dec_deg is not None and radius_deg is not None
        validate_cone(ra_deg, dec_deg, radius_deg)

    top_clause = f"TOP {limit} " if limit is not None else ""
    select_cols = ",\n    ".join(GAIA_ALLWISE_SELECT_EXPRESSIONS)

    where_clauses: list[str] = []
    if ra_deg is not None and dec_deg is not None and radius_deg is not None:
        where_clauses.append(
            "1 = CONTAINS(POINT('ICRS', g.ra, g.dec), "
            f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.8f}))"
        )
    if min_parallax_mas is not None:
        where_clauses.append(f"g.parallax >= {float(min_parallax_mas)}")
    if min_parallax_over_error is not None:
        where_clauses.append(f"g.parallax_over_error >= {float(min_parallax_over_error)}")
    if max_ruwe is not None:
        where_clauses.append(f"g.ruwe <= {float(max_ruwe)}")
    if max_angular_distance_arcsec is not None:
        where_clauses.append(f"xm.angular_distance <= {float(max_angular_distance_arcsec)}")
    if require_w3:
        where_clauses.append("w.w3mpro IS NOT NULL")
    if require_w4:
        where_clauses.append("w.w4mpro IS NOT NULL")
    if clean_cc_flags:
        where_clauses.append("w.cc_flags = '0000'")
    if max_ext_flag is not None:
        where_clauses.append(f"w.ext_flag <= {int(max_ext_flag)}")
    if ph_qual_like is not None:
        pattern = _validate_like_pattern(ph_qual_like)
        where_clauses.append(f"w.ph_qual LIKE '{pattern}'")
    where_clauses.extend(extra_where)

    where_block = f"\nWHERE\n    {'\n    AND '.join(where_clauses)}" if where_clauses else ""
    return (
        f"SELECT {top_clause}\n"
        f"    {select_cols}\n"
        f"FROM {release}.gaia_source AS g\n"
        f"INNER JOIN {release}.allwise_best_neighbour AS xm\n"
        f"    ON g.source_id = xm.source_id\n"
        f"INNER JOIN gaiadr1.allwise_original_valid AS w\n"
        f"    ON xm.allwise_oid = w.allwise_oid"
        f"{where_block}"
    )


def build_gaia_tmass_allwise_adql(
    *,
    release: str = "gaiadr3",
    ra_deg: float | None = None,
    dec_deg: float | None = None,
    radius_deg: float | None = None,
    limit: int | None = 5000,
    min_parallax_mas: float | None = None,
    max_parallax_mas: float | None = None,
    min_parallax_over_error: float | None = 10.0,
    max_ruwe: float | None = 1.4,
    max_angular_distance_arcsec: float | None = 2.0,
    require_2mass: bool = False,
    clean_cc_flags: bool = False,
    max_ext_flag: int | None = None,
    ph_qual_like: str | None = None,
    extra_where: Sequence[str] = (),
) -> str:
    """Build a 10-band ADQL query joining Gaia DR3 with AllWISE and (LEFT/INNER) 2MASS."""
    validate_limit(limit)
    _validate_release(release, allowed=("gaiadr3",))

    cone_args = (ra_deg, dec_deg, radius_deg)
    if any(v is not None for v in cone_args):
        if not all(v is not None for v in cone_args):
            raise ValueError(
                "ra_deg, dec_deg, and radius_deg must either all be set or all be None"
            )
        assert ra_deg is not None and dec_deg is not None and radius_deg is not None
        validate_cone(ra_deg, dec_deg, radius_deg)

    top_clause = f"TOP {limit} " if limit is not None else ""
    select_cols = ",\n    ".join(GAIA_TMASS_ALLWISE_SELECT_EXPRESSIONS)
    tmass_join = "INNER JOIN" if require_2mass else "LEFT OUTER JOIN"

    where_clauses: list[str] = []
    if ra_deg is not None and dec_deg is not None and radius_deg is not None:
        where_clauses.append(
            "1 = CONTAINS(POINT('ICRS', g.ra, g.dec), "
            f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.8f}))"
        )
    if min_parallax_mas is not None:
        where_clauses.append(f"g.parallax >= {float(min_parallax_mas)}")
    if max_parallax_mas is not None:
        where_clauses.append(f"g.parallax < {float(max_parallax_mas)}")
    if min_parallax_over_error is not None:
        where_clauses.append(f"g.parallax_over_error >= {float(min_parallax_over_error)}")
    if max_ruwe is not None:
        where_clauses.append(f"g.ruwe <= {float(max_ruwe)}")
    if max_angular_distance_arcsec is not None:
        where_clauses.append(f"xm.angular_distance <= {float(max_angular_distance_arcsec)}")
    if clean_cc_flags:
        where_clauses.append("w.cc_flags = '0000'")
    if max_ext_flag is not None:
        where_clauses.append(f"w.ext_flag <= {int(max_ext_flag)}")
    if ph_qual_like is not None:
        pattern = _validate_like_pattern(ph_qual_like)
        where_clauses.append(f"w.ph_qual LIKE '{pattern}'")
    where_clauses.extend(extra_where)

    where_block = f"\nWHERE\n    {'\n    AND '.join(where_clauses)}" if where_clauses else ""
    return (
        f"SELECT {top_clause}\n"
        f"    {select_cols}\n"
        f"FROM {release}.gaia_source AS g\n"
        f"INNER JOIN {release}.allwise_best_neighbour AS xm\n"
        f"    ON g.source_id = xm.source_id\n"
        f"INNER JOIN gaiadr1.allwise_original_valid AS w\n"
        f"    ON xm.allwise_oid = w.allwise_oid\n"
        f"{tmass_join} {release}.tmass_psc_xsc_best_neighbour AS txm\n"
        f"    ON g.source_id = txm.source_id\n"
        f"{tmass_join} gaiadr1.tmass_original_valid AS t\n"
        f"    ON txm.original_ext_source_id = t.designation"
        f"{where_block}"
    )


def build_gaia_astrophysical_params_adql(
    source_ids: Sequence[int | str],
    *,
    release: str = "gaiadr3",
) -> str:
    """Build an ADQL query fetching Gaia DSC probabilities and GSP-Phot parameters."""
    _validate_release(release, allowed=("gaiadr3",))
    cleaned: list[str] = []
    for sid in source_ids:
        s = str(sid).strip()
        if not s.isdigit():
            raise ValueError(f"Expected numeric Gaia source_id, got {sid!r}")
        cleaned.append(s)
    if not cleaned:
        raise ValueError("source_ids must not be empty")

    in_list = ", ".join(cleaned)
    return (
        "SELECT\n"
        "    g.source_id,\n"
        "    g.classprob_dsc_combmod_star,\n"
        "    g.classprob_dsc_combmod_galaxy,\n"
        "    g.classprob_dsc_combmod_quasar,\n"
        "    ap.classprob_dsc_combmod_whitedwarf,\n"
        "    ap.classprob_dsc_combmod_binarystar,\n"
        "    ap.teff_gspphot,\n"
        "    ap.logg_gspphot,\n"
        "    ap.mh_gspphot,\n"
        "    ap.radius_gspphot,\n"
        "    ap.ag_gspphot,\n"
        "    ap.ebpminrp_gspphot\n"
        f"FROM {release}.gaia_source AS g\n"
        f"LEFT OUTER JOIN {release}.astrophysical_parameters AS ap\n"
        "    ON g.source_id = ap.source_id\n"
        f"WHERE g.source_id IN ({in_list})"
    )


def _format_source_id_list(source_ids: Sequence[int | str]) -> str:
    cleaned: list[str] = []
    for sid in source_ids:
        s = str(sid).strip()
        if not s.isdigit():
            raise ValueError(f"Expected numeric Gaia source_id, got {sid!r}")
        cleaned.append(s)
    if not cleaned:
        raise ValueError("source_ids must not be empty")
    return ", ".join(cleaned)


def build_gaia_allwise_by_ids_adql(
    source_ids: Sequence[int | str],
    *,
    release: str = "gaiadr3",
) -> str:
    """Build a primary-key indexed AllWISE lookup ADQL query for known Gaia source_ids."""
    _validate_release(release, allowed=ALLWISE_XMATCH_RELEASES)
    in_list = _format_source_id_list(source_ids)
    return (
        "SELECT\n"
        "    xm.source_id,\n"
        "    xm.angular_distance AS allwise_ang_dist_arcsec,\n"
        "    xm.number_of_neighbours AS allwise_n_neighbours,\n"
        "    xm.number_of_mates AS allwise_n_mates,\n"
        "    w.designation AS wise_designation,\n"
        "    w.ra AS wise_ra,\n"
        "    w.dec AS wise_dec,\n"
        "    w.w1mpro,\n"
        "    w.w1mpro_error,\n"
        "    w.w2mpro,\n"
        "    w.w2mpro_error,\n"
        "    w.w3mpro,\n"
        "    w.w3mpro_error,\n"
        "    w.w4mpro,\n"
        "    w.w4mpro_error,\n"
        "    w.ph_qual,\n"
        "    w.cc_flags,\n"
        "    w.ext_flag,\n"
        "    w.var_flag\n"
        f"FROM {release}.allwise_best_neighbour AS xm\n"
        "INNER JOIN gaiadr1.allwise_original_valid AS w\n"
        "    ON xm.allwise_oid = w.allwise_oid\n"
        f"WHERE xm.source_id IN ({in_list})"
    )


def build_gaia_tmass_by_ids_adql(
    source_ids: Sequence[int | str],
    *,
    release: str = "gaiadr3",
) -> str:
    """Build a primary-key indexed 2MASS lookup ADQL query for known Gaia source_ids."""
    _validate_release(release, allowed=("gaiadr3",))
    in_list = _format_source_id_list(source_ids)
    return (
        "SELECT\n"
        "    txm.source_id,\n"
        "    txm.angular_distance AS tmass_ang_dist_arcsec,\n"
        "    t.designation AS tmass_designation,\n"
        "    t.j_m,\n"
        "    t.j_msigcom,\n"
        "    t.h_m,\n"
        "    t.h_msigcom,\n"
        "    t.ks_m,\n"
        "    t.ks_msigcom,\n"
        "    t.ph_qual AS tmass_ph_qual\n"
        f"FROM {release}.tmass_psc_xsc_best_neighbour AS txm\n"
        "INNER JOIN gaiadr1.tmass_original_valid AS t\n"
        "    ON txm.original_ext_source_id = t.designation\n"
        f"WHERE txm.source_id IN ({in_list})"
    )


class GaiaCatalog:
    """High-level adapter for querying Gaia DR3/DR4 and pre-matched AllWISE via TAP."""

    def __init__(
        self,
        *,
        endpoint: str | TapEndpoint = "gaia",
        release: str = "gaiadr3",
        cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
        client: TapClient | None = None,
    ) -> None:
        _validate_release(release, allowed=SUPPORTED_GAIA_RELEASES)
        self.release = release
        self.client = client or TapClient(endpoint, cache_dir=cache_dir)

    def query_adql(
        self,
        adql: str,
        *,
        mode: Literal["sync", "async"] = "sync",
        maxrec: int | None = None,
        uploads: dict[str, Any] | None = None,
        timeout: float | None = None,
        cache: bool = True,
        cache_key: str | None = None,
        force_refresh: bool = False,
    ) -> pl.DataFrame:
        """Run an arbitrary ADQL query against the Gaia TAP service."""
        return self.client.query(
            adql,
            mode=mode,
            maxrec=maxrec,
            uploads=uploads,
            timeout=timeout,
            cache=cache,
            cache_key=cache_key,
            force_refresh=force_refresh,
        )

    def cone_search(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        release: str | None = None,
        limit: int | None = 5000,
        columns: Sequence[str] = CORE_GAIA_COLUMNS,
        min_parallax_mas: float | None = None,
        min_parallax_over_error: float | None = None,
        max_ruwe: float | None = None,
        max_g_mag: float | None = None,
        extra_where: Sequence[str] = (),
        mode: Literal["sync", "async"] = "sync",
        cache: bool = True,
        cache_key: str | None = None,
        force_refresh: bool = False,
    ) -> pl.DataFrame:
        """Execute a cone search against `{release}.gaia_source`."""
        adql = build_gaia_cone_adql(
            ra_deg,
            dec_deg,
            radius_deg,
            release=release or self.release,
            limit=limit,
            columns=columns,
            min_parallax_mas=min_parallax_mas,
            min_parallax_over_error=min_parallax_over_error,
            max_ruwe=max_ruwe,
            max_g_mag=max_g_mag,
            extra_where=extra_where,
        )
        return self.query_adql(
            adql,
            mode=mode,
            cache=cache,
            cache_key=cache_key,
            force_refresh=force_refresh,
        )

    def allwise_crossmatch(
        self,
        *,
        release: str = "gaiadr3",
        ra_deg: float | None = None,
        dec_deg: float | None = None,
        radius_deg: float | None = None,
        limit: int | None = 5000,
        min_parallax_mas: float | None = None,
        min_parallax_over_error: float | None = 5.0,
        max_ruwe: float | None = 1.4,
        max_angular_distance_arcsec: float | None = 2.0,
        require_w3: bool = False,
        require_w4: bool = False,
        clean_cc_flags: bool = False,
        max_ext_flag: int | None = None,
        ph_qual_like: str | None = None,
        extra_where: Sequence[str] = (),
        mode: Literal["sync", "async"] = "sync",
        cache: bool = True,
        cache_key: str | None = None,
        force_refresh: bool = False,
    ) -> pl.DataFrame:
        """Execute a server-side Gaia x AllWISE cross-match query on ESA Gaia TAP."""
        adql = build_gaia_allwise_adql(
            release=release,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            radius_deg=radius_deg,
            limit=limit,
            min_parallax_mas=min_parallax_mas,
            min_parallax_over_error=min_parallax_over_error,
            max_ruwe=max_ruwe,
            max_angular_distance_arcsec=max_angular_distance_arcsec,
            require_w3=require_w3,
            require_w4=require_w4,
            clean_cc_flags=clean_cc_flags,
            max_ext_flag=max_ext_flag,
            ph_qual_like=ph_qual_like,
            extra_where=extra_where,
        )
        return self.query_adql(
            adql,
            mode=mode,
            cache=cache,
            cache_key=cache_key,
            force_refresh=force_refresh,
        )

    def tmass_allwise_crossmatch(
        self,
        *,
        release: str = "gaiadr3",
        ra_deg: float | None = None,
        dec_deg: float | None = None,
        radius_deg: float | None = None,
        limit: int | None = 5000,
        min_parallax_mas: float | None = None,
        max_parallax_mas: float | None = None,
        min_parallax_over_error: float | None = 10.0,
        max_ruwe: float | None = 1.4,
        max_angular_distance_arcsec: float | None = 2.0,
        require_2mass: bool = False,
        clean_cc_flags: bool = False,
        max_ext_flag: int | None = None,
        ph_qual_like: str | None = None,
        extra_where: Sequence[str] = (),
        mode: Literal["sync", "async"] = "sync",
        cache: bool = True,
        cache_key: str | None = None,
        force_refresh: bool = False,
    ) -> pl.DataFrame:
        """Execute a 10-band Gaia DR3 x AllWISE x 2MASS query on ESA Gaia TAP."""
        adql = build_gaia_tmass_allwise_adql(
            release=release,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            radius_deg=radius_deg,
            limit=limit,
            min_parallax_mas=min_parallax_mas,
            max_parallax_mas=max_parallax_mas,
            min_parallax_over_error=min_parallax_over_error,
            max_ruwe=max_ruwe,
            max_angular_distance_arcsec=max_angular_distance_arcsec,
            require_2mass=require_2mass,
            clean_cc_flags=clean_cc_flags,
            max_ext_flag=max_ext_flag,
            ph_qual_like=ph_qual_like,
            extra_where=extra_where,
        )
        return self.query_adql(
            adql,
            mode=mode,
            cache=cache,
            cache_key=cache_key,
            force_refresh=force_refresh,
        )

    def fetch_astrophysical_parameters(
        self,
        source_ids: Sequence[int | str],
        *,
        release: str = "gaiadr3",
        batch_size: int = 200,
        cache: bool = True,
        cache_key_prefix: str | None = None,
    ) -> pl.DataFrame:
        """Fetch Gaia DR3 DSC probabilities and GSP-Phot parameters for specific source_ids."""
        if not source_ids:
            return pl.DataFrame(schema={"source_id": pl.Int64})

        unique_ids = list(dict.fromkeys(int(s) for s in source_ids))
        frames: list[pl.DataFrame] = []
        for start in range(0, len(unique_ids), batch_size):
            chunk = unique_ids[start : start + batch_size]
            adql = build_gaia_astrophysical_params_adql(chunk, release=release)
            ckey = f"{cache_key_prefix}_{start}" if cache_key_prefix is not None else None
            df = self.query_adql(adql, mode="sync", cache=cache, cache_key=ckey)
            if not df.is_empty():
                frames.append(df)

        if not frames:
            return pl.DataFrame(schema={"source_id": pl.Int64})
        return pl.concat(frames, how="diagonal_relaxed").unique(subset=["source_id"], keep="first")

    def fetch_allwise_for_sources(
        self,
        source_ids: Sequence[int | str],
        *,
        release: str = "gaiadr3",
        batch_size: int = 200,
        cache: bool = True,
        cache_key_prefix: str | None = None,
    ) -> pl.DataFrame:
        """Fetch AllWISE best-neighbour photometry for known Gaia source_ids (indexed lookup)."""
        if not source_ids:
            return pl.DataFrame(schema={"source_id": pl.Int64})

        unique_ids = list(dict.fromkeys(int(s) for s in source_ids))
        frames: list[pl.DataFrame] = []
        for start in range(0, len(unique_ids), batch_size):
            chunk = unique_ids[start : start + batch_size]
            adql = build_gaia_allwise_by_ids_adql(chunk, release=release)
            ckey = f"{cache_key_prefix}_{start}" if cache_key_prefix is not None else None
            df = self.query_adql(adql, mode="sync", cache=cache, cache_key=ckey)
            if not df.is_empty():
                frames.append(df)

        if not frames:
            return pl.DataFrame(schema={"source_id": pl.Int64})
        return pl.concat(frames, how="diagonal_relaxed").unique(subset=["source_id"], keep="first")

    def fetch_tmass_for_sources(
        self,
        source_ids: Sequence[int | str],
        *,
        release: str = "gaiadr3",
        batch_size: int = 200,
        cache: bool = True,
        cache_key_prefix: str | None = None,
    ) -> pl.DataFrame:
        """Fetch 2MASS best-neighbour photometry for known Gaia source_ids (indexed lookup)."""
        if not source_ids:
            return pl.DataFrame(schema={"source_id": pl.Int64})

        unique_ids = list(dict.fromkeys(int(s) for s in source_ids))
        frames: list[pl.DataFrame] = []
        for start in range(0, len(unique_ids), batch_size):
            chunk = unique_ids[start : start + batch_size]
            adql = build_gaia_tmass_by_ids_adql(chunk, release=release)
            ckey = f"{cache_key_prefix}_{start}" if cache_key_prefix is not None else None
            df = self.query_adql(adql, mode="sync", cache=cache, cache_key=ckey)
            if not df.is_empty():
                frames.append(df)

        if not frames:
            return pl.DataFrame(schema={"source_id": pl.Int64})
        return pl.concat(frames, how="diagonal_relaxed").unique(subset=["source_id"], keep="first")
