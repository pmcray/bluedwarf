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
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "bp_rp",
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
    "g.phot_g_mean_mag",
    "g.phot_bp_mean_mag",
    "g.phot_rp_mean_mag",
    "g.bp_rp",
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
