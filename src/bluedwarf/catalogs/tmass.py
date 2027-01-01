"""NASA/IPAC IRSA 2MASS (PSC and XSC) TAP query builders and adapter."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import polars as pl

from bluedwarf.catalogs.gaia import _validate_like_pattern, validate_cone, validate_limit
from bluedwarf.catalogs.tap import DEFAULT_CACHE_DIR, TapClient, TapEndpoint

TMASS_PSC_TABLE = "fp_psc"
TMASS_XSC_TABLE = "fp_xsc"

TMASS_PSC_COLUMNS: tuple[str, ...] = (
    "designation",
    "ra",
    "dec",
    "j_m",
    "j_msigcom",
    "h_m",
    "h_msigcom",
    "k_m",
    "k_msigcom",
    "ph_qual",
    "rd_flg",
    "bl_flg",
    "cc_flg",
    "gal_contam",
)

TMASS_XSC_COLUMNS: tuple[str, ...] = (
    "designation",
    "ra",
    "dec",
    "j_m_k20fe",
    "j_msig_k20fe",
    "h_m_k20fe",
    "h_msig_k20fe",
    "k_m_k20fe",
    "k_msig_k20fe",
    "r_k20fe",
    "j_m_ext",
    "h_m_ext",
    "k_m_ext",
    "cc_flg",
    "vc",
)


def build_tmass_psc_cone_adql(
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    *,
    limit: int | None = 5000,
    columns: Sequence[str] = TMASS_PSC_COLUMNS,
    max_k_mag: float | None = None,
    ph_qual_like: str | None = None,
    clean_cc_flg: bool = False,
    extra_where: Sequence[str] = (),
) -> str:
    """Build an ADQL cone-search query against IRSA's 2MASS Point Source Catalog (`fp_psc`)."""
    validate_cone(ra_deg, dec_deg, radius_deg)
    validate_limit(limit)
    if not columns:
        raise ValueError("columns must not be empty")

    top_clause = f"TOP {limit} " if limit is not None else ""
    select_cols = ",\n    ".join(columns)

    where_clauses = [
        "CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.8f})) = 1"
    ]
    if max_k_mag is not None:
        where_clauses.append(f"k_m <= {float(max_k_mag)}")
    if ph_qual_like is not None:
        pattern = _validate_like_pattern(ph_qual_like)
        where_clauses.append(f"ph_qual LIKE '{pattern}'")
    if clean_cc_flg:
        where_clauses.append("cc_flg = '000'")
    where_clauses.extend(extra_where)

    where_sql = "\n    AND ".join(where_clauses)
    return (
        f"SELECT {top_clause}\n"
        f"    {select_cols}\n"
        f"FROM {TMASS_PSC_TABLE}\n"
        f"WHERE\n"
        f"    {where_sql}"
    )


def build_tmass_xsc_cone_adql(
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    *,
    limit: int | None = 5000,
    columns: Sequence[str] = TMASS_XSC_COLUMNS,
    max_k_ext_mag: float | None = None,
    min_r_k20fe_arcsec: float | None = None,
    extra_where: Sequence[str] = (),
) -> str:
    """Build an ADQL cone-search query against IRSA's 2MASS Extended Source Catalog (`fp_xsc`)."""
    validate_cone(ra_deg, dec_deg, radius_deg)
    validate_limit(limit)
    if not columns:
        raise ValueError("columns must not be empty")

    top_clause = f"TOP {limit} " if limit is not None else ""
    select_cols = ",\n    ".join(columns)

    where_clauses = [
        "CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.8f})) = 1"
    ]
    if max_k_ext_mag is not None:
        where_clauses.append(f"k_m_ext <= {float(max_k_ext_mag)}")
    if min_r_k20fe_arcsec is not None:
        where_clauses.append(f"r_k20fe >= {float(min_r_k20fe_arcsec)}")
    where_clauses.extend(extra_where)

    where_sql = "\n    AND ".join(where_clauses)
    return (
        f"SELECT {top_clause}\n"
        f"    {select_cols}\n"
        f"FROM {TMASS_XSC_TABLE}\n"
        f"WHERE\n"
        f"    {where_sql}"
    )


class TmassCatalog:
    """High-level adapter for querying IRSA 2MASS PSC and 2MASS XSC (galaxies) via TAP."""

    def __init__(
        self,
        *,
        endpoint: str | TapEndpoint = "irsa",
        cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
        client: TapClient | None = None,
    ) -> None:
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

    def psc_cone_search(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        limit: int | None = 5000,
        columns: Sequence[str] = TMASS_PSC_COLUMNS,
        max_k_mag: float | None = None,
        ph_qual_like: str | None = None,
        clean_cc_flg: bool = False,
        extra_where: Sequence[str] = (),
        mode: Literal["sync", "async"] = "sync",
        cache: bool = True,
        cache_key: str | None = None,
        force_refresh: bool = False,
    ) -> pl.DataFrame:
        adql = build_tmass_psc_cone_adql(
            ra_deg,
            dec_deg,
            radius_deg,
            limit=limit,
            columns=columns,
            max_k_mag=max_k_mag,
            ph_qual_like=ph_qual_like,
            clean_cc_flg=clean_cc_flg,
            extra_where=extra_where,
        )
        return self.query_adql(
            adql,
            mode=mode,
            cache=cache,
            cache_key=cache_key,
            force_refresh=force_refresh,
        )

    def xsc_cone_search(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        limit: int | None = 5000,
        columns: Sequence[str] = TMASS_XSC_COLUMNS,
        max_k_ext_mag: float | None = None,
        min_r_k20fe_arcsec: float | None = None,
        extra_where: Sequence[str] = (),
        mode: Literal["sync", "async"] = "sync",
        cache: bool = True,
        cache_key: str | None = None,
        force_refresh: bool = False,
    ) -> pl.DataFrame:
        adql = build_tmass_xsc_cone_adql(
            ra_deg,
            dec_deg,
            radius_deg,
            limit=limit,
            columns=columns,
            max_k_ext_mag=max_k_ext_mag,
            min_r_k20fe_arcsec=min_r_k20fe_arcsec,
            extra_where=extra_where,
        )
        return self.query_adql(
            adql,
            mode=mode,
            cache=cache,
            cache_key=cache_key,
            force_refresh=force_refresh,
        )
