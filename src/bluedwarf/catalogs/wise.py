"""NASA/IPAC IRSA WISE TAP query builders and adapter (AllWISE and CatWISE2020)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import polars as pl

from bluedwarf.catalogs.gaia import _validate_like_pattern, validate_cone, validate_limit
from bluedwarf.catalogs.tap import DEFAULT_CACHE_DIR, TapClient, TapEndpoint

ALLWISE_TABLE = "allwise_p3as_psd"
CATWISE_TABLE = "catwise_2020"

ALLWISE_COLUMNS: tuple[str, ...] = (
    "designation",
    "ra",
    "dec",
    "w1mpro",
    "w1sigmpro",
    "w1snr",
    "w2mpro",
    "w2sigmpro",
    "w2snr",
    "w3mpro",
    "w3sigmpro",
    "w3snr",
    "w4mpro",
    "w4sigmpro",
    "w4snr",
    "ph_qual",
    "cc_flags",
    "ext_flg",
    "var_flg",
    "j_m_2mass",
    "h_m_2mass",
    "k_m_2mass",
)

CATWISE_COLUMNS: tuple[str, ...] = (
    "source_name",
    "source_id",
    "ra",
    "dec",
    "w1mpro",
    "w1sigmpro",
    "w1snr",
    "w2mpro",
    "w2sigmpro",
    "w2snr",
    "w1mpro_pm",
    "w2mpro_pm",
    "pmra",
    "pmdec",
    "sigpmra",
    "sigpmdec",
    "cc_flags",
    "ab_flags",
)


def build_allwise_cone_adql(
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    *,
    limit: int | None = 5000,
    columns: Sequence[str] = ALLWISE_COLUMNS,
    min_w1_snr: float | None = None,
    min_w2_snr: float | None = None,
    min_w3_snr: float | None = None,
    min_w4_snr: float | None = None,
    clean_cc_flags: bool = False,
    max_ext_flg: int | None = None,
    ph_qual_like: str | None = None,
    extra_where: Sequence[str] = (),
) -> str:
    """Build an ADQL cone-search query against IRSA's `allwise_p3as_psd` catalog."""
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
    if min_w1_snr is not None:
        where_clauses.append(f"w1snr >= {float(min_w1_snr)}")
    if min_w2_snr is not None:
        where_clauses.append(f"w2snr >= {float(min_w2_snr)}")
    if min_w3_snr is not None:
        where_clauses.append(f"w3snr >= {float(min_w3_snr)}")
    if min_w4_snr is not None:
        where_clauses.append(f"w4snr >= {float(min_w4_snr)}")
    if clean_cc_flags:
        where_clauses.append("cc_flags = '0000'")
    if max_ext_flg is not None:
        where_clauses.append(f"ext_flg <= {int(max_ext_flg)}")
    if ph_qual_like is not None:
        pattern = _validate_like_pattern(ph_qual_like)
        where_clauses.append(f"ph_qual LIKE '{pattern}'")
    where_clauses.extend(extra_where)

    where_sql = "\n    AND ".join(where_clauses)
    return (
        f"SELECT {top_clause}\n"
        f"    {select_cols}\n"
        f"FROM {ALLWISE_TABLE}\n"
        f"WHERE\n"
        f"    {where_sql}"
    )


def build_catwise_cone_adql(
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    *,
    limit: int | None = 5000,
    columns: Sequence[str] = CATWISE_COLUMNS,
    min_w1_snr: float | None = None,
    min_w2_snr: float | None = None,
    min_w1_minus_w2: float | None = None,
    min_total_pm_arcsec_yr: float | None = None,
    clean_cc_flags: bool = False,
    extra_where: Sequence[str] = (),
) -> str:
    """Build an ADQL cone-search query against IRSA's `catwise_2020` catalog."""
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
    if min_w1_snr is not None:
        where_clauses.append(f"w1snr >= {float(min_w1_snr)}")
    if min_w2_snr is not None:
        where_clauses.append(f"w2snr >= {float(min_w2_snr)}")
    if min_w1_minus_w2 is not None:
        where_clauses.append(f"(w1mpro - w2mpro) >= {float(min_w1_minus_w2)}")
    if min_total_pm_arcsec_yr is not None:
        where_clauses.append(
            f"SQRT(POWER(pmra, 2) + POWER(pmdec, 2)) >= {float(min_total_pm_arcsec_yr)}"
        )
    if clean_cc_flags:
        where_clauses.append("cc_flags = '0000'")
    where_clauses.extend(extra_where)

    where_sql = "\n    AND ".join(where_clauses)
    return (
        f"SELECT {top_clause}\n"
        f"    {select_cols}\n"
        f"FROM {CATWISE_TABLE}\n"
        f"WHERE\n"
        f"    {where_sql}"
    )


class WiseCatalog:
    """High-level adapter for querying AllWISE and CatWISE2020 via NASA/IPAC IRSA TAP."""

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
        """Run an arbitrary ADQL query against the IRSA TAP service."""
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

    def allwise_cone_search(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        limit: int | None = 5000,
        columns: Sequence[str] = ALLWISE_COLUMNS,
        min_w1_snr: float | None = None,
        min_w2_snr: float | None = None,
        min_w3_snr: float | None = None,
        min_w4_snr: float | None = None,
        clean_cc_flags: bool = False,
        max_ext_flg: int | None = None,
        ph_qual_like: str | None = None,
        extra_where: Sequence[str] = (),
        mode: Literal["sync", "async"] = "sync",
        cache: bool = True,
        cache_key: str | None = None,
        force_refresh: bool = False,
    ) -> pl.DataFrame:
        """Execute a cone search against IRSA AllWISE (`allwise_p3as_psd`)."""
        adql = build_allwise_cone_adql(
            ra_deg,
            dec_deg,
            radius_deg,
            limit=limit,
            columns=columns,
            min_w1_snr=min_w1_snr,
            min_w2_snr=min_w2_snr,
            min_w3_snr=min_w3_snr,
            min_w4_snr=min_w4_snr,
            clean_cc_flags=clean_cc_flags,
            max_ext_flg=max_ext_flg,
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

    def catwise_cone_search(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        limit: int | None = 5000,
        columns: Sequence[str] = CATWISE_COLUMNS,
        min_w1_snr: float | None = None,
        min_w2_snr: float | None = None,
        min_w1_minus_w2: float | None = None,
        min_total_pm_arcsec_yr: float | None = None,
        clean_cc_flags: bool = False,
        extra_where: Sequence[str] = (),
        mode: Literal["sync", "async"] = "sync",
        cache: bool = True,
        cache_key: str | None = None,
        force_refresh: bool = False,
    ) -> pl.DataFrame:
        """Execute a cone search against IRSA CatWISE2020 (`catwise_2020`)."""
        adql = build_catwise_cone_adql(
            ra_deg,
            dec_deg,
            radius_deg,
            limit=limit,
            columns=columns,
            min_w1_snr=min_w1_snr,
            min_w2_snr=min_w2_snr,
            min_w1_minus_w2=min_w1_minus_w2,
            min_total_pm_arcsec_yr=min_total_pm_arcsec_yr,
            clean_cc_flags=clean_cc_flags,
            extra_where=extra_where,
        )
        return self.query_adql(
            adql,
            mode=mode,
            cache=cache,
            cache_key=cache_key,
            force_refresh=force_refresh,
        )
