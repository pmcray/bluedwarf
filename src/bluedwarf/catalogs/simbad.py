"""SIMBAD TAP cross-identification and OOCO astrophysical contaminant classification."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import polars as pl

from bluedwarf.catalogs.gaia import validate_cone, validate_limit
from bluedwarf.catalogs.tap import DEFAULT_CACHE_DIR, TapClient, TapEndpoint

# Coarse OOCO-oriented mapping from SIMBAD otype codes (both short and modern taxonomy).
_SIMBAD_CATEGORY_MAP: dict[str, str] = {
    # White dwarfs & compact degenerates
    "WD*": "white_dwarf",
    "WD?": "white_dwarf",
    "ZZ*": "white_dwarf",
    "el*": "white_dwarf",
    # Binaries, CVs, X-ray binaries
    "CV*": "binary_or_cv",
    "CV?": "binary_or_cv",
    "SB*": "binary_or_cv",
    "EB*": "binary_or_cv",
    "XB*": "binary_or_cv",
    "Sy*": "binary_or_cv",
    "No*": "binary_or_cv",
    "DN*": "binary_or_cv",
    "NL*": "binary_or_cv",
    "**": "binary_or_cv",
    # Hot subdwarfs
    "s*b": "hot_subdwarf",
    "s*o": "hot_subdwarf",
    "sdB": "hot_subdwarf",
    "sdO": "hot_subdwarf",
    # Young stellar objects / pre-MS / debris-disk hosts
    "Y*O": "yso_or_pms",
    "Y*?": "yso_or_pms",
    "TT*": "yso_or_pms",
    "Or*": "yso_or_pms",
    "Ae*": "yso_or_pms",
    "pr*": "yso_or_pms",
    "Be*": "yso_or_pms",
    # Giants, AGB, carbon stars, Miras (mass-loss dust shells)
    "RG*": "giant_or_agb",
    "AB*": "giant_or_agb",
    "C*": "giant_or_agb",
    "S*": "giant_or_agb",
    "Mi*": "giant_or_agb",
    "LP*": "giant_or_agb",
    "OH*": "giant_or_agb",
    "pA*": "giant_or_agb",
    # Brown dwarfs & substellar
    "BD*": "brown_dwarf",
    "BD?": "brown_dwarf",
    # Extragalactic / AGN / QSO
    "G": "galaxy_or_agn",
    "GiG": "galaxy_or_agn",
    "GiC": "galaxy_or_agn",
    "Sy1": "galaxy_or_agn",
    "Sy2": "galaxy_or_agn",
    "SyG": "galaxy_or_agn",
    "AGN": "galaxy_or_agn",
    "QSO": "galaxy_or_agn",
    "BLL": "galaxy_or_agn",
    "LIN": "galaxy_or_agn",
    "IG": "galaxy_or_agn",
    "EmG": "galaxy_or_agn",
    "SBG": "galaxy_or_agn",
    # Normal / high-PM stars
    "PM*": "normal_star",
    "*": "normal_star",
    "V*": "normal_star",
    "BY*": "normal_star",
    "Fl*": "normal_star",
    "Ro*": "normal_star",
    "LP?": "normal_star",
}


def classify_simbad_otype(otype: str | None) -> str:
    """Map a SIMBAD `otype` string into an OOCO vetting category."""
    if not otype or not isinstance(otype, str):
        return "unmatched"
    code = otype.strip()
    if code in _SIMBAD_CATEGORY_MAP:
        return _SIMBAD_CATEGORY_MAP[code]

    lower = code.lower()
    if "wd" in lower or "whitedwarf" in lower:
        return "white_dwarf"
    if "bd" in lower or "brownd" in lower:
        return "brown_dwarf"
    if "yso" in lower or "ttauri" in lower or "pre-ms" in lower:
        return "yso_or_pms"
    if any(tok in lower for tok in ("cv", "bin", "eclip", "catacl", "nova", "symbio")):
        return "binary_or_cv"
    if any(tok in lower for tok in ("agb", "giant", "mira", "carbon", "lpv")):
        return "giant_or_agb"
    if any(tok in lower for tok in ("qso", "agn", "seyfert", "galaxy", "blazar", "liner")):
        return "galaxy_or_agn"
    if "subdwarf" in lower or "sdb" in lower or "sdo" in lower:
        return "hot_subdwarf"
    if "*" in code or "star" in lower:
        return "normal_star"
    return "other"


def build_simbad_gaia_ids_adql(
    source_ids: Sequence[int | str],
    *,
    release_prefix: str = "Gaia DR3",
) -> str:
    """Build a SIMBAD TAP ADQL query looking up objects by Gaia source_id."""
    cleaned: list[str] = []
    for sid in source_ids:
        s = str(sid).strip()
        if not s.isdigit():
            raise ValueError(f"Expected numeric Gaia source_id, got {sid!r}")
        cleaned.append(f"'{release_prefix} {s}'")
    if not cleaned:
        raise ValueError("source_ids must not be empty")

    in_list = ", ".join(cleaned)
    return (
        "SELECT\n"
        "    b.oid,\n"
        "    b.main_id,\n"
        "    b.ra,\n"
        "    b.dec,\n"
        "    b.otype,\n"
        "    b.sp_type,\n"
        "    b.rvz_redshift,\n"
        "    i.id AS matched_id\n"
        "FROM basic AS b\n"
        "INNER JOIN ident AS i\n"
        "    ON b.oid = i.oidref\n"
        f"WHERE i.id IN ({in_list})"
    )


def build_simbad_cone_adql(
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    *,
    limit: int | None = 500,
) -> str:
    """Build a SIMBAD TAP cone-search ADQL query."""
    validate_cone(ra_deg, dec_deg, radius_deg)
    validate_limit(limit)
    top_clause = f"TOP {limit} " if limit is not None else ""
    return (
        f"SELECT {top_clause}\n"
        "    b.oid,\n"
        "    b.main_id,\n"
        "    b.ra,\n"
        "    b.dec,\n"
        "    b.otype,\n"
        "    b.sp_type,\n"
        "    b.rvz_redshift\n"
        "FROM basic AS b\n"
        "WHERE\n"
        "    1 = CONTAINS(POINT('ICRS', b.ra, b.dec), "
        f"CIRCLE('ICRS', {ra_deg:.8f}, {dec_deg:.8f}, {radius_deg:.8f}))"
    )


class SimbadCatalog:
    """SIMBAD TAP adapter with mirror fallback and OOCO vetting categorization."""

    def __init__(
        self,
        *,
        endpoints: Sequence[str | TapEndpoint] = ("simbad", "simbad-cfa"),
        cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
        clients: Sequence[TapClient] | None = None,
    ) -> None:
        if clients is not None:
            self.clients = list(clients)
        else:
            self.clients = [
                TapClient(ep, cache_dir=cache_dir, max_retries=2, backoff_seconds=1.0)
                for ep in endpoints
            ]
        if not self.clients:
            raise ValueError("At least one SIMBAD TapClient must be configured")

    def query_adql(
        self,
        adql: str,
        *,
        mode: Literal["sync", "async"] = "sync",
        cache: bool = True,
        cache_key: str | None = None,
        force_refresh: bool = False,
    ) -> pl.DataFrame:
        """Execute an ADQL query against SIMBAD with automatic mirror fallback."""
        last_exc: Exception | None = None
        for client in self.clients:
            try:
                return client.query(
                    adql,
                    mode=mode,
                    cache=cache,
                    cache_key=cache_key,
                    force_refresh=force_refresh,
                )
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def lookup_gaia_ids(
        self,
        source_ids: Sequence[int | str],
        *,
        release_prefix: str = "Gaia DR3",
        batch_size: int = 100,
        cache: bool = True,
        cache_key_prefix: str | None = None,
    ) -> pl.DataFrame:
        """Look up a list of Gaia source_ids in SIMBAD, returning a Polars DataFrame."""
        if not source_ids:
            return pl.DataFrame(
                schema={
                    "source_id": pl.Int64,
                    "simbad_main_id": pl.Utf8,
                    "simbad_otype": pl.Utf8,
                    "simbad_sp_type": pl.Utf8,
                    "simbad_redshift": pl.Float64,
                    "simbad_category": pl.Utf8,
                }
            )

        frames: list[pl.DataFrame] = []
        prefix_len = len(release_prefix) + 1
        unique_ids = list(dict.fromkeys(int(s) for s in source_ids))

        for start in range(0, len(unique_ids), batch_size):
            chunk = unique_ids[start : start + batch_size]
            adql = build_simbad_gaia_ids_adql(chunk, release_prefix=release_prefix)
            ckey = (
                f"{cache_key_prefix}_{start}"
                if cache_key_prefix is not None
                else None
            )
            raw = self.query_adql(adql, cache=cache, cache_key=ckey)
            if raw.is_empty():
                continue

            parsed_ids: list[int | None] = []
            cats: list[str] = []
            for row in raw.iter_rows(named=True):
                mid = str(row.get("matched_id", "")).strip()
                sid_str = mid[prefix_len:].strip() if mid.startswith(release_prefix) else ""
                parsed_ids.append(int(sid_str) if sid_str.isdigit() else None)
                cats.append(classify_simbad_otype(row.get("otype")))

            batch_df = pl.DataFrame(
                {
                    "source_id": pl.Series(parsed_ids, dtype=pl.Int64),
                    "simbad_main_id": raw["main_id"].cast(pl.Utf8),
                    "simbad_otype": raw["otype"].cast(pl.Utf8),
                    "simbad_sp_type": raw["sp_type"].cast(pl.Utf8),
                    "simbad_redshift": raw["rvz_redshift"].cast(pl.Float64),
                    "simbad_category": pl.Series(cats, dtype=pl.Utf8),
                }
            ).filter(pl.col("source_id").is_not_null())
            frames.append(batch_df)

        if not frames:
            return pl.DataFrame(
                schema={
                    "source_id": pl.Int64,
                    "simbad_main_id": pl.Utf8,
                    "simbad_otype": pl.Utf8,
                    "simbad_sp_type": pl.Utf8,
                    "simbad_redshift": pl.Float64,
                    "simbad_category": pl.Utf8,
                }
            )

        return pl.concat(frames, how="diagonal_relaxed").unique(subset=["source_id"], keep="first")

    def cone_search(
        self,
        ra_deg: float,
        dec_deg: float,
        radius_deg: float,
        *,
        limit: int | None = 500,
        cache: bool = True,
        cache_key: str | None = None,
    ) -> pl.DataFrame:
        """Run a SIMBAD cone search and append `simbad_category`."""
        adql = build_simbad_cone_adql(ra_deg, dec_deg, radius_deg, limit=limit)
        df = self.query_adql(adql, cache=cache, cache_key=cache_key)
        if df.is_empty():
            return df.with_columns(pl.Series("simbad_category", [], dtype=pl.Utf8))
        cats = [classify_simbad_otype(v) for v in df["otype"].to_list()]
        return df.with_columns(pl.Series("simbad_category", cats, dtype=pl.Utf8))


def annotate_with_simbad(
    df: pl.DataFrame,
    *,
    simbad: SimbadCatalog | None = None,
    release_prefix: str = "Gaia DR3",
    cache_key_prefix: str | None = None,
    allow_offline_fallback: bool = True,
) -> pl.DataFrame:
    """Left-join SIMBAD identifications and OOCO categories onto a Gaia candidate DataFrame."""
    if "source_id" not in df.columns:
        raise ValueError("DataFrame must contain a 'source_id' column for SIMBAD lookup")

    if df.is_empty():
        return df.with_columns(
            [
                pl.Series("simbad_main_id", [], dtype=pl.Utf8),
                pl.Series("simbad_otype", [], dtype=pl.Utf8),
                pl.Series("simbad_sp_type", [], dtype=pl.Utf8),
                pl.Series("simbad_redshift", [], dtype=pl.Float64),
                pl.Series("simbad_category", [], dtype=pl.Utf8),
            ]
        )

    client = simbad or SimbadCatalog()
    source_ids = [int(s) for s in df["source_id"].drop_nulls().to_list()]

    try:
        matches = client.lookup_gaia_ids(
            source_ids,
            release_prefix=release_prefix,
            cache_key_prefix=cache_key_prefix,
        )
    except Exception:
        if not allow_offline_fallback:
            raise
        return df.with_columns(
            [
                pl.lit(None, dtype=pl.Utf8).alias("simbad_main_id"),
                pl.lit(None, dtype=pl.Utf8).alias("simbad_otype"),
                pl.lit(None, dtype=pl.Utf8).alias("simbad_sp_type"),
                pl.lit(None, dtype=pl.Float64).alias("simbad_redshift"),
                pl.lit("simbad_unavailable", dtype=pl.Utf8).alias("simbad_category"),
            ]
        )

    joined = df.join(matches, on="source_id", how="left")
    return joined.with_columns(pl.col("simbad_category").fill_null("unmatched"))
