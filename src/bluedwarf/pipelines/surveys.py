"""Tiled multi-shell OOCO survey runners combining Gaia, 2MASS, WISE, and upper limits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from bluedwarf.analysis.limits import (
    LOCAL_M_DWARF_DENSITY_PC3,
    LOCAL_WD_DENSITY_PC3,
    SpaceDensityUpperLimit,
    compute_space_density_upper_limit,
)
from bluedwarf.catalogs.gaia import GaiaCatalog
from bluedwarf.catalogs.simbad import SimbadCatalog, annotate_with_simbad
from bluedwarf.catalogs.wise import WiseCatalog
from bluedwarf.pipelines.dwarfs import (
    BlackDwarfConfig,
    BlueDwarfConfig,
    CatwiseBlackDwarfConfig,
    build_gaia_black_dwarf_adql,
    build_gaia_blue_dwarf_adql,
    select_black_dwarf_candidates,
    select_blue_dwarf_candidates,
    select_catwise_black_dwarf_candidates,
)


@dataclass(frozen=True, slots=True)
class DwarfCensusResult:
    """Output bundle from a tiled volume-limited Blue or Black Dwarf survey."""

    target_class: str
    raw_count: int
    candidates: pl.DataFrame
    clean_count: int
    upper_limit: SpaceDensityUpperLimit
    shell_counts: dict[str, int]


def _concat_dedup(frames: list[pl.DataFrame], *, id_col: str = "source_id") -> pl.DataFrame:
    if not frames:
        return pl.DataFrame()
    combined = pl.concat(frames, how="diagonal_relaxed")
    if id_col in combined.columns:
        return combined.unique(subset=[id_col], keep="first")
    return combined


def run_blue_dwarf_census(
    gaia: GaiaCatalog,
    *,
    parallax_shells_mas: Sequence[tuple[float, float | None]] = (
        (10.0, None),
        (5.0, 10.0),
        (3.3333, 5.0),
        (2.5, 3.3333),
    ),
    limit_per_shell: int = 500,
    include_2mass: bool = True,
    config: BlueDwarfConfig | None = None,
    fetch_gaia_ap: bool = True,
    annotate_simbad: bool = False,
    simbad: SimbadCatalog | None = None,
    completeness: float = 0.85,
    cache_prefix: str = "census_blue_dwarf",
) -> DwarfCensusResult:
    """Run a tiled parallax-shell Gaia x AllWISE x 2MASS Blue Dwarf Gap census."""
    frames: list[pl.DataFrame] = []
    shell_counts: dict[str, int] = {}

    for plx_min, plx_max in parallax_shells_mas:
        d_max = round(1000.0 / plx_min)
        d_min = 0 if plx_max is None else round(1000.0 / plx_max)
        label = f"{d_min}_{d_max}pc"
        # Stage 1: fast Gaia-only HR-gap selection (avoids multi-table TAP timeouts)
        adql = build_gaia_blue_dwarf_adql(
            release="gaiadr3",
            include_allwise=False,
            include_2mass=False,
            limit=limit_per_shell,
            min_parallax_mas=plx_min,
            max_parallax_mas=plx_max,
        )
        df_shell = gaia.query_adql(
            adql,
            mode="async",
            cache_key=f"{cache_prefix}_gaia_{label}",
        )
        shell_counts[label] = df_shell.height
        if not df_shell.is_empty():
            frames.append(df_shell)

    raw_df = _concat_dedup(frames)
    if raw_df.is_empty():
        cands = pl.DataFrame()
    else:
        # Stage 2: fast primary-key indexed enrichment with AllWISE + 2MASS for 10-band SEDs
        src_ids = raw_df["source_id"].to_list()
        aw_df = gaia.fetch_allwise_for_sources(src_ids, cache_key_prefix=f"{cache_prefix}_aw")
        if not aw_df.is_empty():
            raw_df = raw_df.join(aw_df, on="source_id", how="left")
        if include_2mass:
            tm_df = gaia.fetch_tmass_for_sources(src_ids, cache_key_prefix=f"{cache_prefix}_tm")
            if not tm_df.is_empty():
                raw_df = raw_df.join(tm_df, on="source_id", how="left")

        cands = select_blue_dwarf_candidates(raw_df, config=config, fit_sed=True)

        if fetch_gaia_ap and not cands.is_empty():
            ap_df = gaia.fetch_astrophysical_parameters(
                cands["source_id"].to_list(),
                cache_key_prefix=f"{cache_prefix}_ap",
            )
            if not ap_df.is_empty():
                cands = cands.join(ap_df, on="source_id", how="left")

        if annotate_simbad and not cands.is_empty():
            cands = annotate_with_simbad(
                cands,
                simbad=simbad,
                cache_key_prefix=f"{cache_prefix}_simbad",
                allow_offline_fallback=True,
            )

    clean_count = (
        int((cands["contaminant_flags"] == "clean").sum())
        if not cands.is_empty() and "contaminant_flags" in cands.columns
        else 0
    )
    min_plx = min(s[0] for s in parallax_shells_mas)
    max_dist_pc = 1000.0 / min_plx

    limit_res = compute_space_density_upper_limit(
        "blue-dwarf",
        n_detections=clean_count,
        distance_max_pc=max_dist_pc,
        completeness=completeness,
        scale_height_pc=300.0,
        reference_density_pc3=LOCAL_M_DWARF_DENSITY_PC3,
        reference_label="local M-dwarf density",
    )

    return DwarfCensusResult(
        target_class="blue-dwarf",
        raw_count=raw_df.height,
        candidates=cands,
        clean_count=clean_count,
        upper_limit=limit_res,
        shell_counts=shell_counts,
    )


def run_black_dwarf_census(
    gaia: GaiaCatalog,
    *,
    parallax_shells_mas: Sequence[tuple[float, float | None]] = (
        (20.0, None),
        (10.0, 20.0),
    ),
    limit_per_shell: int = 300,
    include_ir: bool = True,
    min_abs_g_mag: float = 15.5,
    config: BlackDwarfConfig | None = None,
    completeness: float = 0.70,
    cache_prefix: str = "census_black_dwarf",
) -> DwarfCensusResult:
    """Run a tiled volume-limited Gaia (+ optional 2MASS/AllWISE) Black Dwarf census."""
    frames: list[pl.DataFrame] = []
    shell_counts: dict[str, int] = {}

    for plx_min, plx_max in parallax_shells_mas:
        d_max = round(1000.0 / plx_min)
        d_min = 0 if plx_max is None else round(1000.0 / plx_max)
        label = f"{d_min}_{d_max}pc"
        # Stage 1: fast Gaia-only faint degenerate selection
        adql = build_gaia_black_dwarf_adql(
            release="gaiadr3",
            include_allwise=False,
            include_2mass=False,
            limit=limit_per_shell,
            min_parallax_mas=plx_min,
            max_parallax_mas=plx_max,
            min_abs_g_mag=min_abs_g_mag,
        )
        df_shell = gaia.query_adql(
            adql,
            mode="async",
            cache_key=f"{cache_prefix}_gaia_{label}",
        )
        shell_counts[label] = df_shell.height
        if not df_shell.is_empty():
            frames.append(df_shell)

    raw_df = _concat_dedup(frames)
    if not raw_df.is_empty() and include_ir:
        src_ids = raw_df["source_id"].to_list()
        aw_df = gaia.fetch_allwise_for_sources(src_ids, cache_key_prefix=f"{cache_prefix}_aw")
        if not aw_df.is_empty():
            raw_df = raw_df.join(aw_df, on="source_id", how="left")
        tm_df = gaia.fetch_tmass_for_sources(src_ids, cache_key_prefix=f"{cache_prefix}_tm")
        if not tm_df.is_empty():
            raw_df = raw_df.join(tm_df, on="source_id", how="left")
    cands = (
        select_black_dwarf_candidates(raw_df, config=config, fit_sed=True)
        if not raw_df.is_empty()
        else pl.DataFrame()
    )
    clean_count = (
        int((cands["contaminant_flags"] == "clean").sum())
        if not cands.is_empty() and "contaminant_flags" in cands.columns
        else 0
    )
    # Only count genuinely sub-cooling-floor (< 2500 K) multi-band clean candidates as true OOCOs
    sub_floor_count = 0
    if not cands.is_empty() and "sed_teff_k" in cands.columns and "sed_n_bands" in cands.columns:
        sub_floor_count = int(
            cands.filter(
                (pl.col("contaminant_flags") == "clean")
                & (pl.col("sed_n_bands") >= 4)
                & (pl.col("sed_teff_k") < 2500.0)
            ).height
        )

    min_plx = min(s[0] for s in parallax_shells_mas)
    max_dist_pc = 1000.0 / min_plx

    limit_res = compute_space_density_upper_limit(
        "black-dwarf",
        n_detections=sub_floor_count,
        distance_max_pc=max_dist_pc,
        completeness=completeness,
        scale_height_pc=300.0,
        reference_density_pc3=LOCAL_WD_DENSITY_PC3,
        reference_label="local white-dwarf density",
    )

    return DwarfCensusResult(
        target_class="black-dwarf",
        raw_count=raw_df.height,
        candidates=cands,
        clean_count=clean_count,
        upper_limit=limit_res,
        shell_counts=shell_counts,
    )


# High-Galactic-latitude sky tiles for CatWISE2020 optical-dropout searches
DEFAULT_CATWISE_HIGH_LAT_FIELDS: tuple[tuple[str, float, float, float], ...] = (
    ("ngp_coma", 192.8595, 27.1283, 1.5),
    ("sgp_sculptor", 12.8595, -27.1283, 1.5),
    ("lockman_hole", 161.2500, 58.0000, 1.5),
    ("cosmos_field", 150.1192, 2.2058, 1.5),
)


def run_catwise_dropout_survey(
    wise: WiseCatalog,
    gaia: GaiaCatalog,
    *,
    fields: Sequence[tuple[str, float, float, float]] = DEFAULT_CATWISE_HIGH_LAT_FIELDS,
    limit_per_field: int = 500,
    config: CatwiseBlackDwarfConfig | None = None,
    cache_prefix: str = "census_catwise_dropout",
) -> pl.DataFrame:
    """Search high-Galactic-latitude CatWISE2020 fields for cold high-PM optical dropouts."""
    cfg = config or CatwiseBlackDwarfConfig()
    results: list[pl.DataFrame] = []

    for field_name, ra_deg, dec_deg, radius_deg in fields:
        cw_df = wise.catwise_cone_search(
            ra_deg,
            dec_deg,
            radius_deg,
            limit=limit_per_field,
            min_w2_snr=cfg.min_w2_snr,
            min_w1_minus_w2=cfg.min_w1_minus_w2,
            min_total_pm_arcsec_yr=cfg.min_total_pm_arcsec_yr,
            clean_cc_flags=cfg.require_clean_cc_flags,
            mode="async",
            cache_key=f"{cache_prefix}_cw_{field_name}",
        )
        if cw_df.is_empty():
            continue

        gaia_df = gaia.cone_search(
            ra_deg,
            dec_deg,
            radius_deg,
            limit=10000,
            min_parallax_mas=1.0,
            cache_key=f"{cache_prefix}_gaia_{field_name}",
        )
        cands = select_catwise_black_dwarf_candidates(cw_df, gaia_df=gaia_df, config=cfg)
        if not cands.is_empty():
            results.append(cands.with_columns(pl.lit(field_name).alias("survey_field")))

    if not results:
        return pl.DataFrame()
    return (
        pl.concat(results, how="diagonal_relaxed")
        .unique(subset=["source_name"], keep="first")
        .sort("black_dwarf_ir_score", descending=True)
    )
