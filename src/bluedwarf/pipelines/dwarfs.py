"""Candidate selection and anomaly-scoring pipelines for Blue Dwarfs and Black Dwarfs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from bluedwarf.catalogs.crossmatch import crossmatch_sky
from bluedwarf.catalogs.gaia import (
    ALLWISE_XMATCH_RELEASES,
    CORE_GAIA_COLUMNS,
    GAIA_ALLWISE_SELECT_EXPRESSIONS,
    GAIA_TMASS_ALLWISE_SELECT_EXPRESSIONS,
    SUPPORTED_GAIA_RELEASES,
    validate_limit,
)
from bluedwarf.pipelines.hr_loci import compute_hr_features
from bluedwarf.sed.blackbody import fit_single_blackbody
from bluedwarf.sed.photometry import Sed


@dataclass(frozen=True, slots=True)
class BlueDwarfConfig:
    """Selection thresholds for Blue Dwarf candidates on the Gaia HR diagram + SED.

    Theoretical blue dwarfs (Laughlin, Bodenheimer & Adams 1997) are evolved low-mass
    stars heating to ~4200-6500 K while remaining very compact (R ~ 0.08-0.40 R_sun),
    placing them in the subluminous gap well below the FGK main sequence and clearly
    above the white-dwarf cooling sequence.
    """

    min_parallax_mas: float = 1.0
    min_parallax_over_error: float = 10.0
    max_ruwe: float = 1.4
    min_bp_rp: float = 0.25
    max_bp_rp: float = 1.60
    min_delta_mg_below_ms: float = 2.0
    min_delta_mg_above_wd: float = 1.2
    # SED refinement bounds (applied as scoring & optional filtering when fit_sed=True)
    expected_teff_range_k: tuple[float, float] = (3800.0, 8500.0)
    expected_radius_range_rsun: tuple[float, float] = (0.05, 0.45)
    max_sed_reduced_chi2: float = 15.0
    halo_vtan_flag_km_s: float = 180.0
    rel_error_floor: float = 0.03


@dataclass(frozen=True, slots=True)
class BlackDwarfConfig:
    """Selection thresholds for Gaia ultra-cool degenerate / Black Dwarf candidates.

    Standard white dwarfs have cooled only to T_eff ~ 3000-4000 K (M_G ~ 16-17) over
    the ~13.8 Gyr age of the universe. Candidates below the cooling floor or with
    extreme faintness, high reduced proper motion, and compact degenerate radii
    (R <= 0.04 R_sun, ruling out ~0.1 R_sun brown dwarfs) are prioritized.
    """

    min_parallax_mas: float = 2.0
    min_parallax_over_error: float = 5.0
    max_ruwe: float = 2.0
    min_abs_g_mag: float = 15.2
    min_delta_mg_below_ms: float = 2.0
    cooling_floor_teff_k: float = 3200.0
    max_degenerate_radius_rsun: float = 0.04
    min_reduced_pm_g: float = 16.0
    rel_error_floor: float = 0.04


@dataclass(frozen=True, slots=True)
class CatwiseBlackDwarfConfig:
    """Selection thresholds for optical-dropout, high-PM cold CatWISE2020 candidates."""

    min_total_pm_arcsec_yr: float = 0.15
    min_pm_snr: float = 5.0
    min_w2_snr: float = 5.0
    min_w1_minus_w2: float = 0.8
    allow_w1_dropout: bool = True
    require_clean_cc_flags: bool = True
    gaia_match_radius_arcsec: float = 5.0


def _bp_rp_excess_is_anomalous(bp_rp: float | None, excess: float | None) -> bool:
    """Return True if Gaia phot_bp_rp_excess_factor exceeds the Riello+2021 clean envelope."""
    if excess is None or not math.isfinite(excess):
        return False
    color = 0.0 if (bp_rp is None or not math.isfinite(bp_rp)) else max(float(bp_rp), 0.0)
    upper = 1.30 + 0.06 * (color**2)
    return float(excess) > upper or float(excess) < 1.0


def build_gaia_blue_dwarf_adql(
    *,
    release: str = "gaiadr3",
    include_allwise: bool = True,
    include_2mass: bool = False,
    limit: int | None = 500,
    min_parallax_mas: float = 5.0,
    max_parallax_mas: float | None = None,
    min_parallax_over_error: float = 10.0,
    max_ruwe: float = 1.4,
    min_bp_rp: float = 0.25,
    max_bp_rp: float = 1.60,
    min_abs_g_mag: float = 6.2,
    max_abs_g_mag: float = 12.2,
    extra_where: Sequence[str] = (),
) -> str:
    """Build an archive-wide ADQL query targeting the Blue Dwarf HR-diagram gap.

    Queries stars with high-SNR parallaxes in the subluminous region between the
    main sequence and white dwarf sequence, optionally pre-joined with AllWISE and 2MASS.
    """
    validate_limit(limit)
    allowed = ALLWISE_XMATCH_RELEASES if include_allwise else SUPPORTED_GAIA_RELEASES
    if release not in allowed:
        raise ValueError(f"Unsupported release {release!r} for include_allwise={include_allwise}")
    if include_2mass and release != "gaiadr3":
        raise ValueError("include_2mass is only supported for release='gaiadr3'")

    top_clause = f"TOP {limit} " if limit is not None else ""
    mg_expr = "(g.phot_g_mean_mag + 5.0 * LOG10(g.parallax) - 10.0)"

    where_clauses = [
        f"g.parallax >= {float(min_parallax_mas)}",
        f"g.parallax_over_error >= {float(min_parallax_over_error)}",
        f"g.ruwe <= {float(max_ruwe)}",
        "g.phot_g_mean_mag IS NOT NULL",
        f"g.bp_rp BETWEEN {float(min_bp_rp)} AND {float(max_bp_rp)}",
        f"{mg_expr} BETWEEN {float(min_abs_g_mag)} AND {float(max_abs_g_mag)}",
        # Exclude the bulk main sequence using a conservative linear lower envelope
        f"{mg_expr} >= (3.8 * g.bp_rp + 4.3)",
        # Exclude the bulk white dwarf cooling track using an upper envelope
        f"{mg_expr} <= (2.9 * g.bp_rp + 10.8)",
    ]
    if max_parallax_mas is not None:
        where_clauses.append(f"g.parallax < {float(max_parallax_mas)}")

    if include_allwise:
        select_exprs = (
            GAIA_TMASS_ALLWISE_SELECT_EXPRESSIONS
            if include_2mass
            else GAIA_ALLWISE_SELECT_EXPRESSIONS
        )
        select_cols = ",\n    ".join(select_exprs)
        where_clauses.append("xm.angular_distance <= 2.0")
        where_clauses.extend(extra_where)
        where_sql = "\n    AND ".join(where_clauses)
        tmass_join_sql = (
            f"\nLEFT OUTER JOIN {release}.tmass_psc_xsc_best_neighbour AS txm"
            "\n    ON g.source_id = txm.source_id"
            "\nLEFT OUTER JOIN gaiadr1.tmass_original_valid AS t"
            "\n    ON txm.original_ext_source_id = t.designation"
            if include_2mass
            else ""
        )
        return (
            f"SELECT {top_clause}\n"
            f"    {select_cols}\n"
            f"FROM {release}.gaia_source AS g\n"
            f"INNER JOIN {release}.allwise_best_neighbour AS xm\n"
            f"    ON g.source_id = xm.source_id\n"
            f"INNER JOIN gaiadr1.allwise_original_valid AS w\n"
            f"    ON xm.allwise_oid = w.allwise_oid"
            f"{tmass_join_sql}\n"
            f"WHERE\n"
            f"    {where_sql}"
        )

    select_cols = ",\n    ".join(f"g.{c}" for c in CORE_GAIA_COLUMNS)
    where_clauses.extend(extra_where)
    where_sql = "\n    AND ".join(where_clauses)
    return (
        f"SELECT {top_clause}\n"
        f"    {select_cols}\n"
        f"FROM {release}.gaia_source AS g\n"
        f"WHERE\n"
        f"    {where_sql}"
    )


def build_gaia_black_dwarf_adql(
    *,
    release: str = "gaiadr3",
    include_allwise: bool = False,
    include_2mass: bool = False,
    left_join_ir: bool = False,
    limit: int | None = 500,
    min_parallax_mas: float = 10.0,
    max_parallax_mas: float | None = None,
    min_parallax_over_error: float = 5.0,
    max_ruwe: float = 2.0,
    min_abs_g_mag: float = 15.2,
    max_bp_rp: float = 3.0,
    extra_where: Sequence[str] = (),
) -> str:
    """Build an archive-wide ADQL query targeting ultra-cool faint degenerates in Gaia."""
    validate_limit(limit)
    allowed = ALLWISE_XMATCH_RELEASES if include_allwise else SUPPORTED_GAIA_RELEASES
    if release not in allowed:
        raise ValueError(f"Unsupported release {release!r} for include_allwise={include_allwise}")
    if include_2mass and release != "gaiadr3":
        raise ValueError("include_2mass is only supported for release='gaiadr3'")

    top_clause = f"TOP {limit} " if limit is not None else ""
    mg_expr = "(g.phot_g_mean_mag + 5.0 * LOG10(g.parallax) - 10.0)"

    where_clauses = [
        f"g.parallax >= {float(min_parallax_mas)}",
        f"g.parallax_over_error >= {float(min_parallax_over_error)}",
        f"g.ruwe <= {float(max_ruwe)}",
        "g.phot_g_mean_mag IS NOT NULL",
        "g.bp_rp IS NOT NULL",
        f"g.bp_rp <= {float(max_bp_rp)}",
        f"{mg_expr} >= {float(min_abs_g_mag)}",
        # Stay well below the ultra-cool M-dwarf main sequence
        f"{mg_expr} >= (3.1 * g.bp_rp + 7.5)",
    ]
    if max_parallax_mas is not None:
        where_clauses.append(f"g.parallax < {float(max_parallax_mas)}")

    if include_allwise:
        select_exprs = (
            GAIA_TMASS_ALLWISE_SELECT_EXPRESSIONS
            if include_2mass
            else GAIA_ALLWISE_SELECT_EXPRESSIONS
        )
        select_cols = ",\n    ".join(select_exprs)
        join_kw = "LEFT OUTER JOIN" if left_join_ir else "INNER JOIN"
        if not left_join_ir:
            where_clauses.append("xm.angular_distance <= 3.0")
        where_clauses.extend(extra_where)
        where_sql = "\n    AND ".join(where_clauses)
        tmass_join_sql = (
            f"\nLEFT OUTER JOIN {release}.tmass_psc_xsc_best_neighbour AS txm"
            "\n    ON g.source_id = txm.source_id"
            "\nLEFT OUTER JOIN gaiadr1.tmass_original_valid AS t"
            "\n    ON txm.original_ext_source_id = t.designation"
            if include_2mass
            else ""
        )
        return (
            f"SELECT {top_clause}\n"
            f"    {select_cols}\n"
            f"FROM {release}.gaia_source AS g\n"
            f"{join_kw} {release}.allwise_best_neighbour AS xm\n"
            f"    ON g.source_id = xm.source_id\n"
            f"{join_kw} gaiadr1.allwise_original_valid AS w\n"
            f"    ON xm.allwise_oid = w.allwise_oid"
            f"{tmass_join_sql}\n"
            f"WHERE\n"
            f"    {where_sql}"
        )

    select_cols = ",\n    ".join(f"g.{c}" for c in CORE_GAIA_COLUMNS)
    where_clauses.extend(extra_where)
    where_sql = "\n    AND ".join(where_clauses)
    return (
        f"SELECT {top_clause}\n"
        f"    {select_cols}\n"
        f"FROM {release}.gaia_source AS g\n"
        f"WHERE\n"
        f"    {where_sql}"
    )


def _attach_sed_fits(
    df: pl.DataFrame,
    *,
    teff_bounds: tuple[float, float],
    rel_error_floor: float,
) -> pl.DataFrame:
    """Fit a single blackbody SED to every row of `df` and append fit summary columns."""
    n = df.height
    if n == 0:
        return df.with_columns(
            [
                pl.Series("sed_n_bands", [], dtype=pl.Int64),
                pl.Series("sed_teff_k", [], dtype=pl.Float64),
                pl.Series("sed_teff_err_k", [], dtype=pl.Float64),
                pl.Series("sed_radius_rsun", [], dtype=pl.Float64),
                pl.Series("sed_luminosity_lsun", [], dtype=pl.Float64),
                pl.Series("sed_reduced_chi2", [], dtype=pl.Float64),
            ]
        )

    n_bands_col: list[int] = []
    teff_col: list[float | None] = []
    teff_err_col: list[float | None] = []
    radius_col: list[float | None] = []
    lum_col: list[float | None] = []
    rchi2_col: list[float | None] = []

    for row in df.iter_rows(named=True):
        sed = Sed.from_mapping(row, rel_error_floor=rel_error_floor)
        n_bands_col.append(sed.n_bands)
        if sed.n_bands < 2:
            teff_col.append(None)
            teff_err_col.append(None)
            radius_col.append(None)
            lum_col.append(None)
            rchi2_col.append(None)
            continue

        try:
            fit = fit_single_blackbody(sed, teff_bounds=teff_bounds)
            teff_col.append(fit.teff_k)
            teff_err_col.append(fit.teff_err_k)
            radius_col.append(fit.radius_rsun)
            lum_col.append(fit.luminosity_lsun)
            rchi2_col.append(fit.reduced_chi2)
        except Exception:
            teff_col.append(None)
            teff_err_col.append(None)
            radius_col.append(None)
            lum_col.append(None)
            rchi2_col.append(None)

    return df.with_columns(
        [
            pl.Series("sed_n_bands", n_bands_col, dtype=pl.Int64),
            pl.Series("sed_teff_k", teff_col, dtype=pl.Float64),
            pl.Series("sed_teff_err_k", teff_err_col, dtype=pl.Float64),
            pl.Series("sed_radius_rsun", radius_col, dtype=pl.Float64),
            pl.Series("sed_luminosity_lsun", lum_col, dtype=pl.Float64),
            pl.Series("sed_reduced_chi2", rchi2_col, dtype=pl.Float64),
        ]
    )


def select_blue_dwarf_candidates(
    df: pl.DataFrame,
    *,
    config: BlueDwarfConfig | None = None,
    fit_sed: bool = True,
) -> pl.DataFrame:
    """Filter and score Blue Dwarf candidates from a Gaia (or Gaia x WISE) DataFrame.

    Returns a Polars DataFrame sorted by descending `blue_dwarf_score`, annotated with
    HR-diagram offsets, optional single-blackbody SED parameters (`sed_teff_k`,
    `sed_radius_rsun`, `sed_reduced_chi2`), and `contaminant_flags`.
    """
    cfg = config or BlueDwarfConfig()
    featured = compute_hr_features(df)

    cond = (
        (pl.col("parallax") >= cfg.min_parallax_mas)
        & pl.col("abs_g_mag").is_not_null()
        & pl.col("bp_rp").is_not_null()
        & (pl.col("bp_rp") >= cfg.min_bp_rp)
        & (pl.col("bp_rp") <= cfg.max_bp_rp)
        & (pl.col("delta_mg_below_ms") >= cfg.min_delta_mg_below_ms)
        & (pl.col("delta_mg_above_wd") >= cfg.min_delta_mg_above_wd)
    )
    if "parallax_over_error" in featured.columns:
        cond = cond & (pl.col("parallax_over_error") >= cfg.min_parallax_over_error)
    if "ruwe" in featured.columns:
        cond = cond & (pl.col("ruwe").is_null() | (pl.col("ruwe") <= cfg.max_ruwe))

    candidates = featured.filter(cond)

    if fit_sed:
        candidates = _attach_sed_fits(
            candidates,
            teff_bounds=(1500.0, 40000.0),
            rel_error_floor=cfg.rel_error_floor,
        )

    if candidates.is_empty():
        return candidates.with_columns(
            [
                pl.Series("blue_dwarf_score", [], dtype=pl.Float64),
                pl.Series("contaminant_flags", [], dtype=pl.Utf8),
            ]
        )

    scores: list[float] = []
    flags_list: list[str] = []

    t_lo, t_hi = cfg.expected_teff_range_k
    r_lo, r_hi = cfg.expected_radius_range_rsun

    for row in candidates.iter_rows(named=True):
        flags: list[str] = []

        # 1. HR-gap centrality score: reward deep separation from both MS and WD tracks
        d_ms = float(row["delta_mg_below_ms"])
        d_wd = float(row["delta_mg_above_wd"])
        gap_depth = min(d_ms / 4.0, 1.0) * min(d_wd / 3.0, 1.0)
        score = 0.50 * gap_depth

        # Color preference for theoretical ~4500-6500 K blue dwarfs (BP-RP ~ 0.5-1.2)
        bp_rp = float(row["bp_rp"])
        color_closeness = math.exp(-0.5 * ((bp_rp - 0.85) / 0.40) ** 2)
        score += 0.15 * color_closeness

        # Flag potential kinematic halo subdwarfs
        v_tan = row.get("v_tan_km_s")
        if v_tan is not None and math.isfinite(v_tan) and v_tan >= cfg.halo_vtan_flag_km_s:
            flags.append("high_vtan_halo_subdwarf")
            score -= 0.10

        # Flag marginal WD boundary proximity
        if d_wd < 1.8:
            flags.append("near_wd_sequence")

        # Flag elevated RUWE if near threshold
        ruwe = row.get("ruwe")
        if ruwe is not None and math.isfinite(ruwe) and ruwe > 1.25:
            flags.append("elevated_ruwe")
            score -= 0.05

        # Flag photometric blend / noisy BP-RP or multi-peak IPD image
        if _bp_rp_excess_is_anomalous(bp_rp, row.get("phot_bp_rp_excess_factor")):
            flags.append("bp_rp_excess_blend_or_noise")
            score -= 0.15
        ipd_mp = row.get("ipd_frac_multi_peak")
        if ipd_mp is not None and math.isfinite(ipd_mp) and ipd_mp > 2.0:
            flags.append("ipd_multi_peak_blend")
            score -= 0.15

        # 2. SED blackbody confirmation (single warm/hot compact photosphere)
        if fit_sed:
            teff = row.get("sed_teff_k")
            radius = row.get("sed_radius_rsun")
            rchi2 = row.get("sed_reduced_chi2")
            n_bands = row.get("sed_n_bands") or 0

            if teff is not None and math.isfinite(teff):
                if t_lo <= teff <= t_hi:
                    score += 0.15
                else:
                    flags.append("sed_teff_outside_blue_dwarf_range")
                    score -= 0.10

            if radius is not None and math.isfinite(radius):
                if r_lo <= radius <= r_hi:
                    score += 0.15
                elif radius < r_lo:
                    flags.append("sed_radius_wd_like")
                    score -= 0.15
                else:
                    flags.append("sed_radius_ms_like")
                    score -= 0.10

            if rchi2 is not None and math.isfinite(rchi2) and n_bands >= 3:
                if rchi2 <= cfg.max_sed_reduced_chi2:
                    score += 0.05
                else:
                    flags.append("poor_single_bb_fit_possible_binary")
                    score -= 0.20

        scores.append(float(np.clip(score, 0.0, 1.0)))
        flags_list.append(",".join(flags) if flags else "clean")

    return (
        candidates.with_columns(
            [
                pl.Series("blue_dwarf_score", scores, dtype=pl.Float64),
                pl.Series("contaminant_flags", flags_list, dtype=pl.Utf8),
            ]
        )
        .sort("blue_dwarf_score", descending=True)
    )


def select_black_dwarf_candidates(
    df: pl.DataFrame,
    *,
    config: BlackDwarfConfig | None = None,
    fit_sed: bool = True,
) -> pl.DataFrame:
    """Filter and score ultra-cool degenerate / Black Dwarf candidates from Gaia data.

    Targets stars at or below the ~13.8 Gyr white-dwarf cooling limit (very high M_G,
    well below the M/L main sequence, high reduced proper motion, and compact degenerate
    SED radius R <= 0.04 R_sun).
    """
    cfg = config or BlackDwarfConfig()
    featured = compute_hr_features(df)

    cond = (
        (pl.col("parallax") >= cfg.min_parallax_mas)
        & pl.col("abs_g_mag").is_not_null()
        & (pl.col("abs_g_mag") >= cfg.min_abs_g_mag)
        & pl.col("delta_mg_below_ms").is_not_null()
        & (pl.col("delta_mg_below_ms") >= cfg.min_delta_mg_below_ms)
    )
    if "parallax_over_error" in featured.columns:
        cond = cond & (pl.col("parallax_over_error") >= cfg.min_parallax_over_error)
    if "ruwe" in featured.columns:
        cond = cond & (pl.col("ruwe").is_null() | (pl.col("ruwe") <= cfg.max_ruwe))

    candidates = featured.filter(cond)

    if fit_sed:
        candidates = _attach_sed_fits(
            candidates,
            teff_bounds=(200.0, 15000.0),
            rel_error_floor=cfg.rel_error_floor,
        )

    if candidates.is_empty():
        return candidates.with_columns(
            [
                pl.Series("black_dwarf_score", [], dtype=pl.Float64),
                pl.Series("contaminant_flags", [], dtype=pl.Utf8),
            ]
        )

    scores: list[float] = []
    flags_list: list[str] = []

    for row in candidates.iter_rows(named=True):
        flags: list[str] = []
        abs_mg = float(row["abs_g_mag"])
        d_ms = float(row["delta_mg_below_ms"])
        rpm_g = row.get("reduced_pm_g")

        # 1. Extreme faintness score: ramps sharply past M_G = 16.5-18.5
        faint_score = np.clip((abs_mg - cfg.min_abs_g_mag) / 3.5, 0.0, 1.0)
        # Separation from bottom of main sequence
        ms_sep_score = np.clip((d_ms - cfg.min_delta_mg_below_ms) / 3.0, 0.0, 1.0)
        score = 0.40 * faint_score + 0.15 * ms_sep_score

        if rpm_g is not None and math.isfinite(rpm_g):
            if rpm_g >= cfg.min_reduced_pm_g:
                score += 0.10 * float(np.clip((rpm_g - cfg.min_reduced_pm_g) / 5.0, 0.2, 1.0))
            else:
                flags.append("low_reduced_proper_motion")

        # Flag faint BP/RP excess noise (catches ultra-faint L/T brown dwarfs with noisy BP)
        if _bp_rp_excess_is_anomalous(row.get("bp_rp"), row.get("phot_bp_rp_excess_factor")):
            flags.append("bp_rp_excess_faint_noise_or_blend")
            score -= 0.20
        ipd_mp = row.get("ipd_frac_multi_peak")
        if ipd_mp is not None and math.isfinite(ipd_mp) and ipd_mp > 2.0:
            flags.append("ipd_multi_peak_blend")
            score -= 0.15

        if fit_sed:
            teff = row.get("sed_teff_k")
            radius = row.get("sed_radius_rsun")

            if teff is not None and math.isfinite(teff):
                if teff <= cfg.cooling_floor_teff_k:
                    cold_bonus = float(
                        np.clip((cfg.cooling_floor_teff_k - teff) / 1800.0, 0.2, 1.0)
                    )
                    score += 0.25 * cold_bonus
                else:
                    flags.append("above_cosmic_cooling_floor")
                    score -= 0.10

            if radius is not None and math.isfinite(radius):
                if radius <= cfg.max_degenerate_radius_rsun:
                    score += 0.15
                else:
                    flags.append("non_degenerate_radius_possible_brown_dwarf")
                    score -= 0.25

        scores.append(float(np.clip(score, 0.0, 1.0)))
        flags_list.append(",".join(flags) if flags else "clean")

    return (
        candidates.with_columns(
            [
                pl.Series("black_dwarf_score", scores, dtype=pl.Float64),
                pl.Series("contaminant_flags", flags_list, dtype=pl.Utf8),
            ]
        )
        .sort("black_dwarf_score", descending=True)
    )


def select_catwise_black_dwarf_candidates(
    catwise_df: pl.DataFrame,
    *,
    gaia_df: pl.DataFrame | None = None,
    config: CatwiseBlackDwarfConfig | None = None,
) -> pl.DataFrame:
    """Filter cold, high-proper-motion CatWISE2020 sources for optical-dropout Black Dwarfs.

    Optionally cross-matches against a Gaia DataFrame to flag whether each infrared
    mover lacks a Gaia optical counterpart (`has_gaia_counterpart == False`).
    """
    cfg = config or CatwiseBlackDwarfConfig()

    required = {"ra", "dec", "w2mpro", "w2snr", "pmra", "pmdec"}
    missing = required - set(catwise_df.columns)
    if missing:
        raise ValueError(f"Missing required CatWISE columns: {sorted(missing)}")

    if catwise_df.is_empty():
        return catwise_df.with_columns(
            [
                pl.Series("pm_total_arcsec_yr", [], dtype=pl.Float64),
                pl.Series("pm_snr", [], dtype=pl.Float64),
                pl.Series("w1_minus_w2", [], dtype=pl.Float64),
                pl.Series("has_gaia_counterpart", [], dtype=pl.Boolean),
                pl.Series("black_dwarf_ir_score", [], dtype=pl.Float64),
            ]
        )

    pmra = pl.col("pmra").cast(pl.Float64)
    pmdec = pl.col("pmdec").cast(pl.Float64)
    pm_tot = (pmra.pow(2) + pmdec.pow(2)).sqrt()

    has_pm_err = "sigpmra" in catwise_df.columns and "sigpmdec" in catwise_df.columns
    if has_pm_err:
        sig_ra = pl.col("sigpmra").cast(pl.Float64)
        sig_dec = pl.col("sigpmdec").cast(pl.Float64)
        pm_err = ((pmra * sig_ra).pow(2) + (pmdec * sig_dec).pow(2)).sqrt() / pm_tot
        pm_snr_expr = pl.when((pm_tot > 0.0) & (pm_err > 0.0)).then(pm_tot / pm_err).otherwise(None)
    else:
        pm_snr_expr = pl.lit(None, dtype=pl.Float64)

    w1_minus_w2_expr = (
        (pl.col("w1mpro").cast(pl.Float64) - pl.col("w2mpro").cast(pl.Float64))
        if "w1mpro" in catwise_df.columns
        else pl.lit(None, dtype=pl.Float64)
    )

    enriched = catwise_df.with_columns(
        [
            pm_tot.alias("pm_total_arcsec_yr"),
            pm_snr_expr.alias("pm_snr"),
            w1_minus_w2_expr.alias("w1_minus_w2"),
        ]
    )

    color_cond = pl.col("w1_minus_w2") >= cfg.min_w1_minus_w2
    if cfg.allow_w1_dropout:
        color_cond = color_cond | pl.col("w1_minus_w2").is_null()

    cond = (
        (pl.col("pm_total_arcsec_yr") >= cfg.min_total_pm_arcsec_yr)
        & (pl.col("w2snr") >= cfg.min_w2_snr)
        & color_cond
    )
    if has_pm_err:
        cond = cond & (pl.col("pm_snr") >= cfg.min_pm_snr)
    if cfg.require_clean_cc_flags and "cc_flags" in enriched.columns:
        cond = cond & (pl.col("cc_flags").str.strip_chars() == "0000")

    candidates = enriched.filter(cond)
    if candidates.is_empty():
        return candidates.with_columns(
            [
                pl.Series("has_gaia_counterpart", [], dtype=pl.Boolean),
                pl.Series("black_dwarf_ir_score", [], dtype=pl.Float64),
            ]
        )

    # Check for optical counterparts in Gaia if provided
    if gaia_df is not None and not gaia_df.is_empty():
        idx_df = candidates.with_row_index("_cw_idx")
        matched = crossmatch_sky(
            idx_df,
            gaia_df,
            max_sep_arcsec=cfg.gaia_match_radius_arcsec,
            right_prefix="gaia_",
        )
        matched_indices = set(matched["_cw_idx"].to_list())
        has_gaia = [i in matched_indices for i in range(candidates.height)]
    else:
        has_gaia = [False] * candidates.height

    scores: list[float] = []
    for i, row in enumerate(candidates.iter_rows(named=True)):
        pm_val = float(row["pm_total_arcsec_yr"])
        color = row.get("w1_minus_w2")
        pm_ratio = max(pm_val / cfg.min_total_pm_arcsec_yr, 1.0)
        pm_score = float(np.clip(math.log10(pm_ratio), 0.0, 1.0))
        if color is None or not math.isfinite(color):
            # W1 dropout (undetected at 3.4 um, strong at 4.6 um) -> very cold!
            color_score = 1.0
        else:
            color_score = float(np.clip((float(color) - cfg.min_w1_minus_w2) / 2.2, 0.0, 1.0))

        dropout_bonus = 0.25 if not has_gaia[i] else 0.0
        score = 0.35 * pm_score + 0.40 * color_score + dropout_bonus
        scores.append(float(np.clip(score, 0.0, 1.0)))

    return (
        candidates.with_columns(
            [
                pl.Series("has_gaia_counterpart", has_gaia, dtype=pl.Boolean),
                pl.Series("black_dwarf_ir_score", scores, dtype=pl.Float64),
            ]
        )
        .sort("black_dwarf_ir_score", descending=True)
    )
