"""Dyson Swarm / Kardashev Type II mid-infrared waste-heat excess pipeline.

Implements a Hephaistos-style (Suazo et al. 2024; Contardo & Hogg 2024) Gaia x AllWISE
candidate selection pipeline:
1. Server-side ADQL pre-selection for astrometrically clean, point-source, mid-IR excess stars.
2. WISE color and HR-diagram feature computation.
3. Single- vs. two-component (star + waste-heat blackbody) SED fitting to estimate
   waste-heat temperature T_ir, Dyson covering fraction gamma, W3/W4 excess sigma, and delta-BIC.
4. Contaminant flagging for giants/AGB dust shells, pre-MS/YSO disks, hot OB/Be stars,
   WISE confusion/extended sources, and variable AGN/Mira interlopers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from bluedwarf.catalogs.gaia import (
    ALLWISE_XMATCH_RELEASES,
    GAIA_ALLWISE_SELECT_EXPRESSIONS,
    validate_limit,
)
from bluedwarf.pipelines.hr_loci import compute_hr_features
from bluedwarf.sed.blackbody import (
    fit_single_blackbody,
    fit_two_component_blackbody,
    ir_excess_significance,
)
from bluedwarf.sed.photometry import Sed


@dataclass(frozen=True, slots=True)
class DysonSwarmConfig:
    """Selection and vetting thresholds for Dyson Swarm / K-II mid-IR excess candidates."""

    min_parallax_mas: float = 1.0
    min_parallax_over_error: float = 10.0
    max_ruwe: float = 1.4
    # Mid-IR excess color pre-filter (Vega mags)
    min_w1_minus_w3: float = 0.5
    min_w1_minus_w4: float = 1.0
    require_clean_cc_flags: bool = True
    max_ext_flag: int = 0
    max_allwise_neighbours: int = 1
    # Two-component blackbody Dyson waste-heat regime (Suazo et al. 2024: 100-700 K)
    waste_heat_teff_range_k: tuple[float, float] = (100.0, 700.0)
    min_gamma_dyson: float = 0.005
    max_gamma_dyson: float = 0.90
    min_delta_bic: float = 10.0
    min_ir_excess_sigma: float = 3.0
    max_two_comp_reduced_chi2: float = 15.0
    # Photometric calibration error floor for SED fitting
    rel_error_floor: float = 0.03


def build_gaia_dyson_adql(
    *,
    release: str = "gaiadr3",
    limit: int | None = 500,
    min_parallax_mas: float = 5.0,
    min_parallax_over_error: float = 10.0,
    max_ruwe: float = 1.4,
    max_angular_distance_arcsec: float = 2.0,
    min_w1_minus_w3: float = 0.6,
    require_w4: bool = False,
    clean_cc_flags: bool = True,
    max_ext_flag: int = 0,
    ph_qual_like: str = "AAA%",
    exclude_giants: bool = True,
    extra_where: Sequence[str] = (),
) -> str:
    """Build an archive-wide Gaia x AllWISE ADQL query for mid-IR excess Dyson candidates.

    Filters on Gaia astrometric quality, 1-to-1 AllWISE matching, clean WISE quality/confusion
    flags, point-source morphology, and significant W1 - W3 mid-IR color excess.
    """
    validate_limit(limit)
    if release not in ALLWISE_XMATCH_RELEASES:
        choices = ", ".join(ALLWISE_XMATCH_RELEASES)
        raise ValueError(f"Unsupported Gaia x AllWISE release {release!r}. Expected: {choices}")

    top_clause = f"TOP {limit} " if limit is not None else ""
    select_cols = ",\n    ".join(GAIA_ALLWISE_SELECT_EXPRESSIONS)
    mg_expr = "(g.phot_g_mean_mag + 5.0 * LOG10(g.parallax) - 10.0)"

    where_clauses = [
        f"g.parallax >= {float(min_parallax_mas)}",
        f"g.parallax_over_error >= {float(min_parallax_over_error)}",
        f"g.ruwe <= {float(max_ruwe)}",
        "g.phot_g_mean_mag IS NOT NULL",
        "g.bp_rp IS NOT NULL",
        f"xm.angular_distance <= {float(max_angular_distance_arcsec)}",
        "xm.number_of_neighbours = 1",
        "xm.number_of_mates = 0",
        "w.w1mpro IS NOT NULL",
        "w.w1mpro_error IS NOT NULL",
        "w.w2mpro IS NOT NULL",
        "w.w2mpro_error IS NOT NULL",
        "w.w3mpro IS NOT NULL",
        "w.w3mpro_error IS NOT NULL",
        f"(w.w1mpro - w.w3mpro) >= {float(min_w1_minus_w3)}",
    ]
    if require_w4:
        where_clauses.append("w.w4mpro IS NOT NULL")
        where_clauses.append("w.w4mpro_error IS NOT NULL")
    if clean_cc_flags:
        where_clauses.append("w.cc_flags = '0000'")
    if max_ext_flag is not None:
        where_clauses.append(f"w.ext_flag <= {int(max_ext_flag)}")
    if ph_qual_like:
        if "'" in ph_qual_like or ";" in ph_qual_like:
            raise ValueError(f"Invalid SQL LIKE pattern: {ph_qual_like!r}")
        where_clauses.append(f"w.ph_qual LIKE '{ph_qual_like}'")
    if exclude_giants:
        # Exclude luminous evolved giants / AGB stars with dust-driven mass loss
        where_clauses.append(f"{mg_expr} >= 2.5")

    where_clauses.extend(extra_where)
    where_sql = "\n    AND ".join(where_clauses)

    return (
        f"SELECT {top_clause}\n"
        f"    {select_cols}\n"
        f"FROM {release}.gaia_source AS g\n"
        f"INNER JOIN {release}.allwise_best_neighbour AS xm\n"
        f"    ON g.source_id = xm.source_id\n"
        f"INNER JOIN gaiadr1.allwise_original_valid AS w\n"
        f"    ON xm.allwise_oid = w.allwise_oid\n"
        f"WHERE\n"
        f"    {where_sql}"
    )


def compute_wise_colors(df: pl.DataFrame) -> pl.DataFrame:
    """Add WISE mid-infrared color columns (`w1_minus_w2`, `w1_minus_w3`, etc.)."""
    w1 = pl.col("w1mpro").cast(pl.Float64) if "w1mpro" in df.columns else pl.lit(None, pl.Float64)
    w2 = pl.col("w2mpro").cast(pl.Float64) if "w2mpro" in df.columns else pl.lit(None, pl.Float64)
    w3 = pl.col("w3mpro").cast(pl.Float64) if "w3mpro" in df.columns else pl.lit(None, pl.Float64)
    w4 = pl.col("w4mpro").cast(pl.Float64) if "w4mpro" in df.columns else pl.lit(None, pl.Float64)

    return df.with_columns(
        [
            (w1 - w2).alias("w1_minus_w2"),
            (w1 - w3).alias("w1_minus_w3"),
            (w2 - w3).alias("w2_minus_w3"),
            (w1 - w4).alias("w1_minus_w4"),
            (w3 - w4).alias("w3_minus_w4"),
        ]
    )


def _has_high_wise_variability(var_flag: object) -> bool:
    """Return True if a 4-char WISE var_flag string indicates strong variability (>= 7)."""
    if not isinstance(var_flag, str):
        return False
    for ch in var_flag.strip():
        if ch.isdigit() and int(ch) >= 7:
            return True
    return False


def _attach_dyson_sed_fits(
    df: pl.DataFrame,
    *,
    rel_error_floor: float,
) -> pl.DataFrame:
    """Run single- and two-component blackbody SED fits for Dyson excess modeling."""
    if df.is_empty():
        return df.with_columns(
            [
                pl.Series("sed_n_bands", [], dtype=pl.Int64),
                pl.Series("single_teff_k", [], dtype=pl.Float64),
                pl.Series("single_reduced_chi2", [], dtype=pl.Float64),
                pl.Series("w3_excess_sigma", [], dtype=pl.Float64),
                pl.Series("w4_excess_sigma", [], dtype=pl.Float64),
                pl.Series("dyson_star_teff_k", [], dtype=pl.Float64),
                pl.Series("dyson_star_radius_rsun", [], dtype=pl.Float64),
                pl.Series("dyson_ir_teff_k", [], dtype=pl.Float64),
                pl.Series("dyson_gamma", [], dtype=pl.Float64),
                pl.Series("dyson_delta_bic", [], dtype=pl.Float64),
                pl.Series("two_comp_reduced_chi2", [], dtype=pl.Float64),
            ]
        )

    cols: dict[str, list[float | int | None]] = {
        "sed_n_bands": [],
        "single_teff_k": [],
        "single_reduced_chi2": [],
        "w3_excess_sigma": [],
        "w4_excess_sigma": [],
        "dyson_star_teff_k": [],
        "dyson_star_radius_rsun": [],
        "dyson_ir_teff_k": [],
        "dyson_gamma": [],
        "dyson_delta_bic": [],
        "two_comp_reduced_chi2": [],
    }

    for row in df.iter_rows(named=True):
        sed = Sed.from_mapping(row, rel_error_floor=rel_error_floor)
        cols["sed_n_bands"].append(sed.n_bands)

        if sed.n_bands < 4:
            for k in cols:
                if k != "sed_n_bands":
                    cols[k].append(None)
            continue

        try:
            single = fit_single_blackbody(sed, teff_bounds=(2000.0, 45000.0))
            excess = ir_excess_significance(single, bands=("W3", "W4"))
            two = fit_two_component_blackbody(
                sed,
                star_teff_bounds=(2000.0, 45000.0),
                ir_teff_bounds=(50.0, 1500.0),
                single_fit=single,
            )
            cols["single_teff_k"].append(single.teff_k)
            cols["single_reduced_chi2"].append(single.reduced_chi2)
            cols["w3_excess_sigma"].append(excess.get("W3"))
            cols["w4_excess_sigma"].append(excess.get("W4"))
            cols["dyson_star_teff_k"].append(two.star_teff_k)
            cols["dyson_star_radius_rsun"].append(two.star_radius_rsun)
            cols["dyson_ir_teff_k"].append(two.ir_teff_k)
            cols["dyson_gamma"].append(two.gamma_dyson)
            cols["dyson_delta_bic"].append(two.delta_bic)
            cols["two_comp_reduced_chi2"].append(two.reduced_chi2)
        except Exception:
            for k in cols:
                if k != "sed_n_bands":
                    cols[k].append(None)

    return df.with_columns(
        [
            pl.Series("sed_n_bands", cols["sed_n_bands"], dtype=pl.Int64),
            pl.Series("single_teff_k", cols["single_teff_k"], dtype=pl.Float64),
            pl.Series("single_reduced_chi2", cols["single_reduced_chi2"], dtype=pl.Float64),
            pl.Series("w3_excess_sigma", cols["w3_excess_sigma"], dtype=pl.Float64),
            pl.Series("w4_excess_sigma", cols["w4_excess_sigma"], dtype=pl.Float64),
            pl.Series("dyson_star_teff_k", cols["dyson_star_teff_k"], dtype=pl.Float64),
            pl.Series("dyson_star_radius_rsun", cols["dyson_star_radius_rsun"], dtype=pl.Float64),
            pl.Series("dyson_ir_teff_k", cols["dyson_ir_teff_k"], dtype=pl.Float64),
            pl.Series("dyson_gamma", cols["dyson_gamma"], dtype=pl.Float64),
            pl.Series("dyson_delta_bic", cols["dyson_delta_bic"], dtype=pl.Float64),
            pl.Series("two_comp_reduced_chi2", cols["two_comp_reduced_chi2"], dtype=pl.Float64),
        ]
    )


def select_dyson_swarm_candidates(
    df: pl.DataFrame,
    *,
    config: DysonSwarmConfig | None = None,
    fit_sed: bool = True,
) -> pl.DataFrame:
    """Filter, fit, and score Dyson Swarm mid-IR waste-heat candidates in Gaia x WISE data.

    Returns a Polars DataFrame sorted by descending `dyson_score`, enriched with HR-diagram
    features, WISE colors, two-component blackbody parameters (`dyson_ir_teff_k`,
    `dyson_gamma`, `dyson_delta_bic`, `w3_excess_sigma`, `w4_excess_sigma`), and
    astrophysical `contaminant_flags`.
    """
    cfg = config or DysonSwarmConfig()
    featured = compute_wise_colors(compute_hr_features(df))

    color_excess = (pl.col("w1_minus_w3") >= cfg.min_w1_minus_w3) | (
        pl.col("w1_minus_w4") >= cfg.min_w1_minus_w4
    )

    cond = (
        (pl.col("parallax") >= cfg.min_parallax_mas)
        & pl.col("abs_g_mag").is_not_null()
        & color_excess.fill_null(False)
    )
    if "parallax_over_error" in featured.columns:
        cond = cond & (pl.col("parallax_over_error") >= cfg.min_parallax_over_error)
    if "ruwe" in featured.columns:
        cond = cond & (pl.col("ruwe").is_null() | (pl.col("ruwe") <= cfg.max_ruwe))
    if cfg.require_clean_cc_flags and "cc_flags" in featured.columns:
        cond = cond & (pl.col("cc_flags").str.strip_chars() == "0000")

    ext_col = (
        "ext_flag"
        if "ext_flag" in featured.columns
        else ("ext_flg" if "ext_flg" in featured.columns else None)
    )
    if ext_col is not None:
        cond = cond & (pl.col(ext_col).is_null() | (pl.col(ext_col) <= cfg.max_ext_flag))

    candidates = featured.filter(cond)

    if fit_sed:
        candidates = _attach_dyson_sed_fits(candidates, rel_error_floor=cfg.rel_error_floor)

    if candidates.is_empty():
        return candidates.with_columns(
            [
                pl.Series("dyson_score", [], dtype=pl.Float64),
                pl.Series("contaminant_flags", [], dtype=pl.Utf8),
            ]
        )

    scores: list[float] = []
    flags_list: list[str] = []
    t_ir_lo, t_ir_hi = cfg.waste_heat_teff_range_k

    for row in candidates.iter_rows(named=True):
        flags: list[str] = []
        score = 0.0

        # 1. Color excess baseline score
        w13 = row.get("w1_minus_w3")
        w14 = row.get("w1_minus_w4")
        color_strength = 0.0
        if w13 is not None and math.isfinite(w13):
            color_strength = max(color_strength, (float(w13) - cfg.min_w1_minus_w3) / 2.5)
        if w14 is not None and math.isfinite(w14):
            color_strength = max(color_strength, (float(w14) - cfg.min_w1_minus_w4) / 3.5)
        score += 0.20 * float(np.clip(color_strength, 0.0, 1.0))

        # 2. HR-diagram astrophysical contaminant vetting
        abs_mg = row.get("abs_g_mag")
        bp_rp = row.get("bp_rp")
        d_ms = row.get("delta_mg_below_ms")

        if (
            abs_mg is not None
            and bp_rp is not None
            and math.isfinite(abs_mg)
            and math.isfinite(bp_rp)
            and abs_mg < 2.5
            and bp_rp > 1.0
        ):
            flags.append("giant_or_agb_dust_shell")
            score -= 0.25
        elif d_ms is not None and math.isfinite(d_ms) and d_ms < -1.0:
            # Significantly brighter than the main sequence -> pre-MS / YSO disk candidate
            flags.append("above_ms_possible_yso_or_pms_disk")
            score -= 0.20

        if bp_rp is not None and math.isfinite(bp_rp) and bp_rp < 0.0:
            flags.append("hot_star_possible_be_or_circumstellar_disk")
            score -= 0.15

        # WISE blending / variability vetting
        n_nbr = row.get("allwise_n_neighbours")
        if n_nbr is not None and n_nbr > cfg.max_allwise_neighbours:
            flags.append("wise_multiple_neighbours_possible_blend")
            score -= 0.20

        var_flag = row.get("var_flag") if "var_flag" in row else row.get("var_flg")
        if _has_high_wise_variability(var_flag):
            flags.append("high_wise_variability")
            score -= 0.15

        # 3. Two-component blackbody SED scoring
        if fit_sed:
            dbic = row.get("dyson_delta_bic")
            ir_t = row.get("dyson_ir_teff_k")
            gamma = row.get("dyson_gamma")
            rchi2 = row.get("two_comp_reduced_chi2")
            w3_sig = row.get("w3_excess_sigma")
            w4_sig = row.get("w4_excess_sigma")

            sig_vals = [
                float(v) for v in (w3_sig, w4_sig) if v is not None and math.isfinite(v)
            ]
            max_sig = max(sig_vals) if sig_vals else 0.0

            if dbic is not None and math.isfinite(dbic) and dbic >= cfg.min_delta_bic:
                # Saturates smoothly around delta_BIC ~ 100
                bic_ratio = math.log10(dbic / cfg.min_delta_bic + 1.0) / 1.1
                score += 0.30 * float(np.clip(bic_ratio, 0.2, 1.0))
            else:
                flags.append("weak_ir_excess_bic")
                score -= 0.15

            if max_sig >= cfg.min_ir_excess_sigma:
                score += 0.15 * float(np.clip(max_sig / 10.0, 0.3, 1.0))
            else:
                flags.append("low_w3_w4_excess_sigma")
                score -= 0.10

            if ir_t is not None and math.isfinite(ir_t):
                if t_ir_lo <= ir_t <= t_ir_hi:
                    # Peak preference near habitable / efficient 200-500 K waste heat
                    t_pref = math.exp(-0.5 * ((math.log10(ir_t) - math.log10(320.0)) / 0.35) ** 2)
                    score += 0.20 * float(np.clip(t_pref, 0.3, 1.0))
                else:
                    flags.append("ir_temp_outside_dyson_range")
                    score -= 0.15

            if gamma is not None and math.isfinite(gamma):
                if cfg.min_gamma_dyson <= gamma <= cfg.max_gamma_dyson:
                    # Meaningful partial swarm (e.g. 1% to 50% reprocessing)
                    g_ratio = math.log10(gamma / cfg.min_gamma_dyson + 1.0) / 1.5
                    g_score = float(np.clip(g_ratio, 0.2, 1.0))
                    score += 0.10 * g_score
                else:
                    flags.append("gamma_outside_partial_swarm_range")
                    score -= 0.10

            if rchi2 is not None and math.isfinite(rchi2):
                if rchi2 <= cfg.max_two_comp_reduced_chi2:
                    score += 0.05
                else:
                    flags.append("poor_two_comp_sed_fit")
                    score -= 0.15

        scores.append(float(np.clip(score, 0.0, 1.0)))
        flags_list.append(",".join(flags) if flags else "clean")

    return (
        candidates.with_columns(
            [
                pl.Series("dyson_score", scores, dtype=pl.Float64),
                pl.Series("contaminant_flags", flags_list, dtype=pl.Utf8),
            ]
        )
        .sort("dyson_score", descending=True)
    )
