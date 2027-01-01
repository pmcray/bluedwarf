"""Dyson Swarm / Kardashev Type II mid-infrared waste-heat excess pipeline.

Implements a Hephaistos-style (Suazo et al. 2024; Contardo & Hogg 2024) Gaia x 2MASS x AllWISE
candidate selection pipeline:
1. Server-side ADQL pre-selection for astrometrically clean, point-source, mid-IR excess stars,
   supporting 10-band Gaia + 2MASS + AllWISE photometry and parallax-shell tiling.
2. WISE color, HR-diagram, and Galactic-latitude feature computation.
3. Single- vs. two-component (star + waste-heat blackbody) SED fitting to estimate
   waste-heat temperature T_ir, Dyson covering fraction gamma, W3/W4 excess sigma, and delta-BIC.
4. Contaminant flagging for giants/AGB dust shells, pre-MS/YSO disks, nearby star-forming
   regions (Taurus, Sco-Cen, Ophiuchus, Lupus, Chamaeleon, CrA), Galactic-plane crowding,
   hot OB/Be stars, WISE confusion/extended sources, Gaia IPD/BP-RP blends, and variability.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import astropy.units as u
import numpy as np
import polars as pl
from astropy.coordinates import SkyCoord

from bluedwarf.analysis.limits import SpaceDensityUpperLimit, compute_space_density_upper_limit
from bluedwarf.catalogs.gaia import (
    ALLWISE_XMATCH_RELEASES,
    GAIA_ALLWISE_SELECT_EXPRESSIONS,
    GAIA_TMASS_ALLWISE_SELECT_EXPRESSIONS,
    GaiaCatalog,
    validate_limit,
)
from bluedwarf.pipelines.dwarfs import _bp_rp_excess_is_anomalous
from bluedwarf.pipelines.hr_loci import compute_hr_features
from bluedwarf.sed.blackbody import (
    fit_single_blackbody,
    fit_two_component_blackbody,
    ir_excess_significance,
)
from bluedwarf.sed.photometry import Sed


@dataclass(frozen=True, slots=True)
class StarFormingRegion:
    """Approximate 3D sky + distance footprint of a nearby young star-forming complex."""

    name: str
    ra_deg: float
    dec_deg: float
    radius_deg: float
    dist_min_pc: float
    dist_max_pc: float


# Major nearby (< 250 pc) star-forming clouds and young OB associations where YSO/debris-disk
# mid-IR excesses strongly mimic partial Dyson swarms.
NEARBY_STAR_FORMING_REGIONS: tuple[StarFormingRegion, ...] = (
    StarFormingRegion("taurus_auriga", 68.0, 24.0, 14.0, 110.0, 185.0),
    StarFormingRegion("upper_scorpius", 243.0, -23.0, 12.0, 110.0, 185.0),
    StarFormingRegion("ophiuchus", 247.0, -24.5, 6.0, 110.0, 165.0),
    StarFormingRegion("lupus", 240.0, -39.0, 9.0, 130.0, 195.0),
    StarFormingRegion("chamaeleon", 167.0, -77.5, 7.0, 150.0, 220.0),
    StarFormingRegion("corona_australis", 285.5, -37.0, 5.0, 125.0, 180.0),
    StarFormingRegion("upper_centaurus_lupus", 225.0, -42.0, 16.0, 105.0, 185.0),
    StarFormingRegion("lower_centaurus_crux", 185.0, -58.0, 14.0, 85.0, 150.0),
    StarFormingRegion("perseus_ngc1333", 54.0, 31.5, 7.0, 220.0, 350.0),
)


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
    min_abs_gal_lat_flag_deg: float = 10.0
    # Two-component blackbody Dyson waste-heat regime (Suazo et al. 2024: 100-700 K)
    waste_heat_teff_range_k: tuple[float, float] = (100.0, 700.0)
    min_gamma_dyson: float = 0.005
    max_gamma_dyson: float = 0.90
    min_delta_bic: float = 10.0
    min_ir_excess_sigma: float = 3.0
    max_two_comp_reduced_chi2: float = 15.0
    # Photometric calibration error floor for SED fitting
    rel_error_floor: float = 0.03


@dataclass(frozen=True, slots=True)
class DysonCensusResult:
    """Output bundle from a tiled volume-limited Dyson Swarm mid-IR excess census."""

    raw_count: int
    candidates: pl.DataFrame
    clean_count: int
    upper_limit: SpaceDensityUpperLimit
    shell_counts: dict[str, int]


def match_star_forming_region(
    ra_deg: float | None,
    dec_deg: float | None,
    distance_pc: float | None,
    *,
    regions: Sequence[StarFormingRegion] = NEARBY_STAR_FORMING_REGIONS,
) -> str | None:
    """Return the name of a nearby star-forming complex containing (ra, dec, d), or None."""
    if (
        ra_deg is None
        or dec_deg is None
        or distance_pc is None
        or not (math.isfinite(ra_deg) and math.isfinite(dec_deg) and math.isfinite(distance_pc))
    ):
        return None

    ra1 = math.radians(ra_deg)
    dec1 = math.radians(dec_deg)
    for reg in regions:
        if not (reg.dist_min_pc <= distance_pc <= reg.dist_max_pc):
            continue
        ra2 = math.radians(reg.ra_deg)
        dec2 = math.radians(reg.dec_deg)
        cos_sep = math.sin(dec1) * math.sin(dec2) + math.cos(dec1) * math.cos(dec2) * math.cos(
            ra1 - ra2
        )
        sep_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_sep))))
        if sep_deg <= reg.radius_deg:
            return reg.name
    return None


def build_gaia_dyson_adql(
    *,
    release: str = "gaiadr3",
    include_2mass: bool = False,
    limit: int | None = 500,
    min_parallax_mas: float = 5.0,
    max_parallax_mas: float | None = None,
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
    """Build an archive-wide Gaia x AllWISE (x 2MASS) ADQL query for Dyson candidates."""
    validate_limit(limit)
    if release not in ALLWISE_XMATCH_RELEASES:
        choices = ", ".join(ALLWISE_XMATCH_RELEASES)
        raise ValueError(f"Unsupported Gaia x AllWISE release {release!r}. Expected: {choices}")
    if include_2mass and release != "gaiadr3":
        raise ValueError("include_2mass is only supported for release='gaiadr3'")

    top_clause = f"TOP {limit} " if limit is not None else ""
    select_exprs = (
        GAIA_TMASS_ALLWISE_SELECT_EXPRESSIONS
        if include_2mass
        else GAIA_ALLWISE_SELECT_EXPRESSIONS
    )
    select_cols = ",\n    ".join(select_exprs)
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
    if max_parallax_mas is not None:
        where_clauses.append(f"g.parallax < {float(max_parallax_mas)}")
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
        where_clauses.append(f"{mg_expr} >= 2.5")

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


def _add_galactic_coords(df: pl.DataFrame) -> pl.DataFrame:
    """Append `gal_l_deg` and `gal_b_deg` computed from ICRS `(ra, dec)`."""
    if df.is_empty() or "ra" not in df.columns or "dec" not in df.columns:
        return df.with_columns(
            [
                pl.Series("gal_l_deg", [None] * df.height, dtype=pl.Float64),
                pl.Series("gal_b_deg", [None] * df.height, dtype=pl.Float64),
            ]
        )

    ra = df["ra"].cast(pl.Float64).to_numpy()
    dec = df["dec"].cast(pl.Float64).to_numpy()
    valid = np.isfinite(ra) & np.isfinite(dec)
    gal_l = np.full(df.height, np.nan, dtype=np.float64)
    gal_b = np.full(df.height, np.nan, dtype=np.float64)
    if np.any(valid):
        sc = SkyCoord(ra=ra[valid] * u.deg, dec=dec[valid] * u.deg, frame="icrs").galactic
        gal_l[valid] = sc.l.deg
        gal_b[valid] = sc.b.deg

    return df.with_columns(
        [
            pl.Series("gal_l_deg", gal_l).fill_nan(None),
            pl.Series("gal_b_deg", gal_b).fill_nan(None),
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
    """Filter, fit, and score Dyson Swarm mid-IR waste-heat candidates in Gaia x 2MASS x WISE."""
    cfg = config or DysonSwarmConfig()
    featured = _add_galactic_coords(compute_wise_colors(compute_hr_features(df)))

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
                pl.Series("sfr_association", [], dtype=pl.Utf8),
                pl.Series("dyson_score", [], dtype=pl.Float64),
                pl.Series("contaminant_flags", [], dtype=pl.Utf8),
            ]
        )

    sfr_list: list[str | None] = []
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

        # 2. HR-diagram & environment contaminant vetting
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
            flags.append("above_ms_possible_yso_or_pms_disk")
            score -= 0.20

        if bp_rp is not None and math.isfinite(bp_rp) and bp_rp < 0.0:
            flags.append("hot_star_possible_be_or_circumstellar_disk")
            score -= 0.15

        # Nearby star-forming region association (YSO / debris disk interloper)
        sfr = match_star_forming_region(row.get("ra"), row.get("dec"), row.get("distance_pc"))
        sfr_list.append(sfr)
        if sfr is not None:
            flags.append(f"in_star_forming_region:{sfr}")
            score -= 0.20

        # Galactic-plane mid-IR cirrus / crowding flag
        gal_b = row.get("gal_b_deg")
        if gal_b is not None and math.isfinite(gal_b) and abs(gal_b) < cfg.min_abs_gal_lat_flag_deg:
            flags.append("low_galactic_latitude_crowding")
            score -= 0.15

        # Gaia photometric / IPD blend checks
        if _bp_rp_excess_is_anomalous(bp_rp, row.get("phot_bp_rp_excess_factor")):
            flags.append("bp_rp_excess_blend_or_noise")
            score -= 0.15
        ipd_mp = row.get("ipd_frac_multi_peak")
        if ipd_mp is not None and math.isfinite(ipd_mp) and ipd_mp > 2.0:
            flags.append("ipd_multi_peak_blend")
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
                    t_pref = math.exp(-0.5 * ((math.log10(ir_t) - math.log10(320.0)) / 0.35) ** 2)
                    score += 0.20 * float(np.clip(t_pref, 0.3, 1.0))
                else:
                    flags.append("ir_temp_outside_dyson_range")
                    score -= 0.15

            if gamma is not None and math.isfinite(gamma):
                if cfg.min_gamma_dyson <= gamma <= cfg.max_gamma_dyson:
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
                pl.Series("sfr_association", sfr_list, dtype=pl.Utf8),
                pl.Series("dyson_score", scores, dtype=pl.Float64),
                pl.Series("contaminant_flags", flags_list, dtype=pl.Utf8),
            ]
        )
        .sort("dyson_score", descending=True)
    )


def run_dyson_swarm_census(
    gaia: GaiaCatalog,
    *,
    parallax_shells_mas: Sequence[tuple[float, float | None]] = (
        (20.0, None),
        (10.0, 20.0),
        (6.6667, 10.0),
        (5.0, 6.6667),
    ),
    limit_per_shell: int = 200,
    include_2mass: bool = True,
    min_w1_minus_w3: float = 0.6,
    config: DysonSwarmConfig | None = None,
    fetch_gaia_ap: bool = True,
    completeness: float = 0.75,
    cache_prefix: str = "census_dyson_swarm",
) -> DysonCensusResult:
    """Run a tiled parallax-shell 10-band Gaia x 2MASS x AllWISE Dyson Swarm census."""
    frames: list[pl.DataFrame] = []
    shell_counts: dict[str, int] = {}

    for plx_min, plx_max in parallax_shells_mas:
        d_max = round(1000.0 / plx_min)
        d_min = 0 if plx_max is None else round(1000.0 / plx_max)
        label = f"{d_min}_{d_max}pc"
        # Stage 1: Gaia x AllWISE mid-IR excess selection (3-table join, reliable on ESA TAP)
        adql = build_gaia_dyson_adql(
            release="gaiadr3",
            include_2mass=False,
            limit=limit_per_shell,
            min_parallax_mas=plx_min,
            max_parallax_mas=plx_max,
            min_w1_minus_w3=min_w1_minus_w3,
            ph_qual_like="AAA%",
            exclude_giants=True,
        )
        df_shell = gaia.query_adql(
            adql,
            mode="async",
            cache_key=f"{cache_prefix}_aw_{label}",
        )
        shell_counts[label] = df_shell.height
        if not df_shell.is_empty():
            frames.append(df_shell)

    if frames:
        raw_df = pl.concat(frames, how="diagonal_relaxed").unique(
            subset=["source_id"], keep="first"
        )
        # Stage 2: fast indexed 2MASS enrichment for 10-band SEDs
        if include_2mass:
            tm_df = gaia.fetch_tmass_for_sources(
                raw_df["source_id"].to_list(),
                cache_key_prefix=f"{cache_prefix}_tm",
            )
            if not tm_df.is_empty():
                raw_df = raw_df.join(tm_df, on="source_id", how="left")
        cands = select_dyson_swarm_candidates(raw_df, config=config, fit_sed=True)
        if fetch_gaia_ap and not cands.is_empty():
            ap_df = gaia.fetch_astrophysical_parameters(
                cands["source_id"].to_list(),
                cache_key_prefix=f"{cache_prefix}_ap",
            )
            if not ap_df.is_empty():
                cands = cands.join(ap_df, on="source_id", how="left")
    else:
        raw_df = pl.DataFrame()
        cands = pl.DataFrame()

    clean_count = (
        int((cands["contaminant_flags"] == "clean").sum())
        if not cands.is_empty() and "contaminant_flags" in cands.columns
        else 0
    )
    min_plx = min(s[0] for s in parallax_shells_mas)
    max_dist_pc = 1000.0 / min_plx

    limit_res = compute_space_density_upper_limit(
        "dyson-swarm",
        n_detections=clean_count,
        distance_max_pc=max_dist_pc,
        completeness=completeness,
        scale_height_pc=300.0,
    )

    return DysonCensusResult(
        raw_count=raw_df.height,
        candidates=cands,
        clean_count=clean_count,
        upper_limit=limit_res,
        shell_counts=shell_counts,
    )
