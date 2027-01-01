"""Kardashev Type III / extragalactic waste-heat search pipeline (G-HAT style).

Implements a Griffith et al. (2015, G-HAT) and Wright et al. (2014, AGENT) inspired
extragalactic mid-infrared waste-heat pipeline combining 2MASS Extended Source Catalog
(2MASX) galaxies with AllWISE mid-IR photometry:
1. Computes WISE extragalactic color diagnostics (W1-W2 AGN wedge, W2-W3 starburst/PAH,
   W3-W4 cold dust) and an empirical bolometric mid-IR waste-heat fraction (ghat_gamma).
2. Fits a two-component blackbody (stellar population + thermal waste-heat shell) across
   J, H, Ks, W1, W2, W3, W4 to measure galaxy-scale waste-heat fraction `k3_gamma` and
   effective waste-heat temperature `k3_ir_teff_k`.
3. Separates normal ellipticals/spirals, AGN (Stern+2012 W1-W2 >= 0.8), and starburst/ULIRGs
   from anomalous high-gamma Kardashev Type III candidates.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from bluedwarf.catalogs.crossmatch import crossmatch_sky
from bluedwarf.catalogs.tmass import TmassCatalog
from bluedwarf.catalogs.wise import WiseCatalog
from bluedwarf.pipelines.dyson import compute_wise_colors
from bluedwarf.sed.blackbody import fit_single_blackbody, fit_two_component_blackbody
from bluedwarf.sed.photometry import BANDS, Sed

# Nearby rich galaxy clusters & groups for live 2MASX x AllWISE extragalactic surveys
DEFAULT_GALAXY_FIELDS: tuple[tuple[str, float, float, float], ...] = (
    ("virgo_core", 187.7059, 12.3911, 2.5),
    ("fornax_cluster", 54.6209, -35.4507, 2.0),
    ("coma_cluster", 194.9531, 27.9807, 2.0),
    ("leo_i_group", 161.9567, 11.8199, 2.0),
)


@dataclass(frozen=True, slots=True)
class KardashevIIIConfig:
    """Selection and vetting thresholds for extragalactic Kardashev Type III candidates."""

    min_w2_minus_w3: float = 1.5
    min_ghat_gamma: float = 0.20
    # Stern et al. (2012) mid-IR AGN color criterion
    agn_w1_minus_w2_threshold: float = 0.8
    # Classic starburst / ULIRG dust thresholds
    starburst_w2_minus_w3_threshold: float = 3.8
    starburst_w3_minus_w4_threshold: float = 2.4
    # AGENT thermal waste-heat temperature regime (Wright et al. 2014)
    waste_heat_teff_range_k: tuple[float, float] = (100.0, 600.0)
    min_delta_bic: float = 10.0
    max_crossmatch_arcsec: float = 6.0
    rel_error_floor: float = 0.05


def _empirical_ghat_gamma(sed: Sed) -> float | None:
    """Estimate empirical mid-IR waste-heat fraction L_MIR / (L_NIR + L_MIR) from nu * F_nu.

    Approximates the bolometric flux in the stellar near-IR bands (J, H, Ks, W1, W2) vs.
    mid-IR waste-heat bands (W3, W4) via log-wavelength trapezoidal integration of nu * F_nu
    (proportional to F_nu / lambda_um).
    """
    pts = list(sed.points)
    if len(pts) < 3:
        return None
    has_mir = any(p.band in ("W3", "W4") for p in pts)
    has_nir = any(p.band in ("J", "H", "Ks", "W1", "W2") for p in pts)
    if not (has_mir and has_nir):
        return None

    # nu * F_nu is proportional to F_nu_jy / wavelength_um (since nu = c / lambda)
    stellar_bands = ("BP", "G", "RP", "J", "H", "Ks", "W1", "W2")
    nir_proxy = sum(p.flux_jy / p.wavelength_um for p in pts if p.band in stellar_bands)
    mir_proxy = sum(p.flux_jy / p.wavelength_um for p in pts if p.band in ("W3", "W4"))
    total = nir_proxy + mir_proxy
    if total <= 0.0 or not math.isfinite(total):
        return None
    return float(mir_proxy / total)


def select_kardashev_iii_candidates(
    df: pl.DataFrame,
    *,
    config: KardashevIIIConfig | None = None,
    fit_sed: bool = True,
) -> pl.DataFrame:
    """Classify and score galaxies for Kardashev Type III mid-IR waste-heat anomalies.

    Accepts a 2MASX x AllWISE (or multi-band galaxy) Polars DataFrame and returns all
    galaxies with valid W1-W3 photometry, enriched with `ghat_gamma_proxy`, optional
    two-component AGENT blackbody fit (`k3_gamma`, `k3_ir_teff_k`, `k3_delta_bic`),
    `galaxy_class`, `contaminant_flags`, and `k3_score` sorted descending.
    """
    cfg = config or KardashevIIIConfig()
    if df.is_empty():
        return df.with_columns(
            [
                pl.Series("w1_minus_w2", [], dtype=pl.Float64),
                pl.Series("w1_minus_w3", [], dtype=pl.Float64),
                pl.Series("w2_minus_w3", [], dtype=pl.Float64),
                pl.Series("w1_minus_w4", [], dtype=pl.Float64),
                pl.Series("w3_minus_w4", [], dtype=pl.Float64),
                pl.Series("sed_n_bands", [], dtype=pl.Int64),
                pl.Series("ghat_gamma_proxy", [], dtype=pl.Float64),
                pl.Series("k3_star_teff_k", [], dtype=pl.Float64),
                pl.Series("k3_ir_teff_k", [], dtype=pl.Float64),
                pl.Series("k3_gamma", [], dtype=pl.Float64),
                pl.Series("k3_delta_bic", [], dtype=pl.Float64),
                pl.Series("galaxy_class", [], dtype=pl.Utf8),
                pl.Series("k3_score", [], dtype=pl.Float64),
                pl.Series("contaminant_flags", [], dtype=pl.Utf8),
            ]
        )

    colored = compute_wise_colors(df)
    # Require W1, W2, W3 to evaluate galaxy colors cleanly
    valid = colored.filter(
        pl.col("w1_minus_w2").is_not_null() & pl.col("w2_minus_w3").is_not_null()
    )
    if valid.is_empty():
        return select_kardashev_iii_candidates(df.clear(), config=cfg, fit_sed=fit_sed)

    sed_n_bands: list[int] = []
    ghat_vals: list[float | None] = []
    star_teffs: list[float | None] = []
    ir_teffs: list[float | None] = []
    k3_gammas: list[float | None] = []
    delta_bics: list[float | None] = []
    gal_classes: list[str] = []
    scores: list[float] = []
    flags_list: list[str] = []

    t_ir_lo, t_ir_hi = cfg.waste_heat_teff_range_k

    for row in valid.iter_rows(named=True):
        sed = Sed.from_mapping(row, rel_error_floor=cfg.rel_error_floor)
        sed_n_bands.append(sed.n_bands)
        ghat = _empirical_ghat_gamma(sed)
        ghat_vals.append(ghat)

        star_t: float | None = None
        ir_t: float | None = None
        k3_g: float | None = None
        dbic: float | None = None

        if fit_sed and sed.n_bands >= 4:
            try:
                single = fit_single_blackbody(sed, teff_bounds=(1500.0, 15000.0))
                two = fit_two_component_blackbody(
                    sed,
                    star_teff_bounds=(1800.0, 15000.0),
                    ir_teff_bounds=(50.0, 1200.0),
                    single_fit=single,
                )
                star_t = two.star_teff_k
                ir_t = two.ir_teff_k
                k3_g = two.gamma_dyson
                dbic = two.delta_bic
            except Exception:
                pass

        star_teffs.append(star_t)
        ir_teffs.append(ir_t)
        k3_gammas.append(k3_g)
        delta_bics.append(dbic)

        w12 = float(row["w1_minus_w2"])
        w23 = float(row["w2_minus_w3"])
        w34 = row.get("w3_minus_w4")
        eff_gamma = k3_g if (k3_g is not None and math.isfinite(k3_g)) else (ghat or 0.0)

        flags: list[str] = []
        is_agn = w12 >= cfg.agn_w1_minus_w2_threshold
        is_starburst = (
            w23 >= cfg.starburst_w2_minus_w3_threshold
            and w34 is not None
            and math.isfinite(w34)
            and float(w34) >= cfg.starburst_w3_minus_w4_threshold
        )

        if is_agn:
            flags.append("wise_agn_wedge")
        if is_starburst:
            flags.append("starburst_ulirg_dust")

        # Classify galaxy regime
        if is_agn:
            gclass = "agn_candidate"
        elif is_starburst:
            gclass = "starburst_or_ulirg"
        elif eff_gamma >= cfg.min_ghat_gamma and w23 >= cfg.min_w2_minus_w3:
            gclass = "high_gamma_k3_candidate"
        else:
            gclass = "normal_elliptical_or_spiral"
        gal_classes.append(gclass)

        # Score K-III anomaly (0..1): high AGENT gamma + thermal 100-600 K IR without AGN/starburst
        score = 0.0
        if eff_gamma > 0.0:
            score += 0.45 * float(np.clip(eff_gamma / 0.60, 0.0, 1.0))

        if w23 >= cfg.min_w2_minus_w3:
            score += 0.15 * float(np.clip((w23 - cfg.min_w2_minus_w3) / 2.5, 0.0, 1.0))

        if dbic is not None and math.isfinite(dbic):
            if dbic >= cfg.min_delta_bic:
                score += 0.20 * float(np.clip(math.log10(dbic / cfg.min_delta_bic + 1.0), 0.2, 1.0))
            else:
                flags.append("weak_two_comp_bic")
                score -= 0.10

        if ir_t is not None and math.isfinite(ir_t):
            if t_ir_lo <= ir_t <= t_ir_hi:
                score += 0.20
            else:
                flags.append("ir_temp_outside_agent_range")
                score -= 0.15

        if is_agn:
            score -= 0.30
        if is_starburst:
            score -= 0.20
        if eff_gamma < cfg.min_ghat_gamma:
            flags.append("low_waste_heat_fraction")

        scores.append(float(np.clip(score, 0.0, 1.0)))
        flags_list.append(",".join(flags) if flags else "clean")

    return (
        valid.with_columns(
            [
                pl.Series("sed_n_bands", sed_n_bands, dtype=pl.Int64),
                pl.Series("ghat_gamma_proxy", ghat_vals, dtype=pl.Float64),
                pl.Series("k3_star_teff_k", star_teffs, dtype=pl.Float64),
                pl.Series("k3_ir_teff_k", ir_teffs, dtype=pl.Float64),
                pl.Series("k3_gamma", k3_gammas, dtype=pl.Float64),
                pl.Series("k3_delta_bic", delta_bics, dtype=pl.Float64),
                pl.Series("galaxy_class", gal_classes, dtype=pl.Utf8),
                pl.Series("k3_score", scores, dtype=pl.Float64),
                pl.Series("contaminant_flags", flags_list, dtype=pl.Utf8),
            ]
        )
        .sort("k3_score", descending=True)
    )


def run_extragalactic_k3_survey(
    tmass: TmassCatalog,
    wise: WiseCatalog,
    *,
    fields: Sequence[tuple[str, float, float, float]] = DEFAULT_GALAXY_FIELDS,
    limit_per_field: int = 400,
    max_k_ext_mag: float = 13.5,
    config: KardashevIIIConfig | None = None,
    cache_prefix: str = "census_k3_galaxies",
) -> pl.DataFrame:
    """Query nearby galaxy clusters in 2MASS XSC x AllWISE and score K-III candidates."""
    cfg = config or KardashevIIIConfig()
    frames: list[pl.DataFrame] = []

    for field_name, ra_deg, dec_deg, radius_deg in fields:
        xsc_df = tmass.xsc_cone_search(
            ra_deg,
            dec_deg,
            radius_deg,
            limit=limit_per_field,
            max_k_ext_mag=max_k_ext_mag,
            cache_key=f"{cache_prefix}_xsc_{field_name}",
        )
        if xsc_df.is_empty():
            continue

        aw_df = wise.allwise_cone_search(
            ra_deg,
            dec_deg,
            radius_deg,
            limit=min(limit_per_field * 8, 5000),
            min_w1_snr=10.0,
            min_w2_snr=10.0,
            min_w3_snr=5.0,
            clean_cc_flags=True,
            cache_key=f"{cache_prefix}_aw_{field_name}",
        )
        if aw_df.is_empty():
            continue

        matched = crossmatch_sky(
            xsc_df,
            aw_df,
            max_sep_arcsec=cfg.max_crossmatch_arcsec,
            right_prefix="wise_",
        )
        if matched.is_empty():
            continue

        scored = select_kardashev_iii_candidates(matched, config=cfg, fit_sed=True)
        if not scored.is_empty():
            frames.append(scored.with_columns(pl.lit(field_name).alias("galaxy_field")))

    if not frames:
        return pl.DataFrame()
    return (
        pl.concat(frames, how="diagonal_relaxed")
        .unique(subset=["designation"], keep="first")
        .sort("k3_score", descending=True)
    )


def synthesize_k3_galaxy_row(
    *,
    designation: str,
    star_teff_k: float = 4200.0,
    ir_teff_k: float = 280.0,
    gamma: float = 0.50,
    flux_scale_jy: float = 0.05,
) -> dict[str, object]:
    """Generate a synthetic 2MASX x AllWISE galaxy row for K-III benchmark testing."""
    from bluedwarf.sed.blackbody import blackbody_flux_jy
    from bluedwarf.sed.photometry import flux_jy_to_mag

    # Normalize stellar component so J-band flux ~ flux_scale_jy
    unit_j = float(blackbody_flux_jy(BANDS["J"].wavelength_um, star_teff_k, 1.0))
    theta_star = math.sqrt(flux_scale_jy / unit_j)
    theta_ir = (
        theta_star * math.sqrt((gamma / (1.0 - gamma)) * ((star_teff_k / ir_teff_k) ** 4))
        if gamma > 0.0
        else 0.0
    )

    mags: dict[str, float] = {}
    for bname in ("J", "H", "Ks", "W1", "W2", "W3", "W4"):
        band = BANDS[bname]
        f = float(blackbody_flux_jy(band.wavelength_um, star_teff_k, theta_star))
        if theta_ir > 0.0:
            f += float(blackbody_flux_jy(band.wavelength_um, ir_teff_k, theta_ir))
        mags[bname] = flux_jy_to_mag(f, band.zero_point_jy)

    return {
        "designation": designation,
        "ra": 187.7,
        "dec": 12.39,
        "j_m_k20fe": mags["J"],
        "j_msig_k20fe": 0.03,
        "h_m_k20fe": mags["H"],
        "h_msig_k20fe": 0.03,
        "k_m_k20fe": mags["Ks"],
        "k_msig_k20fe": 0.03,
        "w1mpro": mags["W1"],
        "w1sigmpro": 0.03,
        "w2mpro": mags["W2"],
        "w2sigmpro": 0.03,
        "w3mpro": mags["W3"],
        "w3sigmpro": 0.04,
        "w4mpro": mags["W4"],
        "w4sigmpro": 0.06,
    }
