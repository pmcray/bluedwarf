"""Empirical Gaia DR3 Hertzsprung-Russell diagram loci and astrometric/photometric features."""

from __future__ import annotations

import numpy as np
import polars as pl

# Empirical Gaia DR3 median Main Sequence (BP - RP -> M_G), calibrated to the 100 pc sample
# (Pecaut & Mamajek / Gaia Collaboration DR2/DR3 HR diagram).
MS_BP_RP_GRID = np.array(
    [-0.20, 0.00, 0.30, 0.60, 0.82, 1.00, 1.30, 1.60, 2.00, 2.50, 3.00, 3.50, 4.00, 4.50],
    dtype=np.float64,
)
MS_MG_GRID = np.array(
    [0.00, 1.40, 2.60, 3.80, 4.67, 5.50, 6.70, 7.70, 9.00, 10.60, 12.10, 13.70, 15.20, 16.80],
    dtype=np.float64,
)

# Empirical Gaia DR3 median ~0.6 M_sun White Dwarf cooling sequence (BP - RP -> M_G),
# extending past the ~13.8 Gyr cooling floor (~3000 K at BP-RP ~ 1.8, M_G ~ 16.9).
WD_BP_RP_GRID = np.array(
    [-0.50, -0.30, -0.10, 0.10, 0.30, 0.50, 0.80, 1.10, 1.40, 1.80, 2.20, 2.60],
    dtype=np.float64,
)
WD_MG_GRID = np.array(
    [9.50, 10.60, 11.40, 12.10, 12.70, 13.30, 14.30, 15.10, 15.90, 16.90, 17.80, 18.60],
    dtype=np.float64,
)

# Tangential velocity constant: 4.74047 km/s per (arcsec/yr * pc) == (mas/yr / mas)
KM_S_PER_PM_OVER_PLX = 4.74047


def main_sequence_mg(bp_rp: np.ndarray | float) -> np.ndarray:
    """Interpolated Gaia DR3 median main-sequence absolute G magnitude for a given BP-RP."""
    x = np.asarray(bp_rp, dtype=np.float64)
    return np.interp(x, MS_BP_RP_GRID, MS_MG_GRID)


def white_dwarf_mg(bp_rp: np.ndarray | float) -> np.ndarray:
    """Interpolated Gaia DR3 median white-dwarf cooling-sequence M_G for a given BP-RP."""
    x = np.asarray(bp_rp, dtype=np.float64)
    return np.interp(x, WD_BP_RP_GRID, WD_MG_GRID)


def compute_hr_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add derived HR-diagram, kinematic, and locus-offset columns to a Gaia DataFrame.

    Computed columns:
    - `distance_pc`: 1000 / parallax (null where parallax <= 0 or null)
    - `abs_g_mag`: M_G = G + 5 * log10(parallax_mas) - 10
    - `pm_total_mas_yr`: sqrt(pmra^2 + pmdec^2)
    - `v_tan_km_s`: 4.74047 * pm_total_mas_yr / parallax
    - `reduced_pm_g`: H_G = G + 5 * log10(pm_total_mas_yr) - 10
    - `ms_expected_mg`: empirical main-sequence M_G at the source's bp_rp
    - `wd_expected_mg`: empirical white-dwarf cooling-sequence M_G at the source's bp_rp
    - `delta_mg_below_ms`: M_G - ms_expected_mg (positive = fainter/more compact than MS)
    - `delta_mg_above_wd`: wd_expected_mg - M_G (positive = brighter/larger than WD track)
    """
    required = {"phot_g_mean_mag", "bp_rp", "parallax"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required Gaia columns: {sorted(missing)}")

    if df.is_empty():
        extra_cols = {
            "distance_pc": pl.Series([], dtype=pl.Float64),
            "abs_g_mag": pl.Series([], dtype=pl.Float64),
            "pm_total_mas_yr": pl.Series([], dtype=pl.Float64),
            "v_tan_km_s": pl.Series([], dtype=pl.Float64),
            "reduced_pm_g": pl.Series([], dtype=pl.Float64),
            "ms_expected_mg": pl.Series([], dtype=pl.Float64),
            "wd_expected_mg": pl.Series([], dtype=pl.Float64),
            "delta_mg_below_ms": pl.Series([], dtype=pl.Float64),
            "delta_mg_above_wd": pl.Series([], dtype=pl.Float64),
        }
        return df.with_columns(list(extra_cols.values()))

    has_pm = "pmra" in df.columns and "pmdec" in df.columns

    plx = pl.col("parallax").cast(pl.Float64)
    g_mag = pl.col("phot_g_mean_mag").cast(pl.Float64)

    exprs: list[pl.Expr] = [
        pl.when(plx > 0.0).then(1000.0 / plx).otherwise(None).alias("distance_pc"),
        pl.when(plx > 0.0)
        .then(g_mag + 5.0 * plx.log10() - 10.0)
        .otherwise(None)
        .alias("abs_g_mag"),
    ]

    if has_pm:
        pmra = pl.col("pmra").cast(pl.Float64)
        pmdec = pl.col("pmdec").cast(pl.Float64)
        pm_tot = (pmra.pow(2) + pmdec.pow(2)).sqrt()
        exprs.append(pm_tot.alias("pm_total_mas_yr"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Float64).alias("pm_total_mas_yr"))

    out = df.with_columns(exprs)

    pm_col = pl.col("pm_total_mas_yr")
    out = out.with_columns(
        [
            pl.when((plx > 0.0) & pm_col.is_not_null())
            .then(KM_S_PER_PM_OVER_PLX * pm_col / plx)
            .otherwise(None)
            .alias("v_tan_km_s"),
            pl.when(pm_col > 0.0)
            .then(g_mag + 5.0 * pm_col.log10() - 10.0)
            .otherwise(None)
            .alias("reduced_pm_g"),
        ]
    )

    bp_rp_arr = out["bp_rp"].cast(pl.Float64).to_numpy()
    valid_color = np.isfinite(bp_rp_arr)

    ms_mg = np.full(len(bp_rp_arr), np.nan, dtype=np.float64)
    wd_mg = np.full(len(bp_rp_arr), np.nan, dtype=np.float64)
    if np.any(valid_color):
        ms_mg[valid_color] = main_sequence_mg(bp_rp_arr[valid_color])
        wd_mg[valid_color] = white_dwarf_mg(bp_rp_arr[valid_color])

    out = out.with_columns(
        [
            pl.Series("ms_expected_mg", ms_mg).fill_nan(None),
            pl.Series("wd_expected_mg", wd_mg).fill_nan(None),
        ]
    ).with_columns(
        [
            (pl.col("abs_g_mag") - pl.col("ms_expected_mg")).alias("delta_mg_below_ms"),
            (pl.col("wd_expected_mg") - pl.col("abs_g_mag")).alias("delta_mg_above_wd"),
        ]
    )

    return out
