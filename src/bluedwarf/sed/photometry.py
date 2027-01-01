"""Photometric band definitions, Vega flux conversions, and SED construction."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

LN10_OVER_2P5 = math.log(10.0) / 2.5


@dataclass(frozen=True, slots=True)
class PhotometricBand:
    """Metadata and Vega zero-point flux density for a photometric passband."""

    name: str
    wavelength_um: float
    zero_point_jy: float
    mag_columns: tuple[str, ...]
    err_columns: tuple[str, ...] = ()
    default_err_mag: float = 0.03
    system: str = "Vega"


# Vega zero-points from Riello et al. (2021) / SVO (Gaia DR3),
# Cohen et al. (2003) (2MASS), and Jarrett et al. (2011) / Wright et al. (2010) (WISE).
BANDS: dict[str, PhotometricBand] = {
    "BP": PhotometricBand(
        name="BP",
        wavelength_um=0.5110,
        zero_point_jy=3552.01,
        mag_columns=("phot_bp_mean_mag", "bp_mag"),
        err_columns=("phot_bp_mean_mag_error", "bp_mag_err"),
        default_err_mag=0.02,
    ),
    "G": PhotometricBand(
        name="G",
        wavelength_um=0.6218,
        zero_point_jy=3228.75,
        mag_columns=("phot_g_mean_mag", "g_mag"),
        err_columns=("phot_g_mean_mag_error", "g_mag_err"),
        default_err_mag=0.02,
    ),
    "RP": PhotometricBand(
        name="RP",
        wavelength_um=0.7769,
        zero_point_jy=2554.95,
        mag_columns=("phot_rp_mean_mag", "rp_mag"),
        err_columns=("phot_rp_mean_mag_error", "rp_mag_err"),
        default_err_mag=0.02,
    ),
    "J": PhotometricBand(
        name="J",
        wavelength_um=1.235,
        zero_point_jy=1594.0,
        mag_columns=("j_m_2mass", "j_m", "j_m_k20fe", "j_m_ext", "j_mag"),
        err_columns=("j_msigcom", "j_msig_k20fe", "j_m_err", "j_mag_err"),
        default_err_mag=0.03,
    ),
    "H": PhotometricBand(
        name="H",
        wavelength_um=1.662,
        zero_point_jy=1024.0,
        mag_columns=("h_m_2mass", "h_m", "h_m_k20fe", "h_m_ext", "h_mag"),
        err_columns=("h_msigcom", "h_msig_k20fe", "h_m_err", "h_mag_err"),
        default_err_mag=0.03,
    ),
    "Ks": PhotometricBand(
        name="Ks",
        wavelength_um=2.159,
        zero_point_jy=666.7,
        mag_columns=("k_m_2mass", "ks_m", "k_m", "k_m_k20fe", "k_m_ext", "k_mag", "ks_mag"),
        err_columns=(
            "k_msigcom",
            "ks_msigcom",
            "k_msig_k20fe",
            "ks_m_err",
            "k_mag_err",
            "ks_mag_err",
        ),
        default_err_mag=0.03,
    ),
    "W1": PhotometricBand(
        name="W1",
        wavelength_um=3.3526,
        zero_point_jy=309.540,
        mag_columns=("w1mpro", "wise_w1mpro", "catwise_w1mpro"),
        err_columns=("w1mpro_error", "w1sigmpro", "wise_w1sigmpro", "catwise_w1sigmpro"),
        default_err_mag=0.03,
    ),
    "W2": PhotometricBand(
        name="W2",
        wavelength_um=4.6028,
        zero_point_jy=171.787,
        mag_columns=("w2mpro", "wise_w2mpro", "catwise_w2mpro"),
        err_columns=("w2mpro_error", "w2sigmpro", "wise_w2sigmpro", "catwise_w2sigmpro"),
        default_err_mag=0.03,
    ),
    "W3": PhotometricBand(
        name="W3",
        wavelength_um=11.5608,
        zero_point_jy=31.674,
        mag_columns=("w3mpro", "wise_w3mpro"),
        err_columns=("w3mpro_error", "w3sigmpro", "wise_w3sigmpro"),
        default_err_mag=0.05,
    ),
    "W4": PhotometricBand(
        name="W4",
        wavelength_um=22.0883,
        zero_point_jy=8.363,
        mag_columns=("w4mpro", "wise_w4mpro"),
        err_columns=("w4mpro_error", "w4sigmpro", "wise_w4sigmpro"),
        default_err_mag=0.08,
    ),
}

DEFAULT_BAND_ORDER: tuple[str, ...] = ("BP", "G", "RP", "J", "H", "Ks", "W1", "W2", "W3", "W4")


def mag_to_flux_jy(mag: float, zero_point_jy: float) -> float:
    """Convert a Vega magnitude to flux density in Janskys."""
    return float(zero_point_jy * (10.0 ** (-0.4 * mag)))


def flux_jy_to_mag(flux_jy: float, zero_point_jy: float) -> float:
    """Convert a positive flux density in Janskys to a Vega magnitude."""
    if flux_jy <= 0.0:
        raise ValueError(f"flux_jy must be positive, got {flux_jy!r}")
    return float(-2.5 * math.log10(flux_jy / zero_point_jy))


def mag_err_to_flux_err_jy(
    flux_jy: float,
    mag_err: float,
    *,
    rel_error_floor: float = 0.03,
) -> float:
    """Convert magnitude uncertainty into flux uncertainty in Jy with a calibration floor."""
    stat_rel = LN10_OVER_2P5 * max(float(mag_err), 0.0)
    total_rel = math.hypot(stat_rel, max(float(rel_error_floor), 0.0))
    return float(flux_jy * total_rel)


@dataclass(frozen=True, slots=True)
class SedPoint:
    """Single photometric measurement in an SED."""

    band: str
    wavelength_um: float
    mag: float
    mag_err: float
    flux_jy: float
    flux_err_jy: float


def _first_finite(row: Mapping[str, Any], columns: Sequence[str]) -> float | None:
    for col in columns:
        if col in row:
            val = row[col]
            if val is None:
                continue
            try:
                fval = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fval):
                return fval
    return None


@dataclass(frozen=True, slots=True)
class Sed:
    """Observed Spectral Energy Distribution for a single astrophysical source."""

    source_id: str | int | None
    points: tuple[SedPoint, ...]
    distance_pc: float | None = None
    distance_err_pc: float | None = None

    @property
    def n_bands(self) -> int:
        return len(self.points)

    @property
    def band_names(self) -> tuple[str, ...]:
        return tuple(p.band for p in self.points)

    @property
    def wavelengths_um(self) -> np.ndarray:
        return np.array([p.wavelength_um for p in self.points], dtype=np.float64)

    @property
    def fluxes_jy(self) -> np.ndarray:
        return np.array([p.flux_jy for p in self.points], dtype=np.float64)

    @property
    def flux_errs_jy(self) -> np.ndarray:
        return np.array([p.flux_err_jy for p in self.points], dtype=np.float64)

    def get_point(self, band: str) -> SedPoint | None:
        for pt in self.points:
            if pt.band == band:
                return pt
        return None

    @classmethod
    def from_mapping(
        cls,
        row: Mapping[str, Any],
        *,
        bands: Sequence[str] = DEFAULT_BAND_ORDER,
        id_columns: Sequence[str] = ("source_id", "designation", "source_name"),
        rel_error_floor: float = 0.03,
        drop_wise_upper_limits: bool = True,
    ) -> Sed:
        """Assemble an SED from a catalog row dictionary (e.g., Gaia x AllWISE or CatWISE)."""
        source_id: str | int | None = None
        for col in id_columns:
            if col in row and row[col] is not None:
                source_id = row[col]
                break

        distance_pc: float | None = None
        distance_err_pc: float | None = None
        parallax = _first_finite(row, ("parallax",))
        parallax_err = _first_finite(row, ("parallax_error",))
        if parallax is not None and parallax > 0.0:
            distance_pc = 1000.0 / parallax
            if parallax_err is not None and parallax_err > 0.0:
                distance_err_pc = distance_pc * (parallax_err / parallax)
        else:
            dist_gsp = _first_finite(row, ("distance_gspphot", "distance_pc"))
            if dist_gsp is not None and dist_gsp > 0.0:
                distance_pc = dist_gsp

        points: list[SedPoint] = []
        for band_name in bands:
            if band_name not in BANDS:
                raise ValueError(f"Unknown photometric band: {band_name!r}")
            band = BANDS[band_name]
            mag = _first_finite(row, band.mag_columns)
            if mag is None:
                continue

            mag_err = _first_finite(row, band.err_columns)
            # In AllWISE/CatWISE, null error on a non-null magnitude denotes a 95% upper limit.
            if (
                mag_err is None
                and drop_wise_upper_limits
                and band_name in ("W1", "W2", "W3", "W4")
                and any(col in row for col in band.err_columns)
            ):
                continue

            eff_err = band.default_err_mag if (mag_err is None or mag_err <= 0.0) else mag_err
            flux_jy = mag_to_flux_jy(mag, band.zero_point_jy)
            flux_err_jy = mag_err_to_flux_err_jy(
                flux_jy, eff_err, rel_error_floor=rel_error_floor
            )
            points.append(
                SedPoint(
                    band=band.name,
                    wavelength_um=band.wavelength_um,
                    mag=mag,
                    mag_err=eff_err,
                    flux_jy=flux_jy,
                    flux_err_jy=flux_err_jy,
                )
            )

        points.sort(key=lambda pt: pt.wavelength_um)
        return cls(
            source_id=source_id,
            points=tuple(points),
            distance_pc=distance_pc,
            distance_err_pc=distance_err_pc,
        )


def build_seds_from_dataframe(
    df: pl.DataFrame,
    *,
    bands: Sequence[str] = DEFAULT_BAND_ORDER,
    rel_error_floor: float = 0.03,
    drop_wise_upper_limits: bool = True,
) -> list[Sed]:
    """Construct an `Sed` instance for every row in a Polars catalog DataFrame."""
    return [
        Sed.from_mapping(
            row,
            bands=bands,
            rel_error_floor=rel_error_floor,
            drop_wise_upper_limits=drop_wise_upper_limits,
        )
        for row in df.iter_rows(named=True)
    ]
