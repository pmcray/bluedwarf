"""Survey volume, completeness, and Poisson space-density upper-limit calculations."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

# Local Galactic neighborhood reference densities (Reyle et al. 2021, 10 pc census;
# Hollands et al. 2018 / Jimenez-Esteban et al. 2023 for WDs).
LOCAL_M_DWARF_DENSITY_PC3 = 0.065  # stars / pc^3
LOCAL_WD_DENSITY_PC3 = 0.0045  # white dwarfs / pc^3


@dataclass(frozen=True, slots=True)
class SpaceDensityUpperLimit:
    """Upper limit on the local space density of an OOCO target class."""

    target_class: str
    n_detections: int
    confidence_level: float
    poisson_upper_count: float
    distance_min_pc: float
    distance_max_pc: float
    sky_fraction: float
    completeness: float
    scale_height_pc: float | None
    geometric_volume_pc3: float
    effective_volume_pc3: float
    density_upper_limit_pc3: float
    density_upper_limit_per_1e6_pc3: float
    fraction_of_reference: float | None = None
    reference_label: str | None = None


def poisson_upper_limit(n_detections: int, confidence_level: float = 0.95) -> float:
    """Exact one-sided Poisson upper limit lambda_up (Gehrels 1986) for k detections."""
    if n_detections < 0:
        raise ValueError(f"n_detections must be >= 0, got {n_detections}")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")
    return float(0.5 * chi2.ppf(confidence_level, df=2 * (n_detections + 1)))


def spherical_shell_volume_pc3(
    distance_max_pc: float,
    *,
    distance_min_pc: float = 0.0,
    sky_fraction: float = 1.0,
    min_abs_gal_lat_deg: float = 0.0,
) -> float:
    """Compute geometric volume (pc^3) of a spherical shell with optional |b| and sky cuts."""
    if distance_max_pc <= 0.0 or distance_min_pc < 0.0 or distance_min_pc >= distance_max_pc:
        raise ValueError(
            f"Invalid distance bounds: min={distance_min_pc}, max={distance_max_pc}"
        )
    if not (0.0 < sky_fraction <= 1.0):
        raise ValueError(f"sky_fraction must be in (0, 1], got {sky_fraction}")
    if not (0.0 <= min_abs_gal_lat_deg < 90.0):
        raise ValueError(f"min_abs_gal_lat_deg must be in [0, 90), got {min_abs_gal_lat_deg}")

    # Fraction of sphere with |b| >= b_min is (1 - sin(b_min))
    b_rad = math.radians(min_abs_gal_lat_deg)
    lat_factor = 1.0 - math.sin(b_rad)
    shell = (4.0 / 3.0) * math.pi * (distance_max_pc**3 - distance_min_pc**3)
    return float(shell * sky_fraction * lat_factor)


def disk_effective_volume_pc3(
    distance_max_pc: float,
    *,
    scale_height_pc: float = 300.0,
    distance_min_pc: float = 0.0,
    sky_fraction: float = 1.0,
    min_abs_gal_lat_deg: float = 0.0,
    n_quad: int = 200,
) -> float:
    """Compute effective volume (pc^3) weighted by an exponential Galactic disk exp(-|z|/h_z).

    Evaluates:
        V_eff = sky_fraction * 4 * pi * int_{r_min}^{r_max} r^2 dr
                * int_{sin(b_min)}^{1} exp(-r * u / h_z) du
    using the exact inner analytic integral over u = sin(|b|) and Simpson/Gauss quadrature in r.
    """
    if scale_height_pc <= 0.0:
        raise ValueError(f"scale_height_pc must be positive, got {scale_height_pc}")
    if distance_max_pc <= 0.0 or distance_min_pc < 0.0 or distance_min_pc >= distance_max_pc:
        raise ValueError(
            f"Invalid distance bounds: min={distance_min_pc}, max={distance_max_pc}"
        )
    if not (0.0 < sky_fraction <= 1.0):
        raise ValueError(f"sky_fraction must be in (0, 1], got {sky_fraction}")
    if not (0.0 <= min_abs_gal_lat_deg < 90.0):
        raise ValueError(f"min_abs_gal_lat_deg must be in [0, 90), got {min_abs_gal_lat_deg}")

    u_min = math.sin(math.radians(min_abs_gal_lat_deg))
    r_grid = np.linspace(distance_min_pc, distance_max_pc, n_quad + 1)
    # Inner integral I(r) = int_{u_min}^{1} exp(-r * u / h) du
    # = (h / r) * (exp(-r * u_min / h) - exp(-r / h)), with limit (1 - u_min) as r -> 0.
    x = r_grid / scale_height_pc
    inner = np.where(
        x > 1e-8,
        (np.exp(-x * u_min) - np.exp(-x)) / np.where(x > 1e-8, x, 1.0),
        1.0 - u_min,
    )
    integrand = 4.0 * math.pi * (r_grid**2) * inner
    vol = float(np.trapezoid(integrand, r_grid)) * sky_fraction
    return vol


def compute_space_density_upper_limit(
    target_class: str,
    *,
    n_detections: int,
    distance_max_pc: float,
    distance_min_pc: float = 0.0,
    confidence_level: float = 0.95,
    sky_fraction: float = 1.0,
    min_abs_gal_lat_deg: float = 0.0,
    completeness: float = 1.0,
    scale_height_pc: float | None = 300.0,
    reference_density_pc3: float | None = None,
    reference_label: str | None = None,
) -> SpaceDensityUpperLimit:
    """Compute a Poisson upper limit on local OOCO space density (pc^-3)."""
    if not (0.0 < completeness <= 1.0):
        raise ValueError(f"completeness must be in (0, 1], got {completeness}")

    lam_up = poisson_upper_limit(n_detections, confidence_level=confidence_level)
    geom_vol = spherical_shell_volume_pc3(
        distance_max_pc,
        distance_min_pc=distance_min_pc,
        sky_fraction=sky_fraction,
        min_abs_gal_lat_deg=min_abs_gal_lat_deg,
    )
    if scale_height_pc is not None:
        raw_vol = disk_effective_volume_pc3(
            distance_max_pc,
            scale_height_pc=scale_height_pc,
            distance_min_pc=distance_min_pc,
            sky_fraction=sky_fraction,
            min_abs_gal_lat_deg=min_abs_gal_lat_deg,
        )
    else:
        raw_vol = geom_vol

    eff_vol = raw_vol * completeness
    rho_up = lam_up / eff_vol

    frac_ref: float | None = None
    if reference_density_pc3 is not None and reference_density_pc3 > 0.0:
        frac_ref = rho_up / reference_density_pc3

    return SpaceDensityUpperLimit(
        target_class=target_class,
        n_detections=n_detections,
        confidence_level=confidence_level,
        poisson_upper_count=lam_up,
        distance_min_pc=distance_min_pc,
        distance_max_pc=distance_max_pc,
        sky_fraction=sky_fraction,
        completeness=completeness,
        scale_height_pc=scale_height_pc,
        geometric_volume_pc3=geom_vol,
        effective_volume_pc3=eff_vol,
        density_upper_limit_pc3=rho_up,
        density_upper_limit_per_1e6_pc3=rho_up * 1.0e6,
        fraction_of_reference=frac_ref,
        reference_label=reference_label,
    )
