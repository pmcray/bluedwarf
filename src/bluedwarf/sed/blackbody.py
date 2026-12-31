"""Single- and two-component blackbody SED fitting and IR-excess diagnostics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from bluedwarf.sed.photometry import Sed

# Fundamental SI constants (CODATA 2018 / IAU 2015 nominal values)
H_PLANCK = 6.62607015e-34  # J s
C_LIGHT = 2.99792458e8  # m s^-1
K_BOLTZ = 1.380649e-23  # J K^-1
SIGMA_SB = 5.670374419e-8  # W m^-2 K^-4
PC_TO_M = 3.0856775814913673e16  # m
R_SUN_M = 6.957e8  # m
L_SUN_W = 3.828e26  # W
JY_TO_SI = 1.0e-26  # W m^-2 Hz^-1


def planck_b_nu_si(wavelength_um: np.ndarray | float, temp_k: float) -> np.ndarray:
    """Evaluate Planck spectral radiance B_nu(lambda, T) in W m^-2 Hz^-1 sr^-1."""
    lam_m = np.asarray(wavelength_um, dtype=np.float64) * 1.0e-6
    nu_hz = C_LIGHT / lam_m
    x = np.clip((H_PLANCK * nu_hz) / (K_BOLTZ * temp_k), 1.0e-12, 700.0)
    prefactor = (2.0 * H_PLANCK * (nu_hz**3)) / (C_LIGHT**2)
    return prefactor / np.expm1(x)


def blackbody_flux_jy(
    wavelength_um: np.ndarray | float,
    temp_k: float,
    angular_radius_rad: float,
) -> np.ndarray:
    """Observed flux density F_nu = pi * theta^2 * B_nu(lambda, T) in Janskys."""
    b_nu = planck_b_nu_si(wavelength_um, temp_k)
    f_nu_si = math.pi * (angular_radius_rad**2) * b_nu
    return f_nu_si / JY_TO_SI


def _radius_and_luminosity(
    temp_k: float,
    angular_radius_rad: float,
    distance_pc: float | None,
) -> tuple[float | None, float | None]:
    """Derive stellar radius (R_sun) and bolometric luminosity (L_sun) given distance."""
    if distance_pc is None or not math.isfinite(distance_pc) or distance_pc <= 0.0:
        return None, None
    radius_m = angular_radius_rad * distance_pc * PC_TO_M
    radius_rsun = radius_m / R_SUN_M
    lum_w = 4.0 * math.pi * (radius_m**2) * SIGMA_SB * (temp_k**4)
    lum_lsun = lum_w / L_SUN_W
    return float(radius_rsun), float(lum_lsun)


def _optimal_theta_for_temp(
    wavelengths_um: np.ndarray,
    fluxes_jy: np.ndarray,
    flux_errs_jy: np.ndarray,
    temp_k: float,
) -> tuple[float, float]:
    """Analytically solve for the optimal angular radius theta at fixed temperature T."""
    unit_flux = blackbody_flux_jy(wavelengths_um, temp_k, 1.0)
    inv_var = 1.0 / (flux_errs_jy**2)
    denom = float(np.sum(inv_var * (unit_flux**2)))
    if denom <= 0.0 or not math.isfinite(denom):
        return 1.0e-12, float("inf")
    scale = float(np.sum(inv_var * unit_flux * fluxes_jy) / denom)
    if scale <= 0.0 or not math.isfinite(scale):
        return 1.0e-12, float("inf")
    theta = math.sqrt(scale)
    resid = (fluxes_jy - scale * unit_flux) / flux_errs_jy
    chi2 = float(np.sum(resid**2))
    return theta, chi2


@dataclass(frozen=True, slots=True)
class SingleBlackbodyFit:
    """Result of fitting a single blackbody photosphere to an observed SED."""

    teff_k: float
    teff_err_k: float | None
    angular_radius_rad: float
    angular_radius_err_rad: float | None
    radius_rsun: float | None
    luminosity_lsun: float | None
    chi2: float
    reduced_chi2: float
    dof: int
    bic: float
    n_bands: int
    residuals_sigma: dict[str, float]

    def model_flux_jy(self, wavelength_um: np.ndarray | float) -> np.ndarray:
        """Predict model flux density in Jy at the requested wavelength(s) in microns."""
        return blackbody_flux_jy(wavelength_um, self.teff_k, self.angular_radius_rad)


@dataclass(frozen=True, slots=True)
class TwoComponentBlackbodyFit:
    """Result of fitting a star + mid-IR excess (waste-heat / dust) two-blackbody SED."""

    star_teff_k: float
    star_angular_radius_rad: float
    star_radius_rsun: float | None
    star_luminosity_lsun: float | None
    ir_teff_k: float
    ir_angular_radius_rad: float
    ir_luminosity_lsun: float | None
    gamma_dyson: float
    ir_excess_ratio: float
    chi2: float
    reduced_chi2: float
    dof: int
    bic: float
    delta_bic: float
    n_bands: int
    residuals_sigma: dict[str, float]

    def model_flux_jy(self, wavelength_um: np.ndarray | float) -> np.ndarray:
        """Predict total (stellar + IR) flux density in Jy."""
        return blackbody_flux_jy(
            wavelength_um, self.star_teff_k, self.star_angular_radius_rad
        ) + blackbody_flux_jy(wavelength_um, self.ir_teff_k, self.ir_angular_radius_rad)


def fit_single_blackbody(
    sed: Sed,
    *,
    teff_bounds: tuple[float, float] = (150.0, 50000.0),
    grid_points: int = 80,
) -> SingleBlackbodyFit:
    """Fit a single blackbody (T_eff, angular_radius) to an observed SED.

    Uses a logarithmic temperature grid with exact closed-form angular-radius scaling
    to locate the global minimum basin, followed by bounded nonlinear least-squares
    refinement in log-parameter space.
    """
    if sed.n_bands < 2:
        raise ValueError(f"Need at least 2 photometric bands to fit a blackbody, got {sed.n_bands}")

    t_min, t_max = teff_bounds
    if t_min <= 0.0 or t_min >= t_max:
        raise ValueError(f"Invalid teff_bounds: {teff_bounds!r}")

    wl = sed.wavelengths_um
    flux = sed.fluxes_jy
    err = sed.flux_errs_jy

    # 1. Global grid search over log10(T_eff)
    t_grid = np.geomspace(t_min, t_max, grid_points)
    best_t = float(t_grid[0])
    best_theta = 1.0e-11
    best_chi2 = float("inf")
    for t_val in t_grid:
        theta, chi2 = _optimal_theta_for_temp(wl, flux, err, float(t_val))
        if chi2 < best_chi2:
            best_chi2 = chi2
            best_t = float(t_val)
            best_theta = theta

    # 2. Refine with bounded least_squares in log10(T), log10(theta)
    log_t_lo = math.log10(t_min)
    log_t_hi = math.log10(t_max)
    log_th_lo = -16.0
    log_th_hi = -4.0

    x0 = np.array(
        [
            np.clip(math.log10(best_t), log_t_lo + 1e-6, log_t_hi - 1e-6),
            np.clip(math.log10(best_theta), log_th_lo + 1e-6, log_th_hi - 1e-6),
        ],
        dtype=np.float64,
    )

    def residuals(params: np.ndarray) -> np.ndarray:
        t_k = 10.0 ** params[0]
        theta = 10.0 ** params[1]
        model = blackbody_flux_jy(wl, t_k, theta)
        return (flux - model) / err

    res = least_squares(
        residuals,
        x0,
        bounds=([log_t_lo, log_th_lo], [log_t_hi, log_th_hi]),
        method="trf",
    )

    teff_k = float(10.0 ** res.x[0])
    theta_rad = float(10.0 ** res.x[1])
    model_flux = blackbody_flux_jy(wl, teff_k, theta_rad)
    sigma_res = (flux - model_flux) / err
    chi2 = float(np.sum(sigma_res**2))
    n_bands = sed.n_bands
    dof = max(n_bands - 2, 1)
    reduced_chi2 = chi2 / dof
    bic = chi2 + 2.0 * math.log(n_bands)

    # Approximate parameter uncertainties from Jacobian covariance
    teff_err: float | None = None
    theta_err: float | None = None
    try:
        jtj = res.jac.T @ res.jac
        cov_log = np.linalg.inv(jtj) * max(reduced_chi2, 1.0)
        if np.all(np.isfinite(np.diag(cov_log))) and np.all(np.diag(cov_log) >= 0.0):
            sig_log_t = math.sqrt(float(cov_log[0, 0]))
            sig_log_th = math.sqrt(float(cov_log[1, 1]))
            teff_err = teff_k * math.log(10.0) * sig_log_t
            theta_err = theta_rad * math.log(10.0) * sig_log_th
    except np.linalg.LinAlgError:
        pass

    radius_rsun, lum_lsun = _radius_and_luminosity(teff_k, theta_rad, sed.distance_pc)
    residuals_map = {
        pt.band: float(sigma_res[i]) for i, pt in enumerate(sed.points)
    }

    return SingleBlackbodyFit(
        teff_k=teff_k,
        teff_err_k=teff_err,
        angular_radius_rad=theta_rad,
        angular_radius_err_rad=theta_err,
        radius_rsun=radius_rsun,
        luminosity_lsun=lum_lsun,
        chi2=chi2,
        reduced_chi2=reduced_chi2,
        dof=n_bands - 2,
        bic=bic,
        n_bands=n_bands,
        residuals_sigma=residuals_map,
    )


def fit_two_component_blackbody(
    sed: Sed,
    *,
    star_teff_bounds: tuple[float, float] = (2000.0, 50000.0),
    ir_teff_bounds: tuple[float, float] = (50.0, 1500.0),
    single_fit: SingleBlackbodyFit | None = None,
) -> TwoComponentBlackbodyFit:
    """Fit a star + waste-heat/IR-excess two-component blackbody model to an SED.

    `delta_bic` is defined as `single_fit.bic - two_component.bic`, so positive values
    (conventionally > 10) indicate strong statistical preference for the IR component.
    """
    if sed.n_bands < 4:
        raise ValueError(
            f"Need at least 4 photometric bands to fit a two-component blackbody, got {sed.n_bands}"
        )

    wl = sed.wavelengths_um
    flux = sed.fluxes_jy
    err = sed.flux_errs_jy

    base_fit = single_fit or fit_single_blackbody(sed, teff_bounds=star_teff_bounds)

    # Seed stellar component using short-wavelength points (< 3.5 um) when available
    short_pts = tuple(pt for pt in sed.points if pt.wavelength_um < 3.5)
    if len(short_pts) >= 2:
        short_sed = Sed(
            source_id=sed.source_id,
            points=short_pts,
            distance_pc=sed.distance_pc,
            distance_err_pc=sed.distance_err_pc,
        )
        star_seed = fit_single_blackbody(short_sed, teff_bounds=star_teff_bounds)
    else:
        star_seed = base_fit

    lo = np.array(
        [
            math.log10(star_teff_bounds[0]),
            -16.0,
            math.log10(ir_teff_bounds[0]),
            -16.0,
        ],
        dtype=np.float64,
    )
    hi = np.array(
        [
            math.log10(star_teff_bounds[1]),
            -4.0,
            math.log10(ir_teff_bounds[1]),
            -3.0,
        ],
        dtype=np.float64,
    )

    def residuals(params: np.ndarray) -> np.ndarray:
        t_s, th_s, t_ir, th_ir = 10.0**params
        model = blackbody_flux_jy(wl, t_s, th_s) + blackbody_flux_jy(wl, t_ir, th_ir)
        return (flux - model) / err

    # Multi-start over candidate IR temperatures (e.g. 150 K, 300 K, 600 K, 1000 K)
    star_flux_seed = blackbody_flux_jy(wl, star_seed.teff_k, star_seed.angular_radius_rad)
    excess_flux = np.maximum(flux - star_flux_seed, 1e-9)

    best_res = None
    best_cost = float("inf")
    for t_ir_seed in (150.0, 300.0, 600.0, 1000.0):
        if not (ir_teff_bounds[0] < t_ir_seed < ir_teff_bounds[1]):
            continue
        th_ir_seed, _ = _optimal_theta_for_temp(wl, excess_flux, err, t_ir_seed)
        x0 = np.clip(
            np.array(
                [
                    math.log10(star_seed.teff_k),
                    math.log10(star_seed.angular_radius_rad),
                    math.log10(t_ir_seed),
                    math.log10(max(th_ir_seed, 1e-15)),
                ],
                dtype=np.float64,
            ),
            lo + 1e-6,
            hi - 1e-6,
        )
        res = least_squares(residuals, x0, bounds=(lo, hi), method="trf")
        if res.cost < best_cost:
            best_cost = float(res.cost)
            best_res = res

    assert best_res is not None
    star_teff = float(10.0 ** best_res.x[0])
    star_theta = float(10.0 ** best_res.x[1])
    ir_teff = float(10.0 ** best_res.x[2])
    ir_theta = float(10.0 ** best_res.x[3])

    # Ensure the hotter component is labeled as the star
    if ir_teff > star_teff:
        star_teff, ir_teff = ir_teff, star_teff
        star_theta, ir_theta = ir_theta, star_theta

    model_flux = blackbody_flux_jy(wl, star_teff, star_theta) + blackbody_flux_jy(
        wl, ir_teff, ir_theta
    )
    sigma_res = (flux - model_flux) / err
    chi2 = float(np.sum(sigma_res**2))
    n_bands = sed.n_bands
    dof = n_bands - 4
    reduced_chi2 = chi2 / max(dof, 1)
    bic = chi2 + 4.0 * math.log(n_bands)
    delta_bic = base_fit.bic - bic

    # Bolometric flux ratio L_ir / L_star = (theta_ir / theta_star)^2 * (T_ir / T_star)^4
    ir_excess_ratio = ((ir_theta / star_theta) ** 2) * ((ir_teff / star_teff) ** 4)
    gamma_dyson = ir_excess_ratio / (1.0 + ir_excess_ratio)

    star_r, star_l = _radius_and_luminosity(star_teff, star_theta, sed.distance_pc)
    _, ir_l = _radius_and_luminosity(ir_teff, ir_theta, sed.distance_pc)
    residuals_map = {
        pt.band: float(sigma_res[i]) for i, pt in enumerate(sed.points)
    }

    return TwoComponentBlackbodyFit(
        star_teff_k=star_teff,
        star_angular_radius_rad=star_theta,
        star_radius_rsun=star_r,
        star_luminosity_lsun=star_l,
        ir_teff_k=ir_teff,
        ir_angular_radius_rad=ir_theta,
        ir_luminosity_lsun=ir_l,
        gamma_dyson=float(gamma_dyson),
        ir_excess_ratio=float(ir_excess_ratio),
        chi2=chi2,
        reduced_chi2=reduced_chi2,
        dof=dof,
        bic=bic,
        delta_bic=float(delta_bic),
        n_bands=n_bands,
        residuals_sigma=residuals_map,
    )


def ir_excess_significance(
    single_fit: SingleBlackbodyFit,
    *,
    bands: Sequence[str] = ("W3", "W4"),
) -> dict[str, float]:
    """Return signed flux residual significance (in sigma) for requested IR bands."""
    return {
        band: single_fit.residuals_sigma[band]
        for band in bands
        if band in single_fit.residuals_sigma
    }
