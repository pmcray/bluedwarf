"""Taxonomy of Out-of-Context Object (OOCO) search targets."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TargetClass:
    """Definition of an astrophysical or technosignature search target class."""

    slug: str
    name: str
    summary: str
    key_signatures: tuple[str, ...]
    primary_surveys: tuple[str, ...]


DEFAULT_TARGETS: dict[str, TargetClass] = {
    "blue-dwarf": TargetClass(
        slug="blue-dwarf",
        name="Blue Dwarf",
        summary=(
            "Theoretical late-stage, fully convective low-mass star evolving off the M-dwarf "
            "main sequence after trillions of years—impossible under standard ~13.8 Gyr cosmology."
        ),
        key_signatures=(
            "Anomalous position on the Gaia Hertzsprung-Russell diagram (hotter and denser than "
            "standard low-mass main-sequence stars)",
            "Low mass paired with elevated effective temperature and high surface gravity",
            "Extreme helium-enriched or peculiar atmospheric spectra",
        ),
        primary_surveys=("Gaia DR3/DR4", "DESI", "SDSS", "Rubin/LSST", "Euclid"),
    ),
    "black-dwarf": TargetClass(
        slug="black-dwarf",
        name="Black Dwarf",
        summary=(
            "Degenerate white dwarf remnant cooled well below the minimum temperature expected "
            "for the current age of the universe."
        ),
        key_signatures=(
            "Extremely low luminosity and ultra-cold effective temperature (< ~3000 K to ~100 K)",
            "High proper motion with negligible optical counterpart",
            "Astrometric or photometric microlensing by dark stellar-mass compact objects",
        ),
        primary_surveys=("Gaia DR4", "Rubin/LSST", "CatWISE", "SPHEREx", "Roman", "JWST"),
    ),
    "dyson-swarm": TargetClass(
        slug="dyson-swarm",
        name="Dyson Swarm / Kardashev Type II",
        summary=(
            "Partial or complete circumstellar energy-harvesting megastructure reprocessing "
            "starlight into mid-to-far infrared waste heat."
        ),
        key_signatures=(
            "Significant mid-infrared excess (100-1000 K blackbody component) without dust/disk "
            "or background-galaxy contamination",
            "Optical flux deficit relative to bolometric luminosity or astrometric mass",
            "Aperiodic, asymmetric, or deeply structured non-Keplerian light-curve dips",
        ),
        primary_surveys=(
            "Gaia DR3/DR4",
            "AllWISE/CatWISE/unWISE",
            "2MASS",
            "SPHEREx",
            "Rubin/LSST",
            "Pan-STARRS",
        ),
    ),
    "kardashev-iii": TargetClass(
        slug="kardashev-iii",
        name="Kardashev Type III / Extragalactic Engineering",
        summary=(
            "Galaxy-scale astroengineering manifesting as anomalous waste-heat emission, "
            "missing starlight, or large-scale structural anomalies."
        ),
        key_signatures=(
            "Extreme mid-IR to optical luminosity ratio inconsistent with starburst/AGN models",
            "Anomalous dark regions or missing stellar luminosity relative to dynamical mass",
            "Unusual radio/IR correlation outliers in wide-field extragalactic surveys",
        ),
        primary_surveys=("AllWISE/unWISE", "Euclid", "SPHEREx", "DESI", "Rubin/LSST", "VLASS"),
    ),
}
