# bluedwarf

Searching 2027-era public-domain astrophysics and cosmology datasets for **Out-of-Context Objects (OOCOs)**—astrophysical remnants that should not yet exist in a ~13.8 Gyr universe, alongside potential signatures of astroengineering and Kardashev Type II–III civilisations.

## Target Classes

- **Blue Dwarfs**: Theoretical late-stage evolutionary phase of low-mass M dwarfs (which have main-sequence lifetimes of trillions of years under standard stellar evolution). Observable as anomalously hot, compact, low-mass, high-gravity stars off the standard Main Sequence / subdwarf loci.
- **Black Dwarfs**: Fully cooled degenerate white dwarf remnants well below the cooling limit expected for the age of the universe (~13.8 Gyr). Potentially detectable via high proper motion, extreme faintness/cold temperatures, infrared/sub-mm anomalies, or gravitational microlensing.
- **Dyson Swarms & Kardashev Type II Signatures**: Partial or complete stellar megastructures reprocessing starlight into mid-to-far infrared waste heat (e.g., anomalous WISE/SPHEREx IR excess paired with optical dimming, unusual SEDs, or non-Keplerian transit/variability signatures).
- **Kardashev Type III & Extragalactic Anomalies**: Galaxy-scale waste-heat excess, missing optical starlight relative to dynamical mass, or anomalous mid-IR/optical luminosity ratios across large extragalactic surveys.

## Candidate Public Datasets (2027-Era & Legacy)

- **Astrometry & Photometry**: Gaia (DR3 / DR4), Vera C. Rubin Observatory (LSST), Pan-STARRS, 2MASS, Legacy Surveys
- **Infrared & Spectroscopy**: WISE / AllWISE / CatWISE / unWISE, SPHEREx, Euclid, Roman, JWST public archives, SDSS / DESI
- **Multi-wavelength & Radio / Sub-mm**: VLASS, LOFAR, ASKAP/EMU, Planck, ACT/SPT

## Repository Layout

```text
bluedwarf/
├── pyproject.toml          # Project metadata and dependencies (managed with uv)
├── src/
│   └── bluedwarf/
│       ├── targets.py      # OOCO target taxonomy and observable signatures
│       ├── catalogs/       # VO / TAP / ADQL catalog query adapters
│       ├── sed/            # SED construction, blackbody & IR-excess modeling
│       └── pipelines/      # Candidate filtering and anomaly detection pipelines
├── notebooks/              # Exploratory analysis & visualization notebooks
├── data/                   # Local catalog caches and outputs (gitignored)
└── tests/                  # Automated tests
```

## Quick Start

This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management.

```bash
# Install dependencies and create .venv
uv sync

# Run tests
uv run pytest

# Lint / format check
uv run ruff check .

# Launch JupyterLab
uv run jupyter lab
```
