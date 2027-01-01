# bluedwarf

Searching 2027-era public-domain astrophysics and cosmology datasets for **Out-of-Context Objects (OOCOs)**—astrophysical remnants that should not yet exist in a ~13.8 Gyr universe, alongside potential signatures of astroengineering and Kardashev Type II–III civilisations.

## Target Classes & Live Survey Summary

All four OOCO search tracks are implemented, unit-tested, and verified against live **ESA Gaia DR3**, **2MASS (PSC & XSC)**, **AllWISE**, and **CatWISE2020** TAP archives (see [docs/ooco_survey_report.md](docs/ooco_survey_report.md) for full results):

- **Blue Dwarfs** (`blue-dwarf`): Theoretical trillion-year evolved low-mass stars (Laughlin, Bodenheimer & Adams 1997) sitting in the subluminous gap between the FGK Main Sequence and White Dwarf cooling sequence. Live 300 pc 10-band census vetted **739** Blue-Gap stars, blind-recovered cataclysmic variables *VV Puppis* & *ASASSN-14ag*, and set a 95% CL limit of $\rho_{\rm BD} < 4.41 \times 10^{-8}\,\text{pc}^{-3}$.
- **Black Dwarfs** (`black-dwarf`): Ultra-cooled degenerate remnants below the ~13.8 Gyr cooling floor ($T_{\rm eff} \lesssim 3000\,\text{K}$, $R \le 0.04\,R_\odot$). Live 100 pc Gaia + 2MASS/AllWISE census vetted **500** ultra-faint objects ($\rho < 1.15 \times 10^{-6}\,\text{pc}^{-3}$), paired with a high-latitude **CatWISE2020** optical-dropout mover search (9 high-PM cold dropouts in COSMOS & Lockman Hole).
- **Dyson Swarms / Kardashev Type II** (`dyson-swarm`): Project-Hephaistos-style 10-band Gaia × 2MASS × AllWISE two-component (`Star + Waste-Heat Shell`) SED pipeline with automated Galactic-plane and nearby star-forming region (SFR) vetting. Live 150 pc census vetted **450** stars (catching 49 YSOs across 6 SFRs) and blind-recovered benchmark IR-excess star *IRAS F15452−0120* (`Gaia DR3 4404112795931977984`) among 11 clean survivors.
- **Kardashev Type III / Extragalactic** (`kardashev-iii`): Ğ-HAT / AGENT extragalactic mid-IR waste-heat pipeline combining 2MASS Extended Source Catalog (`fp_xsc`) galaxies with AllWISE. Live 4-cluster survey (**410** galaxies across Coma, Leo I, Virgo, and Fornax) confirmed 0 galaxies above $\gamma = 0.85$.

## Repository Layout

```text
bluedwarf/
├── pyproject.toml              # Project metadata, dependencies, & `bluedwarf` CLI entry point
├── docs/
│   └── ooco_survey_report.md   # Full live 4-class OOCO survey report & upper limits
├── src/bluedwarf/
│   ├── targets.py              # OOCO target taxonomy and observable signatures
│   ├── cli.py                  # `bluedwarf` CLI (`targets`, `run`, `limits`, `cache`)
│   ├── catalogs/               # IVOA TAP client, Gaia DR3/DR4, 2MASS PSC/XSC, WISE, SIMBAD, sky xmatch
│   ├── sed/                    # 10-band Vega photometry, 1- & 2-component blackbody fitting
│   ├── pipelines/              # Blue/Black Dwarf, CatWISE dropout, Dyson Swarm, K-III, & tiled census runners
│   └── analysis/               # Exact Poisson upper limits & exponential-disk effective survey volumes
├── notebooks/
│   ├── 01_ooco_survey_exploration.ipynb   # Live HR diagram, SED diagnostics, & synthetic OOCO overlays
│   ├── 02_full_sky_ooco_census.ipynb      # Full-sky Mollweide atlas, 95% CL limits, K-III & Dyson plots
│   └── 03_warwick1_discovery_dossier.ipynb # Fictional Blue Dwarf (*Warwick-1*) forensic discovery dossier
├── data/                       # Local Parquet TAP caches (gitignored)
└── tests/                      # Automated unit & optional live integration tests
```

## Quick Start

This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management.

```bash
# Install dependencies and create .venv
uv sync

# Run unit tests & lint checks
uv run pytest
uv run ruff check .

# Run CLI commands
uv run bluedwarf targets
uv run bluedwarf limits --target blue-dwarf --detections 0 --max-dist-pc 300
uv run bluedwarf cache
uv run bluedwarf run blue-dwarf --max-dist-pc 100 --out data/blue_candidates.parquet

# Explore rendered notebooks in JupyterLab
uv run jupyter lab
```
