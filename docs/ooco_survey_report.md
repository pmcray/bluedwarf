# 2027-Era Out-of-Context Object (OOCO) Multi-Survey Report

*Generated from live ESA Gaia DR3, 2MASS (PSC & XSC), AllWISE, and CatWISE2020 TAP archive searches executed with the `bluedwarf` framework.*

---

## Executive Summary

We executed volume-limited, multi-wavelength searches across all four Out-of-Context Object (OOCO) classes defined in `bluedwarf`, combining **ESA Gaia DR3** astrometry/photometry (including `astrophysical_parameters` DSC probabilities and `phot_bp_rp_excess_factor` / `ipd_frac_multi_peak` blend vetting) with **2MASS** ($J, H, K_s$), **AllWISE** ($W1\text{–}W4$), and **CatWISE2020** proper motions:

| Target Class | Survey Footprint & Depth | Raw / Vetted Sample | Clean OOCO Survivors | 95% CL Upper Limit / Key Finding |
|---|---|---:|---:|---|
| **Blue Dwarfs** | Full sky, $d \le 300\,\text{pc}$ (3 shells), 10-band Gaia + 2MASS + AllWISE | 767 / 739 | **0** true single-BB BDs *(3 flagged/CV edge cases)* | $\rho_{\rm BD} < 4.41 \times 10^{-8}\,\text{pc}^{-3}$ ($< 6.78 \times 10^{-7}$ of local M dwarfs); blind-recovered **VV Puppis** & **ASASSN-14ag** |
| **Black Dwarfs (Gaia)** | Full sky, $d \le 100\,\text{pc}$ (2 shells), Gaia + 2MASS + AllWISE | 500 / 500 | **0** multi-band $<2500\,\text{K}$ degenerates | $\rho_{\rm BlackDwarf} < 1.15 \times 10^{-6}\,\text{pc}^{-3}$ ($< 2.56 \times 10^{-4}$ of local WDs) |
| **Black Dwarfs (CatWISE Dropouts)** | High-$|b|$ fields (COSMOS + Lockman Hole, $r = 1.2^\circ$) | 500 / 9 vetted movers | **9** optical-dropout cold movers (6 COSMOS, 3 Lockman) | High-PM ($0.45\text{–}1.23\,''/\text{yr}$, $5\text{–}10.4\sigma$) cold ($W1 - W2 = 0.81\text{–}1.46$) T/Y brown-dwarf / black-dwarf candidates |
| **Dyson Swarms (K-II)** | Full sky, $d \le 150\,\text{pc}$ (3 shells), 10-band Gaia + 2MASS + AllWISE | 450 / 450 | **11** high-$|b|$, non-SFR, 10-band survivors | 49 YSOs caught across 6 nearby SFRs; blind-recovered **IRAS F15452−0120** (`Gaia DR3 4404112795931977984`) at #2 |
| **Kardashev Type III** | 4 nearby galaxy clusters (Coma, Leo I, Virgo, Fornax), 2MASX × AllWISE | 410 matched galaxies | **0** galaxies with $\gamma_{\rm proxy} \ge 0.85$ | 3 Stern+2012 AGN, 11 starburst/ULIRGs, 4 galaxies with $\gamma_{\rm proxy} \in [0.50, 0.76]$, max $\gamma_{\rm proxy} = 0.757$ |

---

## 1. Blue Dwarf Gap Census ($d \le 300\,\text{pc}$)

### Methodology
Under standard stellar evolution (Laughlin, Bodenheimer & Adams 1997), fully convective low-mass red dwarfs ($0.08\text{–}0.25\,M_\odot$) require **1–10 trillion years** to evolve into hot, compact **blue dwarfs** ($T_{\rm eff} \approx 4200\text{–}6800\,\text{K}$, $R \approx 0.08\text{–}0.40\,R_\odot$). On the Gaia DR3 Color-Magnitude Diagram, they occupy the subluminous gap well below the FGK Main Sequence ($\Delta M_{G,\mathrm{MS}} \ge 2.0\,\text{mag}$) and clearly above the White Dwarf cooling sequence ($\Delta M_{G,\mathrm{WD}} \ge 1.2\,\text{mag}$).

Using our 2-stage indexed TAP strategy (Gaia-only HR-gap shell selection followed by primary-key `IN (...)` enrichment against AllWISE, 2MASS, and `gaiadr3.astrophysical_parameters`), we surveyed three shells:
- **0–100 pc**: 167 sources
- **100–200 pc**: 300 sources
- **200–300 pc**: 300 sources

### Findings & Blind Recoveries
Out of **739** filtered Blue-Gap sources:
- **736** were rejected automatically by Gaia `phot_bp_rp_excess_factor` blend/noise flags, `ipd_frac_multi_peak`, elevated `ruwe`, low-mass white dwarf radii ($R \approx 0.020\text{–}0.024\,R_\odot$), or high single-blackbody $\chi^2_\nu$ ($\sim 22\text{–}92$, exposing unresolved **WD + M-dwarf binaries**).
- Only **3** sources passed the loose $\chi^2_\nu < 15$ threshold without explicit contaminant flags—and independent literature cross-checks revealed why none is a Blue Dwarf:

| Gaia DR3 `source_id` | Distance (pc) | $M_G$ | $G_{\rm BP}-G_{\rm RP}$ | Bands | $T_{\rm eff}$ (K) | $R_\star$ ($R_\odot$) | $\chi^2_\nu$ | Identification |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `5719598950133755392` | 135.9 | 10.29 | 0.556 | 6 | 6815 | 0.054 | 11.28 | **VV Puppis** (magnetic cataclysmic variable / AM Her polar) |
| `3071240270519385856` | 182.3 | 9.65 | 0.528 | 8 | 5407 | 0.114 | 13.25 | **ASASSN-14ag** (cataclysmic variable / dwarf nova; Gaia DSC $P_{\rm WD}=0.51$) |
| `3585412761393702784` | 50.6 | 10.87 | 1.185 | 3 | 4828 | 0.084 | 5.50 | Faint optical-only source (no 2MASS/WISE detection; elevated optical $\chi^2_\nu$) |

With **zero** clean multi-band single-blackbody Blue Dwarfs ($\chi^2_\nu < 5$) inside an exponential thin-disk effective volume of $V_{\rm eff}(300\,\text{pc}, h_z=300\,\text{pc}, \epsilon=0.85) = 6.80 \times 10^7\,\text{pc}^3$, we place a 95% CL upper limit of:
$$\rho_{\rm BD} < 4.41 \times 10^{-8}\,\text{pc}^{-3} \quad (< 6.78 \times 10^{-7}\text{ of the local M-dwarf population}).$$

*(For how a genuine fictional Blue Dwarf—**Warwick-1**, $T_{\rm eff} = 5600\,\text{K}$, $R = 0.140\,R_\odot$, $d = 24.5\,\text{pc}$, 10-band $\chi^2_\nu \approx 0.2$—would contrast sharply against this empty desert, see [03_warwick1_discovery_dossier.ipynb](file:///home/pmc/bluedwarf/notebooks/03_warwick1_discovery_dossier.ipynb).)*

---

## 2. Black Dwarf Census ($d \le 100\,\text{pc}$) & CatWISE2020 Optical Dropouts

### Gaia + 2MASS + AllWISE Ultra-Faint Degenerates
Across two parallax shells (`0–50 pc`: 250; `50–100 pc`: 250), **500** ultra-faint nearby objects ($M_G \ge 15.5$ below the M-dwarf main sequence) were enriched with AllWISE and 2MASS photometry.
- Adding the Riello et al. (2021) `phot_bp_rp_excess_factor` filter and IR bands decisively eliminated the faint-BP optical noise artifact that makes ultra-cool L/T brown dwarfs masquerade as $\sim 2700\,\text{K}$ compact degenerates in optical-only fits.
- **26** clean objects are legitimate old white dwarfs above the cosmic cooling floor ($T_{\rm eff} > 3200\,\text{K}$); **0** clean multi-band objects fall below $2500\,\text{K}$ with degenerate radius $R \le 0.04\,R_\odot$, yielding a 95% CL local upper limit of:
$$\rho_{\rm BlackDwarf} < 1.15 \times 10^{-6}\,\text{pc}^{-3} \quad (< 2.56 \times 10^{-4}\text{ of local white dwarfs}).$$

### CatWISE2020 High-Proper-Motion Optical Dropouts
Because truly cold black dwarfs ($T_{\rm eff} \sim 300\text{–}1500\,\text{K}$) are optically invisible to Gaia, we surveyed high-Galactic-latitude CatWISE2020 cones (`cosmos_field`, `lockman_hole`) for clean (`cc_flags = '0000'`) high-proper-motion ($\mu \ge 0.15\,''/\text{yr}$, $\text{PM SNR} \ge 5$) red sources ($W1 - W2 \ge 0.8$) lacking Gaia counterparts within $5''$:
- **COSMOS field**: **6** optical-dropout cold movers (led by `J100440.26+024010.3` at $\mu = 1.06\,''/\text{yr}$, $W1 - W2 = 1.40$, and `J100511.79+021850.7` at $\text{PM SNR} = 10.4\sigma$, $\mu = 0.53\,''/\text{yr}$).
- **Lockman Hole field**: **3** high-PM cold movers (led by `J103714.14+581806.4` at $\mu = 1.23\,''/\text{yr}$, $W1 - W2 = 1.46$, $\text{PM SNR} = 6.7\sigma$).
- Follow-up deep NIR ($J, H, K_s$) imaging / JWST / Roman / SPHEREx spectroscopy is needed to measure physical radii and separate cold T/Y brown dwarfs ($R \sim 0.10\,R_\odot$) from degenerate black dwarfs ($R \sim 0.01\,R_\odot$).

---

## 3. Hephaistos-Grade Dyson Swarm Survey ($d \le 150\,\text{pc}$)

### Methodology & Environmental Vetting
We surveyed three parallax shells (`0–50`, `50–100`, `100–150 pc`; 150 stars/shell = **450** astrometrically clean Gaia × AllWISE mid-IR excess stars with $W1 - W3 \ge 0.6$, `ph_qual LIKE 'AAA%'`, `cc_flags = '0000'`, `ext_flag = 0`), enriched every source with **2MASS $J, H, K_s$** (yielding 10-band SEDs) and `gaiadr3.astrophysical_parameters`, and fit two-component (`Star + Waste-Heat Shell`) blackbody models.

Automated environmental vetting immediately accounted for the vast majority of mid-IR excesses:
- **49 stars** lay inside 6 nearby young star-forming complexes (`upper_scorpius`: 26, `taurus_auriga`: 11, `upper_centaurus_lupus`: 5, `lupus`: 4, `lower_centaurus_crux`: 2, `corona_australis`: 1) — classic YSO/protoplanetary disks.
- **67+ stars** lay within the Galactic-plane crowding/cirrus zone ($|b| < 10^\circ$) or above the Main Sequence (pre-MS/YSO locus).
- **122+ stars** failed the $\Delta\text{BIC} \ge 10$ or W3/W4 excess significance thresholds once anchored by 2MASS NIR photometry.

### Top Clean 10-Band Survivors (11 Total)
Only **11** of 450 stars passed every environmental, astrometric, and 10-band two-component blackbody cut—predominantly M dwarfs mirroring **Project Hephaistos** (Suazo et al. 2024), and **blind-recovering the known benchmark IR-excess star `IRAS F15452−0120` (`Gaia DR3 4404112795931977984`)** at rank #2:

| Rank | Gaia DR3 `source_id` | $d$ (pc) | $b$ (deg) | $W1 - W3$ | $T_\star$ (K) | $T_{\rm ir}$ (K) | $\gamma_{\rm Dyson}$ | $\Delta\text{BIC}$ | Score |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `3210052823251470848` | 135.1 | $-22.5^\circ$ | 2.73 | 2861 | 208 | 11.0% | 179 | 0.964 |
| 2 | `4404112795931977984` *(IRAS F15452−0120)* | 102.5 | $+38.8^\circ$ | 2.48 | 3626 | 144 | 18.2% | 1359 | 0.922 |
| 3 | `4410788034102940288` | 140.9 | $+38.6^\circ$ | 2.03 | 3024 | 360 | 3.5% | 216 | 0.884 |
| 4 | `3507313007364356608` | 105.4 | $+42.9^\circ$ | 1.49 | 3936 | 221 | 1.5% | 618 | 0.858 |
| 5 | `3217098871719453696` | 114.0 | $-19.1^\circ$ | 1.96 | 3216 | 182 | 5.6% | 75 | 0.844 |

As in Project Hephaistos, high-resolution optical/NIR/radio follow-up (e.g., VLASS / Pan-STARRS / JWST / Euclid) is essential to test whether these M-dwarf W3/W4 excesses are chance alignments with distant dusty Hot DOGs or warm circumstellar debris disks.

---

## 4. Kardashev Type III Extragalactic Survey (4 Nearby Clusters)

Cross-matching **2MASS Extended Source Catalog (`fp_xsc`)** galaxies ($K_{\rm ext} \le 13.5$) with **AllWISE** across four nearby galaxy clusters yielded **410** matched galaxies (**Coma**: 159, **Leo I**: 126, **Virgo**: 82, **Fornax**: 43):
- **Galaxy classifications**: 191 normal ellipticals/spirals, 11 starburst/ULIRGs, 3 mid-IR AGN ($W1 - W2 \ge 0.8$, Stern et al. 2012 wedge), and 205 star-forming spirals with elevated 12 $\mu\text{m}$ PAH emission.
- **Empirical Ğ-HAT waste-heat proxy** ($\gamma_{\rm proxy} = L_{\rm MIR} / L_{\rm bol}$): median $= 0.070$, 95th percentile $= 0.369$, maximum $= 0.757$. Only **4 galaxies** exceed $\gamma_{\rm proxy} = 0.50$, and **0 galaxies** reach Griffith et al. (2015)'s $\gamma = 0.85$ Kardashev Type III threshold.

---

## Reproducibility

All survey queries, fits, and notebooks are fully reproducible via the `bluedwarf` CLI and Jupyter notebooks:
- [01_ooco_survey_exploration.ipynb](file:///home/pmc/bluedwarf/notebooks/01_ooco_survey_exploration.ipynb) — Initial Gaia DR3 × AllWISE HR diagram, SED comparisons, and synthetic OOCO overlays
- [02_full_sky_ooco_census.ipynb](file:///home/pmc/bluedwarf/notebooks/02_full_sky_ooco_census.ipynb) — Full-sky Mollweide atlas, 300 pc Blue Dwarf vetting, 95% CL upper limits, K-III galaxy clusters, and 150 pc Dyson vetting
- [03_warwick1_discovery_dossier.ipynb](file:///home/pmc/bluedwarf/notebooks/03_warwick1_discovery_dossier.ipynb) — *Warwick-1* fictional Blue Dwarf forensic discovery dossier
