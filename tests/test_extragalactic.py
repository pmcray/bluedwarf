"""Unit tests for the Kardashev Type III / extragalactic waste-heat pipeline."""

from __future__ import annotations

import math

import polars as pl

from bluedwarf.pipelines.extragalactic import (
    select_kardashev_iii_candidates,
    synthesize_k3_galaxy_row,
)


def test_select_kardashev_iii_candidates_separates_normal_agn_and_k3() -> None:
    normal_elliptical = synthesize_k3_galaxy_row(
        designation="GAL_ELLIPTICAL", star_teff_k=4200.0, ir_teff_k=250.0, gamma=0.01
    )
    k3_candidate = synthesize_k3_galaxy_row(
        designation="GAL_K3_55PCT", star_teff_k=4200.0, ir_teff_k=260.0, gamma=0.55
    )
    agn_galaxy = dict(k3_candidate)
    agn_galaxy["designation"] = "GAL_AGN"
    # Push W1 - W2 into Stern+2012 AGN wedge (>= 0.8 mag)
    agn_galaxy["w2mpro"] = float(agn_galaxy["w1mpro"]) - 1.25

    df = pl.DataFrame([normal_elliptical, k3_candidate, agn_galaxy])
    res = select_kardashev_iii_candidates(df, fit_sed=True)

    assert res["designation"][0] == "GAL_K3_55PCT"
    by_id = {r["designation"]: r for r in res.iter_rows(named=True)}

    k3 = by_id["GAL_K3_55PCT"]
    assert k3["galaxy_class"] == "high_gamma_k3_candidate"
    assert k3["contaminant_flags"] == "clean"
    assert math.isclose(k3["k3_gamma"], 0.55, rel_tol=0.10)
    assert math.isclose(k3["k3_ir_teff_k"], 260.0, rel_tol=0.08)
    assert k3["k3_score"] > 0.75

    ell = by_id["GAL_ELLIPTICAL"]
    assert ell["galaxy_class"] == "normal_elliptical_or_spiral"
    assert ell["k3_score"] < k3["k3_score"]

    agn = by_id["GAL_AGN"]
    assert agn["galaxy_class"] == "agn_candidate"
    assert "wise_agn_wedge" in agn["contaminant_flags"]
    assert agn["k3_score"] < k3["k3_score"]
