"""Optional live TAP archive integration tests (skipped by default; run with `-m live`)."""

from __future__ import annotations

import pytest

from bluedwarf.catalogs import GaiaCatalog, TmassCatalog, WiseCatalog
from bluedwarf.sed import Sed, fit_single_blackbody


@pytest.mark.live
def test_live_gaia_tmass_allwise_and_irsa_smoke() -> None:
    gaia = GaiaCatalog(release="gaiadr3")
    df = gaia.tmass_allwise_crossmatch(
        limit=3,
        min_parallax_mas=50.0,
        min_parallax_over_error=20.0,
        require_2mass=True,
        cache=False,
    )
    assert not df.is_empty()
    sed = Sed.from_mapping(df.row(0, named=True))
    assert sed.n_bands >= 6
    fit = fit_single_blackbody(sed)
    assert 2000.0 < fit.teff_k < 20000.0

    tmass = TmassCatalog()
    xsc = tmass.xsc_cone_search(187.7, 12.39, 0.3, limit=3, cache=False)
    assert not xsc.is_empty()

    wise = WiseCatalog()
    aw = wise.allwise_cone_search(269.452, 4.693, 0.1, limit=3, cache=False)
    assert not aw.is_empty()
