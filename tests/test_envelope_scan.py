"""The fast upload scan must preserve every single-orientation prediction."""

import numpy as np
import pandas as pd
import pvlib
import pytest

from src.solar import clear_components, poa_from_components


@pytest.mark.parametrize("azimuth", [0, 180])
@pytest.mark.parametrize("tilts", [[0], [0, 10, 45, 80]])
def test_batched_sky_matches_individual_tilts(azimuth, tilts):
    zen = np.array([110, 90.1, 90, 89, 65, 12, 45, 105], dtype=float)
    sp = pd.DataFrame({"zenith": zen, "azimuth": np.linspace(70, 300, len(zen))})
    extra = np.full(len(zen), 1370.0)
    doy = np.arange(len(zen)) + 1
    with np.errstate(divide="raise"):
        components = clear_components(sp, 0.0, 3.0, extra)
        batch = poa_from_components(*components, sp, np.array(tilts)[:, None], azimuth, doy)
    assert batch.shape == (len(tilts), len(zen))
    assert np.all(batch[:, zen > 90] == 0)
    am = pvlib.atmosphere.get_relative_airmass(zen)
    absolute = pvlib.atmosphere.get_absolute_airmass(am, pvlib.atmosphere.alt2pres(0.0))
    with np.errstate(divide="ignore"):
        old = pvlib.clearsky.ineichen(zen, absolute, 3.0, altitude=0.0, dni_extra=extra)
    for tilt, row in zip(tilts, batch):
        single = poa_from_components(old["ghi"], old["dni"], old["dhi"], sp, tilt, azimuth, doy)
        np.testing.assert_allclose(row, single, rtol=1e-12, atol=1e-12)


def test_all_night_returns_zero_without_dividing():
    sp = pd.DataFrame({"zenith": [91.0, 140.0]})
    with np.errstate(all="raise"):
        assert not np.any(clear_components(sp, 0.0, 3.0, np.ones(2)))
