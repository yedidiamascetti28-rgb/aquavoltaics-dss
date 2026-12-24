"""Unit tests for physical-chemical water quality equations."""

import numpy as np
import pytest

from aquavoltaics.water_chemistry import (
    dissolved_oxygen_saturation,
    do_percent_saturation,
    salinity_to_ec_ms_cm,
    unionized_ammonia_mg_l,
)


def test_do_saturation_freshwater_20c():
    assert dissolved_oxygen_saturation(20.0, 0.0) == pytest.approx(9.09, abs=0.05)


def test_hotter_and_saltier_water_holds_less_oxygen():
    do_cool = dissolved_oxygen_saturation(22.0, 0.0)
    do_hot = dissolved_oxygen_saturation(32.0, 0.0)
    do_brackish = dissolved_oxygen_saturation(22.0, 15.0)
    assert do_hot < do_cool
    assert do_brackish < do_cool


def test_do_percent_saturation_at_equilibrium():
    sat_25 = dissolved_oxygen_saturation(25.0, 2.0)
    assert do_percent_saturation(sat_25, 25.0, 2.0) == pytest.approx(100.0, abs=1e-6)


def test_nh3_rises_sharply_with_ph_and_temp():
    nh3_shaded = unionized_ammonia_mg_l(tan_mg_l=1.5, temp_c=26.0, ph=7.6, salinity_ppt=2.0)
    nh3_unshaded = unionized_ammonia_mg_l(tan_mg_l=1.5, temp_c=33.0, ph=8.8, salinity_ppt=2.0)
    assert nh3_unshaded > nh3_shaded * 10


def test_salinity_to_ec_monotonic():
    assert salinity_to_ec_ms_cm(10.0, 25.0) > salinity_to_ec_ms_cm(2.0, 25.0)


def test_vectorized_numpy_input():
    temps = np.array([20.0, 25.0, 30.0])
    sats = dissolved_oxygen_saturation(temps, 2.0)
    assert sats.shape == (3,)
    assert np.all(np.diff(sats) < 0)
