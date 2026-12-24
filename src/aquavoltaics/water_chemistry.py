"""Physical and chemical water-quality equations for solar-covered RAS."""

from __future__ import annotations

from typing import Union

import numpy as np

Numeric = Union[float, np.ndarray]


def dissolved_oxygen_saturation(
    temp_c: Numeric,
    salinity_ppt: Numeric = 0.0,
) -> Numeric:
    """Calculate dissolved oxygen saturation (mg/L) at 1 atm (Benson & Krause, 1984)."""
    temp_k = np.asarray(temp_c, dtype=float) + 273.15
    salinity = np.asarray(salinity_ppt, dtype=float)

    ln_do_fresh = (
        -139.34411
        + (1.575701e5 / temp_k)
        - (6.642308e7 / (temp_k**2))
        + (1.243800e10 / (temp_k**3))
        - (8.621949e11 / (temp_k**4))
    )
    do_fresh = np.exp(ln_do_fresh)

    salinity_factor = np.exp(
        -salinity
        * (0.017674 - (10.754 / temp_k) + (2140.7 / (temp_k**2)))
    )
    result = do_fresh * salinity_factor
    return float(result) if np.ndim(result) == 0 else result


def do_percent_saturation(
    do_mg_l: Numeric,
    temp_c: Numeric,
    salinity_ppt: Numeric = 0.0,
) -> Numeric:
    """Convert raw dissolved oxygen (mg/L) to percent saturation (%)."""
    do_sat = dissolved_oxygen_saturation(temp_c=temp_c, salinity_ppt=salinity_ppt)
    result = (np.asarray(do_mg_l, dtype=float) / do_sat) * 100.0
    return float(result) if np.ndim(result) == 0 else result


def unionized_ammonia_mg_l(
    tan_mg_l: Numeric,
    temp_c: Numeric,
    ph: Numeric,
    salinity_ppt: Numeric = 0.0,
) -> Numeric:
    """Calculate toxic unionized ammonia NH3-N (mg/L) from TAN (Emerson et al., 1975 + ionic correction)."""
    temp_k = np.asarray(temp_c, dtype=float) + 273.15
    ph_arr = np.asarray(ph, dtype=float)
    salinity = np.asarray(salinity_ppt, dtype=float)
    tan = np.asarray(tan_mg_l, dtype=float)

    ionic_strength = (19.9273 * salinity) / (1000.0 - 1.005109 * salinity)
    pka = 0.09018 + (2729.92 / temp_k) + (0.1552 * ionic_strength)

    fraction_nh3 = 1.0 / (1.0 + 10.0 ** (pka - ph_arr))
    result = tan * fraction_nh3
    return float(result) if np.ndim(result) == 0 else result


def salinity_to_ec_ms_cm(
    salinity_ppt: Numeric,
    temp_c: Numeric = 25.0,
) -> Numeric:
    """Approximate electrical conductivity (mS/cm) from salinity (ppt) and temperature (C)."""
    salinity = np.asarray(salinity_ppt, dtype=float)
    temp = np.asarray(temp_c, dtype=float)
    # ~1.56 mS/cm per ppt at 25C with ~2% temperature compensation per C
    ec_25 = 0.45 + salinity * 1.56
    result = ec_25 * (1.0 + 0.02 * (temp - 25.0))
    return float(result) if np.ndim(result) == 0 else result
