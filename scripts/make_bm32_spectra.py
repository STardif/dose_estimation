"""Write the BM32 (LaueMAX) white-beam spectra used by white_beam_dose.ipynb.

Needs pyXRT (https://github.com/STardif/pyXRT): set PYXRT_PATH or pass its folder
as the first argument.  The CSV files are stored in data/ so that the notebook
runs without pyXRT.

Two spectra, both for 200 mA, S1 = 0.22 x 0.15 mm, S3 = 0.2 x 0.2 mm:

* nominal : pyXRT BM32_WHITE_BEAM with the KB grazing angles at 3.0 mrad (ideal mirrors).
* fitted  : shape for an effective KB angle of 3.4 mrad, scaled to the flux found by
            fitting the Ge reference pattern recorded with the EIGER2 (lauequant,
            notebook 02, scan of 12 Nov 2026): k x flux = 7.2e11 ph/s at 193 mA.
            k also contains the detector efficiency, so this is a lower estimate of
            the flux, the nominal spectrum an upper one.

Usage:  python scripts/make_bm32_spectra.py [/path/to/pyXRT]
"""
import os
import sys
from pathlib import Path

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PYXRT_PATH")
if path:
    sys.path.insert(0, path)
import xrf_beamline as xb  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)
E = np.arange(3.0, 60.0, 0.02)
SLITS = dict(vg1=0.22, hg1=0.15, vg3=0.2, hg3=0.2, current_a=0.2)

FIT_FLUX_PH_S = 7.2e11      # lauequant notebook 02: k x flux at the sample
FIT_CURRENT_MA = 193.0
FIT_KB_MRAD = 3.4


def write(name, flux, header):
    tot = np.trapezoid(flux, E * 1e3)
    mean = np.trapezoid(flux * E, E) / np.trapezoid(flux, E)
    power_mw = np.trapezoid(flux * E, E * 1e3) * 1.602176634e-16 * 1e3
    head = (f"{header}\ntotal flux {tot:.4e} ph/s, mean energy {mean:.3f} keV, power {power_mw:.3f} mW\n"
            "energy_keV,flux_photons_per_s_per_eV")
    np.savetxt(OUT / name, np.c_[E, flux], delimiter=",", header=head, fmt="%.6e")
    print(f"{name}: {tot:.3e} ph/s, <E> = {mean:.2f} keV, {power_mw:.2f} mW")


bl = xb.BM32_WHITE_BEAM(kbv_angle_mrad=3.0, kbh_angle_mrad=3.0, **SLITS)
write("bm32_white_beam_nominal_KB3.0mrad_200mA.csv", bl.photon_flux(E),
      "BM32 LaueMAX white beam at the sample, pyXRT BM32_WHITE_BEAM(vg1=0.22, hg1=0.15, vg3=0.2, hg3=0.2, "
      "current_a=0.2), KB 3.0 mrad, ideal mirrors (nominal, upper estimate)")

bl = xb.BM32_WHITE_BEAM(kbv_angle_mrad=FIT_KB_MRAD, kbh_angle_mrad=FIT_KB_MRAD, **SLITS)
f = bl.photon_flux(E)
target = FIT_FLUX_PH_S * 200.0 / FIT_CURRENT_MA
f *= target / np.trapezoid(f, E * 1e3)
write("bm32_white_beam_fitted_KB3.4mrad_200mA.csv", f,
      f"BM32 LaueMAX white beam at the sample: pyXRT shape for an effective KB angle of {FIT_KB_MRAD} mrad, "
      f"scaled to {FIT_FLUX_PH_S:.2e} ph/s at {FIT_CURRENT_MA:.0f} mA (lauequant Ge/EIGER2 fit), here at 200 mA")
