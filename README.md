# dose_estimation

a python module to estimate the X-ray dose absorbed by samples (typically electrochemical cells) during X-ray operando experiments

See the dose_estimation.ipynb jupyter notebook on how to use

## White beam (polychromatic) version

`white_beam_dose.py` and `white_beam_dose_estimation.ipynb` estimate the dose and dose rate deposited by a
white/pink beam such as the focused beam of BM32/LaueMAX (ESRF): same Layer/Stacking logic as
`dose_estimation.py`, integrated over the incident spectrum, with the NIST tables of `NIST_xray_data`
(mu/rho for the attenuation, mu_en/rho for the deposited energy, i.e. fluorescence not re-absorbed; the
"all attenuated energy absorbed" convention of the original tool is reported as an upper bound).
Inclined samples (40 deg on LaueMAX), thick-sample depth profiles and map-averaged doses are included.

BM32 spectra are in `data/` (200 mA, S3 0.2 x 0.2 mm): `fitted` = flux calibrated on a Ge pattern with the
EIGER2 (lauequant), `nominal` = pyXRT model; regenerate them with `scripts/make_bm32_spectra.py` (needs pyXRT).
The notebook is built by `scripts/build_white_beam_notebook.py` and needs numpy, scipy, pandas, matplotlib; section 5f
(spread of the absorbed energy around a particle, `energy_spread.py`: electrons and fluorescence, orders of magnitude)
also needs xraylib.
