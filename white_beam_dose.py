# -*- coding: utf-8 -*-
"""
Dose and dose rate deposited by a polychromatic ("white" or "pink") X-ray beam,
such as the focused white beam of BM32/LaueMAX (ESRF).

White-beam counterpart of ``dose_estimation.py``: same Layer / Stacking logic,
but the beam is a spectrum Phi(E) (photons/s/eV) and every quantity is integrated
over it.  The attenuation data are the NIST tables stored in ``NIST_xray_data``
(Hubbell & Seltzer, NISTIR 5632), which cover 1 keV - 20 MeV, so no download is
needed and the whole white-beam band (up to ~40 keV) is covered.

Physics (first level)
---------------------
For a layer of path length L along the beam (thickness / sin(incidence)), with an
effective linear attenuation coefficient mu(E) = sum_i v_i rho_i (mu/rho)_i(E)
(volume fractions v_i: solid 1 - porosity, liquid porosity), the energy deposited
per second in component i is

    P_i = int Phi_in(E) E [v_i rho_i (mu_en/rho)_i(E) / mu(E)] [1 - exp(-mu(E) L)] dE

and its dose rate is P_i / (rho_i v_i A L), A being the beam cross-section.

* ``mu_en`` (mass energy-absorption coefficient) is the default: the photo- and
  Compton electrons deposit their energy locally, while fluorescence and
  scattered photons escape (no re-absorption of the fluorescence).
* ``mu`` (total attenuation, the convention of ``dose_estimation.py``) counts every
  removed photon as fully absorbed: an upper bound, also reported.
* The beam is attenuated by mu (total), which is what sets the spectrum reaching
  the next layers.

In the thin-layer limit both reduce to  dD/dt = (1/A) int Phi(E) E (mu_en/rho) dE,
independent of the incidence angle; at a depth z of a thick sample the same
integral is taken with Phi(E) exp(-mu(E) z / sin(incidence)).

Caveats: the dose is averaged over the beam cross-section A (``shape="gaussian"``
gives the peak value of a Gaussian beam of the given FWHMs, i.e. A = 1.133 W H).
For a sub-micrometre beam the photo-electrons (ranges of ~1-10 um at 10-30 keV)
carry the energy out of the illuminated volume, so the local dose is an upper
value; the dose averaged over a scanned map (``map_dose``) is robust.

Units: energies in keV, flux in photons/s/eV, beam sizes in um, thicknesses in mm,
densities in g/cm3, doses in Gy (J/kg) unless stated.

2026-12, S. Tardif with Claude (Anthropic)
"""

import glob
import os
import re

import numpy as np
import pandas as pd

try:
    from numpy import trapezoid
except ImportError:  # numpy < 2
    from numpy import trapz as trapezoid

HERE = os.path.dirname(os.path.abspath(__file__))
KEV = 1.602176634e-16  # J/keV
NA = 6.02214076e23

ELEMENTS = pd.read_csv(os.path.join(HERE, "molw.dat"), skiprows=3)


# ----------------------------------------------------------------------------
# NIST attenuation tables
# ----------------------------------------------------------------------------

_NIST_CACHE = {}


def nist_table(Z):
    """(E_keV, mu/rho, mu_en/rho) of element Z from NIST_xray_data, edges made strictly increasing."""
    Z = int(Z)
    if Z not in _NIST_CACHE:
        files = glob.glob(os.path.join(HERE, "NIST_xray_data", f"nist_xray_data_Z{Z:02d}_*.dat"))
        if not files:
            raise ValueError(f"no NIST table for Z = {Z}")
        rows = []
        with open(files[0], encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                rows.append([float(x) for x in line.split()[-3:]])
        d = np.array(rows)
        e = d[:, 0] * 1e3  # MeV -> keV
        # at an absorption edge the table repeats (or nearly repeats) the energy:
        # move the lower point just below so that interpolation is one-sided
        for i in range(1, len(e)):
            if e[i] <= e[i - 1] * (1 + 1e-9):
                e[i - 1] = e[i] * (1 - 1e-7)
        _NIST_CACHE[Z] = (e, d[:, 1], d[:, 2])
    return _NIST_CACHE[Z]


def _loglog(e, x, y):
    return np.exp(np.interp(np.log(e), np.log(x), np.log(y)))


def element_mu_rho(Z, energies_kev, kind="mu_en"):
    """Mass attenuation ('mu') or energy-absorption ('mu_en') coefficient of element Z, cm2/g."""
    e, mu, mu_en = nist_table(Z)
    return _loglog(np.asarray(energies_kev, float), e, mu_en if kind == "mu_en" else mu)


def parse_formula(formula):
    """'LiNi0.8Mn0.1Co0.1O2' -> [('Li', 1.0), ('Ni', 0.8), ...] (no parentheses)."""
    out = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", formula)
    if not out or "".join(s + n for s, n in out) != formula.replace(" ", ""):
        raise ValueError(f"cannot read formula {formula!r}")
    return [(s, float(n) if n else 1.0) for s, n in out]


class WBMaterial:
    """Homogeneous material from a chemical formula and a density (g/cm3)."""

    def __init__(self, formula, density, name=None):
        self.formula = formula
        self.density = float(density)
        self.name = name or formula
        comp = []
        for sym, n in parse_formula(formula):
            row = ELEMENTS.loc[ELEMENTS["symbol"] == sym]
            if row.empty:
                raise ValueError(f"unknown element {sym}")
            comp.append((int(row["atomic_number"].values[0]), float(row["molecular_weight"].values[0]), n))
        m = sum(w * n for _, w, n in comp)
        self.molar_mass = m
        self.mass_fractions = {}
        for Z, w, n in comp:
            self.mass_fractions[Z] = self.mass_fractions.get(Z, 0.0) + w * n / m

    def mu_rho(self, energies_kev, kind="mu"):
        """Mixture rule, cm2/g. kind = 'mu' (total attenuation) or 'mu_en' (energy absorption)."""
        return sum(w * element_mu_rho(Z, energies_kev, kind) for Z, w in self.mass_fractions.items())

    def mu_lin(self, energies_kev, kind="mu"):
        """Linear coefficient, 1/cm."""
        return self.density * self.mu_rho(energies_kev, kind)

    def atten_length_um(self, energies_kev):
        return 1e4 / self.mu_lin(energies_kev)

    def __repr__(self):
        return f"WBMaterial({self.name}: {self.formula}, {self.density} g/cm3)"


# ----------------------------------------------------------------------------
# Beam
# ----------------------------------------------------------------------------

class WhiteBeam:
    """Polychromatic beam just before the sample.

    energies_kev, flux_per_ev : spectrum (photons/s/eV, integrated over the beam)
    beam_width_um, beam_height_um : size (FWHM for shape='gaussian', full size for 'rectangular')
    exposure : s
    shape : 'rectangular' (uniform, as in dose_estimation.py) or 'gaussian' (peak value)
    """

    def __init__(self, energies_kev, flux_per_ev, beam_width_um, beam_height_um, exposure=1.0,
                 shape="rectangular", label=""):
        self.energies_kev = np.asarray(energies_kev, float)
        self.flux_per_ev = np.asarray(flux_per_ev, float)
        self.beam_width_um = float(beam_width_um)
        self.beam_height_um = float(beam_height_um)
        self.exposure = float(exposure)
        if shape not in ("rectangular", "gaussian"):
            raise ValueError("shape must be 'rectangular' or 'gaussian'")
        self.shape = shape
        self.label = label

    @classmethod
    def from_csv(cls, path, beam_width_um, beam_height_um, exposure=1.0, shape="rectangular", scale=1.0):
        d = np.loadtxt(path, delimiter=",", comments="#")
        return cls(d[:, 0], d[:, 1] * scale, beam_width_um, beam_height_um, exposure, shape,
                   label=os.path.basename(str(path)))

    @classmethod
    def monochromatic(cls, energy_kev, photon_flux, beam_width_um, beam_height_um, exposure=1.0,
                      shape="rectangular", rel_width=1e-4):
        """Narrow-band beam (for comparison with dose_estimation.py)."""
        e = energy_kev * (1 + np.linspace(-rel_width, rel_width, 21))
        f = np.ones_like(e)
        f *= photon_flux / trapezoid(f, e * 1e3)
        return cls(e, f, beam_width_um, beam_height_um, exposure, shape, label=f"{energy_kev} keV mono")

    def copy_with(self, flux_per_ev):
        return WhiteBeam(self.energies_kev, flux_per_ev, self.beam_width_um, self.beam_height_um,
                         self.exposure, self.shape, self.label)

    # area normal to the beam
    @property
    def area_cm2(self):
        f = 2 * np.pi / (8 * np.log(2)) if self.shape == "gaussian" else 1.0  # 1.133 for a Gaussian
        return f * self.beam_width_um * self.beam_height_um * 1e-8

    def total_flux(self):
        return float(trapezoid(self.flux_per_ev, self.energies_kev * 1e3))

    def power_w(self):
        return float(trapezoid(self.flux_per_ev * self.energies_kev * KEV, self.energies_kev * 1e3))

    def mean_energy(self):
        return float(trapezoid(self.flux_per_ev * self.energies_kev, self.energies_kev)
                     / trapezoid(self.flux_per_ev, self.energies_kev))

    def scaled(self, factor):
        return self.copy_with(self.flux_per_ev * factor)

    def filtered(self, material, thickness_um):
        """Insert an absorber (attenuator, window, Be dome, ...) upstream of the sample."""
        return self.copy_with(self.flux_per_ev * np.exp(-material.mu_lin(self.energies_kev) * thickness_um * 1e-4))

    def summary(self):
        return (f"{self.label}: {self.total_flux():.3e} ph/s, <E> = {self.mean_energy():.2f} keV, "
                f"{self.power_w() * 1e3:.2f} mW, {self.shape} {self.beam_width_um:g} x {self.beam_height_um:g} um2, "
                f"exposure {self.exposure:g} s")


# ----------------------------------------------------------------------------
# Thick (semi-infinite) sample
# ----------------------------------------------------------------------------

def dose_rate_at_depth(material, beam, depth_um, incidence_deg=90.0, kind="mu_en"):
    """Dose rate (Gy/s) at depth(s) below the surface (measured normal to it) of a thick sample."""
    e = beam.energies_kev
    mu = material.mu_lin(e)  # 1/cm
    k = material.mu_rho(e, kind)  # cm2/g
    z = np.atleast_1d(np.asarray(depth_um, float))[:, None] * 1e-4 / np.sin(np.radians(incidence_deg))
    integrand = beam.flux_per_ev * e * KEV * k * np.exp(-mu * z)  # W/g/eV per cm2 of beam
    out = trapezoid(integrand, e * 1e3, axis=1) / beam.area_cm2 * 1e3  # J/kg/s
    return out if np.ndim(depth_um) else float(out[0])


def surface_dose_rate(material, beam, kind="mu_en"):
    """Dose rate (Gy/s) at the entrance surface; independent of the incidence angle."""
    return dose_rate_at_depth(material, beam, 0.0, kind=kind)


def absorbed_energy_spectrum(material, beam, thickness_um=None, incidence_deg=90.0, kind="mu_en"):
    """Deposited power per eV (W/eV) vs energy: which part of the spectrum makes the dose.

    thickness_um = None: thin-layer value per um of path (W/eV/um).
    """
    e = beam.energies_kev
    k = material.mu_lin(e, kind)
    if thickness_um is None:
        return beam.flux_per_ev * e * KEV * k * 1e-4
    mu = material.mu_lin(e)
    L = thickness_um * 1e-4 / np.sin(np.radians(incidence_deg))
    return beam.flux_per_ev * e * KEV * k / mu * (1 - np.exp(-mu * L))


# ----------------------------------------------------------------------------
# Layers and stackings (same logic as dose_estimation.py)
# ----------------------------------------------------------------------------

class WBLayer:
    """Solid material with a porosity filled by a liquid (either may be None if porosity is 0 or 1).

    thickness in mm, measured normal to the layer.
    """

    def __init__(self, name, solidMaterial, liquidMaterial, thickness, porosity=0.0):
        self.name = name
        self.thickness = float(thickness)
        self.porosity = float(porosity)
        self.solidMaterial = solidMaterial if self.porosity < 1 else None
        self.liquidMaterial = liquidMaterial if self.porosity > 0 else None
        if self.porosity < 1 and solidMaterial is None or self.porosity > 0 and liquidMaterial is None:
            raise ValueError(f"{name}: a material is missing for porosity {porosity}")

    def components(self):
        out = []
        if self.solidMaterial is not None:
            out.append((self.solidMaterial, 1 - self.porosity))
        if self.liquidMaterial is not None:
            out.append((self.liquidMaterial, self.porosity))
        return out

    def get_transmission(self, beam, incidence_deg=90.0):
        """Absorbed power and dose in each component; returns the transmitted WhiteBeam."""
        e = beam.energies_kev
        L_cm = self.thickness * 0.1 / np.sin(np.radians(incidence_deg))  # path along the beam
        self.path_um = L_cm * 1e4
        self.probedVolume = beam.area_cm2 * L_cm  # cm3
        comps = self.components()
        mu_ef = sum(v * m.mu_lin(e) for m, v in comps)  # 1/cm
        att = 1 - np.exp(-mu_ef * L_cm)
        energy_flux = beam.flux_per_ev * e * KEV  # W/eV
        self.incidentPower = beam.power_w()
        self.results = []
        for m, v in comps:
            mass_kg = m.density * v * self.probedVolume * 1e-3
            res = dict(layer=self.name, material=m.name, volume_fraction=v, density=m.density,
                       path_um=self.path_um, probed_mass_kg=mass_kg)
            for kind in ("mu_en", "mu"):
                frac = v * m.mu_lin(e, kind) / mu_ef * att
                p = float(trapezoid(energy_flux * frac, e * 1e3))  # W
                res[f"absorbed_power_W_{kind}"] = p
                res[f"absorbed_fraction_{kind}"] = p / self.incidentPower
                res[f"dose_rate_Gy_s_{kind}"] = p / mass_kg
                res[f"dose_Gy_{kind}"] = p / mass_kg * beam.exposure
            m.wb = res  # also attached to the material, as in dose_estimation.py
            self.results.append(res)
        self.transmittedBeam = beam.copy_with(beam.flux_per_ev * np.exp(-mu_ef * L_cm))
        return self.transmittedBeam


class WBStacking:
    """List of WBLayer, first one upstream; incidence_deg is the angle between beam and layers."""

    def __init__(self, layerList, incidence_deg=90.0):
        if len(set(layerList)) != len(layerList):
            raise ValueError("each layer can be used only once")
        self.layers = layerList
        self.incidence_deg = incidence_deg

    def get_dose(self, beam):
        self.incidentBeam = beam
        b = beam
        for layer in self.layers:
            b = layer.get_transmission(b, self.incidence_deg)
        self.transmittedBeam = b
        return self.table()

    def table(self, units="MGy"):
        f = {"Gy": 1.0, "kGy": 1e-3, "MGy": 1e-6, "GGy": 1e-9}[units]
        df = pd.DataFrame([r for l in self.layers for r in l.results])
        out = pd.DataFrame({
            "layer": df.layer, "material": df.material, "path (um)": df.path_um,
            "absorbed (%)": 100 * df.absorbed_fraction_mu_en,
            f"dose rate ({units}/s)": df.dose_rate_Gy_s_mu_en * f,
            f"dose ({units})": df.dose_Gy_mu_en * f,
            f"dose rate, mu ({units}/s)": df.dose_rate_Gy_s_mu * f,
        })
        return out

    def plot(self, ax=None):
        """Incident spectrum and spectrum transmitted after each layer."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))
        e = self.incidentBeam.energies_kev
        ax.plot(e, self.incidentBeam.flux_per_ev * 1e3, "k", label="incident")
        for l in self.layers:
            ax.plot(e, l.transmittedBeam.flux_per_ev * 1e3, label=f"after {l.name}")
        ax.set_xlabel("photon energy (keV)")
        ax.set_ylabel("flux (photons/s/keV)")
        ax.legend(fontsize="small")
        return ax


# ----------------------------------------------------------------------------
# Scanned maps
# ----------------------------------------------------------------------------

def map_dose(dose_per_point_gy, beam, step_x_um, step_y_um, incidence_deg=90.0, vertical_is_inclined=True):
    """Dose averaged over a raster map (Gy), for a thin layer or the surface of a thick one.

    The energy deposited at one point is spread, on average, over a step area instead
    of the beam footprint.  The footprint on an inclined surface is A / sin(incidence)
    (vertical size elongated when ``vertical_is_inclined``).  Valid for any step,
    as long as the map is larger than the footprint.
    """
    footprint_um2 = beam.area_cm2 * 1e8 / np.sin(np.radians(incidence_deg))
    return dose_per_point_gy * footprint_um2 / (step_x_um * step_y_um)


def bm32_beam(which="fitted", exposure=1.0, current_ma=200.0, shape="gaussian",
              beam_width_um=0.2, beam_height_um=0.3):
    """BM32/LaueMAX focused white beam (S1 0.22 x 0.15, S3 0.2 x 0.2 mm), 200 x 300 nm2 FWHM.

    which = 'fitted'  : flux fitted on the Ge/EIGER2 data (lauequant), lower estimate
            'nominal' : pyXRT, KB 3.0 mrad, ideal mirrors, upper estimate
    """
    name = {"fitted": "bm32_white_beam_fitted_KB3.4mrad_200mA.csv",
            "nominal": "bm32_white_beam_nominal_KB3.0mrad_200mA.csv"}[which]
    b = WhiteBeam.from_csv(os.path.join(HERE, "data", name), beam_width_um, beam_height_um, exposure,
                           shape, scale=current_ma / 200.0)
    b.label = f"BM32 {which} ({current_ma:g} mA)"
    return b


def fmt_gy(x):
    """Engineering format for doses: 2.3e7 -> '23 MGy'."""
    for f, u in ((1e9, "GGy"), (1e6, "MGy"), (1e3, "kGy"), (1, "Gy")):
        if abs(x) >= f:
            return f"{x / f:.3g} {u}"
    return f"{x:.3g} Gy"
