"""Build white_beam_dose_estimation.ipynb (stored without outputs)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md(r"""# Dose and dose rate in a white beam (BM32 / LaueMAX)

2026-12 — white-beam version of `dose estimation.ipynb` (S. Tardif, T. Jousseaume), module `white_beam_dose.py`.

**What changes with a white beam.** The beam is a spectrum $\Phi(E)$ (photons s$^{-1}$ eV$^{-1}$) instead of one
energy: absorbed powers are integrals over $E$, and the spectrum hardens as it crosses each layer.

**Level of the model (first step).** Only the absorption of the incident beam is counted; fluorescence and
scattered photons leave the sample and are not re-absorbed. The deposited energy therefore uses the mass
*energy-absorption* coefficient $\mu_{en}/\rho$ (NIST, Hubbell & Seltzer), and the beam is attenuated with the total
$\mu$. For a layer of path $L$ along the beam (thickness / $\sin\alpha$, $\alpha$ = incidence angle, 40° on LaueMAX):

$$P_i=\int \Phi_{in}(E)\,E\,\frac{v_i\,\rho_i(\mu_{en}/\rho)_i}{\mu}\left(1-e^{-\mu L}\right)dE,\qquad
\dot D_i=\frac{P_i}{\rho_i v_i A L}$$

which tends, for a thin layer or at the surface of a thick sample, to
$\dot D = \frac{1}{A}\int \Phi(E)\,E\,(\mu_{en}/\rho)\,dE$, independent of $\alpha$.
The convention of the original notebook (every attenuated photon fully absorbed, $\mu$ instead of $\mu_{en}$) is also
given as an upper bound.

**Flux.** Two BM32 spectra (200 mA, S1 0.22×0.15 mm, S3 0.2×0.2 mm), from `scripts/make_bm32_spectra.py` (pyXRT):
* *fitted*: shape for an effective KB angle of 3.4 mrad, scaled to the flux found by `lauequant` on the Ge reference
  pattern measured with the EIGER2 (7.2×10¹¹ ph/s at 193 mA, notebook 02). The fitted scale also contains the detector
  efficiency, so this is a **lower** estimate of the flux.
* *nominal*: pyXRT with KB at 3.0 mrad and ideal mirrors (9.8×10¹¹ ph/s), an **upper** estimate.

Beam size 200×300 nm² FWHM (H×V); with `shape="gaussian"` the dose is the value at the beam centre."""))

cells.append(code(r"""import numpy as np
import matplotlib.pyplot as plt
from white_beam_dose import (WhiteBeam, WBMaterial, WBLayer, WBStacking, bm32_beam, surface_dose_rate,
                             dose_rate_at_depth, absorbed_energy_spectrum, map_dose, fmt_gy)
%matplotlib inline"""))

cells.append(md("## 1. Incident spectra"))
cells.append(code(r"""beams = {w: bm32_beam(w, exposure=0.1) for w in ("fitted", "nominal")}
fig, ax = plt.subplots(figsize=(7, 4))
for w, b in beams.items():
    print(b.summary())
    ax.plot(b.energies_kev, b.flux_per_ev * 1e3, label=f"{w}: {b.total_flux():.2e} ph/s, {b.power_w()*1e3:.2f} mW")
ax.set(xlabel="photon energy (keV)", ylabel="flux (photons s$^{-1}$ keV$^{-1}$)", xlim=(3, 45))
ax.legend(); plt.show()"""))

cells.append(md(r"""## 2. Check: monochromatic limit against the original notebook

Cu current collector (10 µm) of the original example, 27 keV, 2.44×10¹⁰ ph/s, 630×110 µm², exposure 1050×27×0.375 s.
The original notebook (Henke $f_2$ + Klein–Nishina, $\mu$ convention) gives 12.04 % absorbed and 2.047 kGy/s."""))
cells.append(code(r"""mono = WhiteBeam.monochromatic(27, 2.44e10, 630, 110, exposure=1050 * 27 * .375)
st = WBStacking([WBLayer("Cu collector", WBMaterial("Cu", 8.96, "copper"), None, 0.010)])
st.get_dose(mono)
r = st.layers[0].results[0]
print(f"mu convention   : absorbed {100*r['absorbed_fraction_mu']:.2f} %, {r['dose_rate_Gy_s_mu']/1e3:.3f} kGy/s")
print(f"mu_en convention: absorbed {100*r['absorbed_fraction_mu_en']:.2f} %, {r['dose_rate_Gy_s_mu_en']/1e3:.3f} kGy/s"
      "  (Cu K fluorescence escapes)")"""))

cells.append(md(r"""## 3. Thick Ge single crystal (the `lauequant` reference), surface at 40°

Surface dose rate, depth profile, and which energies deposit the dose. The Ge K edge (11.1 keV) splits the spectrum:
photons above it are absorbed within a few µm, photons just below it penetrate ~4× deeper."""))
cells.append(code(r"""ge = WBMaterial("Ge", 5.323, "germanium")
for w, b in beams.items():
    d0 = surface_dose_rate(ge, b)
    print(f"{w:8s}: surface dose rate {fmt_gy(d0)}/s  (mu convention {fmt_gy(surface_dose_rate(ge, b, 'mu'))}/s); "
          f"dose per {b.exposure:g} s pattern {fmt_gy(d0 * b.exposure)}")

z = np.linspace(0, 40, 401)  # um, normal to the surface
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for w, b in beams.items():
    axs[0].semilogy(z, dose_rate_at_depth(ge, b, z, incidence_deg=40), label=w)
    axs[1].plot(b.energies_kev, absorbed_energy_spectrum(ge, b) * 1e3 * 1e3, label=w)
axs[0].set(xlabel="depth below the surface (µm)", ylabel="dose rate (Gy/s)", title="Ge, 40° incidence")
axs[1].set(xlabel="photon energy (keV)", ylabel="deposited power (mW keV$^{-1}$ µm$^{-1}$ of path)",
           title="surface layer of Ge", xlim=(3, 40))
for a in axs: a.legend()
plt.show()

b = beams["fitted"]
for depth in (1, 5, 10, 20):
    print(f"fitted: mean dose rate over the first {depth:2d} um: "
          f"{fmt_gy(dose_rate_at_depth(ge, b, np.linspace(0, depth, 200), 40).mean())}/s")"""))

cells.append(md(r"""## 4. Water / light organic matter

Reference for radiolysis (electrolytes, polymers, biological samples). The dose rate is ~40 times lower than in Ge for
the same beam, because $\mu_{en}/\rho$ is lower, but light materials receive it throughout a much larger depth."""))
cells.append(code(r"""materials = [WBMaterial("H2O", 1.0, "water"), WBMaterial("C3H6O3", 1.15, "electrolyte (EC)"),
             WBMaterial("C", 2.3, "graphite"), WBMaterial("Si", 2.33, "silicon"),
             WBMaterial("Cu", 8.96, "copper"), ge, WBMaterial("Au", 19.3, "gold")]
print(f"{'material':18s} {'fitted (Gy/s)':>15s} {'nominal (Gy/s)':>15s} {'per 0.1 s pattern (fitted)':>28s}")
for m in materials:
    df, dn = surface_dose_rate(m, beams["fitted"]), surface_dose_rate(m, beams["nominal"])
    print(f"{m.name:18s} {df:15.3e} {dn:15.3e} {fmt_gy(df * 0.1):>28s}")"""))

cells.append(md(r"""## 5. Stackings

### 5a. Pouch cell of the original notebook, in the focused white beam (normal incidence, transmission)"""))
cells.append(code(r"""el = lambda: WBMaterial("C3H6O3", 1.15, "electrolyte")
cell = WBStacking([
    WBLayer("Cu collector", WBMaterial("Cu", 8.96, "copper"), None, 0.010, 0.0),
    WBLayer("anode", WBMaterial("C", 2.3, "graphite"), el(), 0.054, 0.40),
    WBLayer("separator", WBMaterial("SiO2", 2.6, "glass fiber"), el(), 0.025, 0.90),
    WBLayer("cathode", WBMaterial("LiNi0.8Mn0.1Co0.1O2", 4.8, "NMC"), el(), 0.032, 0.28),
    WBLayer("Al collector", WBMaterial("Al", 2.7, "aluminium"), None, 0.012, 0.0),
], incidence_deg=90)
display(cell.get_dose(beams["fitted"]).round(3))
cell.plot(); plt.show()
print(f"transmitted: {cell.transmittedBeam.total_flux()/beams['fitted'].total_flux()*100:.1f} % of the photons, "
      f"mean energy {cell.transmittedBeam.mean_energy():.2f} keV")"""))

cells.append(md("### 5b. Thin film on a substrate, Laue reflection geometry (40°): 0.5 µm Cu on Si"))
cells.append(code(r"""film = WBStacking([WBLayer("Cu film", WBMaterial("Cu", 8.96, "copper"), None, 0.5e-3),
                   WBLayer("Si substrate (first 50 um)", WBMaterial("Si", 2.33, "silicon"), None, 0.050)],
                  incidence_deg=40)
display(film.get_dose(beams["fitted"]).round(3))"""))

cells.append(md(r"""### 5c. Single Nb14W3O44 particle, 3 µm thick, 0.5×0.5 µm² beam, 1 s

Wadsley–Roth niobium tungsten oxide (battery anode material). Density from the tetragonal cell of Roth & Wadsley
(1965), $a \approx 21.0$ Å, $c \approx 3.82$ Å, $Z = 2$: ≈5.0 g/cm³ (to be replaced by the refined cell if available).
The beam is taken uniform over 0.5×0.5 µm² (`shape="rectangular"`: dose averaged over the illuminated column).
Two geometries: Laue reflection (40°, path 3/sin 40° = 4.7 µm) and normal incidence (path 3 µm)."""))
cells.append(code(r"""# density from the unit cell
a, c, Z = 21.0, 3.82, 2                                # Angstrom, formula units per cell
nbwo_mat = WBMaterial("Nb14W3O44", 1.0, "Nb14W3O44")
rho = Z * nbwo_mat.molar_mass / (6.02214076e23 * a * a * c * 1e-24)
nbwo_mat.density = rho
print(f"M = {nbwo_mat.molar_mass:.1f} g/mol, density = {rho:.2f} g/cm3, "
      f"attenuation length at 18 keV = {nbwo_mat.atten_length_um(18.0):.1f} um")

rows = []
for which in ("fitted", "nominal"):
    beam = bm32_beam(which, exposure=1.0, shape="rectangular", beam_width_um=0.5, beam_height_um=0.5)
    for inc in (40, 90):
        particle = WBStacking([WBLayer("Nb14W3O44 particle", nbwo_mat, None, 3e-3)], incidence_deg=inc)
        particle.get_dose(beam)
        r = particle.layers[0].results[0]
        rows.append({"flux": which, "incidence (deg)": inc, "path (um)": r["path_um"],
                     "absorbed (%)": 100 * r["absorbed_fraction_mu_en"],
                     "absorbed power (uW)": 1e6 * r["absorbed_power_W_mu_en"],
                     "dose in 1 s (MGy)": 1e-6 * r["dose_Gy_mu_en"],
                     "dose in 1 s, mu (MGy)": 1e-6 * r["dose_Gy_mu"],
                     "surface dose rate (MGy/s)": 1e-6 * surface_dose_rate(nbwo_mat, beam)})
import pandas as pd
display(pd.DataFrame(rows).round(2))"""))

cells.append(md(r"""### 5d. Same particle behind a 1 mm glassy carbon window

Window of an operando cell, parallel to the particle, so that it is crossed at the same incidence
(path 1 mm at 90°, 1/sin 40° = 1.56 mm at 40°). Glassy carbon, C, 1.42 g/cm³ (Sigradur G type; ~1.5 for other
grades). The window filters the soft part of the spectrum, which is the part most absorbed by the particle."""))
cells.append(code(r"""gc = WBMaterial("C", 1.42, "glassy carbon")
rows_w = []
for which in ("fitted", "nominal"):
    beam = bm32_beam(which, exposure=1.0, shape="rectangular", beam_width_um=0.5, beam_height_um=0.5)
    for inc in (40, 90):
        ref = WBStacking([WBLayer("particle", nbwo_mat, None, 3e-3)], incidence_deg=inc)
        ref.get_dose(beam)
        d_ref = ref.layers[0].results[0]["dose_Gy_mu_en"]
        cellw = WBStacking([WBLayer("glassy carbon window", gc, None, 1.0),
                            WBLayer("Nb14W3O44 particle", nbwo_mat, None, 3e-3)], incidence_deg=inc)
        cellw.get_dose(beam)
        w, p = cellw.layers[0], cellw.layers[1].results[0]
        at_particle = w.transmittedBeam
        rows_w.append({"flux": which, "incidence (deg)": inc, "window path (mm)": w.path_um / 1e3,
                       "photons through window (%)": 100 * at_particle.total_flux() / beam.total_flux(),
                       "power through window (%)": 100 * at_particle.power_w() / beam.power_w(),
                       "<E> at particle (keV)": at_particle.mean_energy(),
                       "particle dose in 1 s (MGy)": 1e-6 * p["dose_Gy_mu_en"],
                       "without window (MGy)": 1e-6 * d_ref,
                       "ratio": p["dose_Gy_mu_en"] / d_ref,
                       "window dose in 1 s (MGy)": 1e-6 * w.results[0]["dose_Gy_mu_en"]})
display(pd.DataFrame(rows_w).round(3))

beam = bm32_beam("fitted", shape="rectangular", beam_width_um=0.5, beam_height_um=0.5)
cellw = WBStacking([WBLayer("glassy carbon window (1 mm)", gc, None, 1.0),
                    WBLayer("Nb14W3O44 particle", nbwo_mat, None, 3e-3)], incidence_deg=40)
cellw.get_dose(beam)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(beam.energies_kev, absorbed_energy_spectrum(nbwo_mat, beam) * 1e9, label="particle, no window")
ax.plot(beam.energies_kev, absorbed_energy_spectrum(nbwo_mat, cellw.layers[0].transmittedBeam) * 1e9,
        label="particle, behind 1.56 mm glassy C")
ax.set(xlabel="photon energy (keV)", ylabel="deposited power (µW keV$^{-1}$ µm$^{-1}$)", xlim=(3, 40),
       title="Nb14W3O44, fitted flux, 40°")
ax.legend(); plt.show()"""))

cells.append(md(r"""### 5e. Operando cell: glassy carbon window / electrolyte + binder / niobate particle

Same description as in the monochromatic notebook (`Layer` = solid + liquid filling its porosity, stacking in
downstream order), with the BM32 white beam. Assumptions to adapt: electrolyte C3H6O3 at 1.15 g/cm³ (as in the
monochromatic example), binder PVDF (C2H2F2, 1.78 g/cm³) occupying 10 % of the 200 µm layer (porosity 0.9),
Nb14W3O44 at 5.04 g/cm³ (from the unit cell, §5c), glassy carbon at 1.42 g/cm³. The layers are parallel and
crossed at the LaueMAX incidence of 40°; set `incidence_deg=90` for normal incidence."""))
cells.append(code(r"""#-------------------------------------------------------------------------------------------------
# X-RAY BEAM
# BM32 white beam at 200 mA: 'fitted' (lower estimate) or 'nominal' (upper estimate)
# beam_width_um, beam_height_um in um (rectangular = uniform over that size); exposure in s
xr_wb = bm32_beam("fitted", exposure=1.0, shape="rectangular", beam_width_um=0.5, beam_height_um=0.5)
#-------------------------------------------------------------------------------------------------
# WINDOW
# WBLayer(name, solidMaterial, liquidMaterial, thickness in mm, porosity)
# WBMaterial(formula, density in g/cm3, name)
window = WBLayer(name = "glassy carbon window",
                 solidMaterial = WBMaterial("C", 1.42, "glassy carbon"),
                 liquidMaterial = None,
                 thickness = 1.0,
                 porosity = 0.0)
#-------------------------------------------------------------------------------------------------
# ELECTROLYTE + BINDER
electrolyte_binder = WBLayer(name = "electrolyte + binder",
                             solidMaterial = WBMaterial("C2H2F2", 1.78, "PVDF binder"),
                             liquidMaterial = WBMaterial("C3H6O3", 1.15, "electrolyte"),
                             thickness = 0.200,
                             porosity = 0.90)
#-------------------------------------------------------------------------------------------------
# SINGLE NIOBATE PARTICLE
niobate_particle = WBLayer(name = "Nb14W3O44 particle",
                           solidMaterial = WBMaterial("Nb14W3O44", 5.04, "Nb14W3O44"),
                           liquidMaterial = None,
                           thickness = 0.005,
                           porosity = 0.0)
#-------------------------------------------------------------------------------------------------
# BUILD THE CELL (in downstream order, i.e. first the component where the beam enters)
operando_cell = WBStacking([window, electrolyte_binder, niobate_particle], incidence_deg=40)
#-------------------------------------------------------------------------------------------------
# COMPUTE
print(xr_wb.summary())
display(operando_cell.get_dose(xr_wb).round(3))
#-------------------------------------------------------------------------------------------------
# VISUALIZE
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
operando_cell.plot(ax=axs[0]); axs[0].set_xlim(3, 45)
tab = operando_cell.table()
labels = [f"{l}\n{m}" for l, m in zip(tab["layer"], tab["material"])]
axs[1].barh(labels, tab["dose (MGy)"] / 1e3)
axs[1].set_xscale("log")
axs[1].set_xlabel(f"dose in {xr_wb.exposure:g} s (GGy)")
axs[1].invert_yaxis()
plt.tight_layout(); plt.show()

r = niobate_particle.results[0]
print(f"particle: {fmt_gy(r['dose_Gy_mu_en'])} in {xr_wb.exposure:g} s "
      f"({fmt_gy(r['dose_rate_Gy_s_mu_en'])}/s); beam reaching the particle: "
      f"{100 * electrolyte_binder.transmittedBeam.total_flux() / xr_wb.total_flux():.1f} % of the photons, "
      f"<E> = {electrolyte_binder.transmittedBeam.mean_energy():.2f} keV")"""))

cells.append(md(r"""### 5f. Where does the absorbed energy go? Spread around the particle (orders of magnitude)

The 0.3×0.3 µm² beam that crossed the window and the electrolyte layer of §5e hits the centre of the niobate particle,
taken as a **sphere of 5 µm diameter in an infinite electrolyte**. The energy absorbed in the particle leaves the
interaction points as (module `energy_spread.py`, needs `xraylib`):

* **photo-electrons** (E − E_edge) and **Auger electrons** (≈ E_edge when no fluorescence is emitted): straight paths,
  isotropic, Kanaya–Okayama range (≈1.6 µm in Nb14W3O44 and ≈5 µm in the electrolyte at 15 keV) with
  Thomson–Whiddington slowing down;
* **fluorescence** (Nb K 16.6 keV, ω = 0.75; W L 8.4–9.7 keV, ω ≈ 0.26): self-absorption in the particle, then
  exponential absorption in the electrolyte (attenuation lengths of mm to cm), deposited fraction μen/μ.

Simplifications: photoabsorption only (Compton/Rayleigh in the particle are a few % of μ), no cascades or Coster–Kronig,
no electron back-scattering, straight electron paths (they overestimate the spread by a factor ~2), deposits averaged
over spherical shells around the centre. In a real cell the fluorescence photons reach the window and the other
components beyond ~0.1 mm. For comparison, the direct beam also crosses the electrolyte before and after the particle:
its contribution, averaged over the same shells, is $P_\ell/(2\pi\rho r^2)$ with $P_\ell$ the power deposited per
µm of path."""))
cells.append(code(r"""from energy_spread import spread, shell_dose_rate, particle_dose_rate, summary_table

xr_03 = bm32_beam("fitted", exposure=1.0, shape="rectangular", beam_width_um=0.3, beam_height_um=0.3)
upstream = WBStacking([window, electrolyte_binder], incidence_deg=40)   # layers of §5e
upstream.get_dose(xr_03)
beam_at_particle = upstream.transmittedBeam

niobate = WBMaterial("Nb14W3O44", 5.04, "Nb14W3O44")
electrolyte = WBMaterial("C3H6O3", 1.15, "electrolyte")
res = spread(beam_at_particle, niobate, electrolyte, diameter_um=5.0, beam_size_um=0.3, n_events=200_000)

b = res["budget_W"]
print(f"beam at the particle: {beam_at_particle.power_w()*1e6:.0f} uW; photoabsorbed in the particle: "
      f"{res['absorbed_photo_W']*1e6:.0f} uW = photo-electrons {b['photo_electrons']*1e6:.0f} + Auger "
      f"{b['auger']*1e6:.0f} + fluorescence {b['fluorescence']*1e6:.0f} + local {b['local']*1e6:.0f} uW")
print(f"stays in the particle: {100*res['particle_W']/res['absorbed_photo_W']:.0f} %  "
      f"(mean dose rate over the particle {fmt_gy(particle_dose_rate(res, niobate))}/s); "
      f"electrolyte within 1 cm: {100*res['liquid_W']/res['absorbed_photo_W']:.0f} %; "
      f"further away / scattered: {100*res['escaped_far_W']/res['absorbed_photo_W']:.0f} %")
display(summary_table(res, niobate, electrolyte).round(3))

# dose-rate profile
ed, R = res["edges_um"], res["radius_um"]
rc = np.sqrt(np.maximum(ed[:-1], 1e-3) * ed[1:])
rho = np.where(res["inside"], niobate.density, electrolyte.density)
vol = 4 / 3 * np.pi * (ed[1:] ** 3 - ed[:-1] ** 3) * 1e-12
P_l = res["line_power_W_per_um"]                                       # W per um of path
column = P_l / (electrolyte.density * (0.3e-4) ** 2 * 1e-4 * 1e-3)    # Gy/s inside the beam, in the electrolyte
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
ax = axs[0]
ax.loglog(rc, shell_dose_rate(res, niobate, electrolyte), "k", lw=2, label="total (from the particle)")
for key, c in (("electrons", "C0"), ("fluorescence", "C1"), ("local", "C2")):
    ax.loglog(rc, res["by_carrier_W"][key] / (rho * vol * 1e-3), c, lw=1, label=key)
ro = rc[rc > R]
ax.loglog(ro, P_l / (2 * np.pi * electrolyte.density * 1e-15 * ro ** 2), "k--", lw=1,   # rho in kg/um3
          label="direct beam in the electrolyte (shell average)")
ax.axhline(column, color="grey", ls=":", label=f"direct beam, inside the beam column ({fmt_gy(column)}/s)")
ax.axvspan(1e-2, R, color="0.9", zorder=0)
ax.text(0.03, 1e11, "particle", fontsize=9)
ax.set(xlabel="distance from the particle centre (µm)", ylabel="mean dose rate in the shell (Gy/s)",
       xlim=(1e-2, 1e4), ylim=(1e-3, 1e12))
ax.legend(fontsize=7.5, loc="upper right")
ax = axs[1]
ax.semilogx(ed[1:], np.cumsum(res["deposited_W"]) / res["absorbed_photo_W"] * 100, "k")
ax.axvline(R, color="grey", ls=":")
ax.set(xlabel="distance from the particle centre (µm)", ylabel="cumulative deposited energy (% of absorbed)",
       xlim=(1e-2, 1e4), ylim=(0, 100))
plt.tight_layout(); plt.show()"""))

cells.append(md(r"""**Reading.** About two thirds of the absorbed energy stays in the particle, carried a fraction of a µm to
~2 µm from the beam by the electrons: the beam column (≈10¹⁰ Gy/s) is a hot spot in a particle that receives
≈3×10⁸ Gy/s on average. About 10 % goes into the electrolyte through the electrons that escape: ≈10⁸ Gy/s at the
interface, falling by two to three orders of magnitude over the first ~5 µm and vanishing beyond the electron range
(~10–15 µm here, with straight paths). The fluorescence (~¼ of the absorbed energy) mostly leaves the particle and is
spread over mm to cm at ≲10³ Gy/s beyond 20 µm and ≲1 Gy/s beyond 0.1 mm. Averaged over shells, the direct beam
crossing the electrolyte gives less than the particle's electrons within ~5 µm of the surface but dominates beyond, and
inside its 0.3 µm column it reaches ≈10⁹ Gy/s, about ten times the dose rate at the particle surface."""))

cells.append(md(r"""## 6. Local vs. averaged dose

The values above are averaged over the 200×300 nm² beam (peak of the Gaussian). The photo-electrons, with ranges of
~1 µm (Ge) to ~10 µm (water) at 15–25 keV, spread that energy over a larger volume, so the local dose is an upper
value; the dose rate scales as 1/area. In a map the energy deposited at each point is spread over a step area, which
gives a robust average dose."""))
cells.append(code(r"""b = beams["fitted"]
water = materials[0]
print("dose rate averaged over a larger area (same flux):")
for size in [(0.2, 0.3), (1, 1), (5, 5), (20, 20)]:
    bb = bm32_beam("fitted", shape="rectangular" if size != (0.2, 0.3) else "gaussian",
                   beam_width_um=size[0], beam_height_um=size[1])
    print(f"  {size[0]:>4} x {size[1]:<4} um2: Ge {fmt_gy(surface_dose_rate(ge, bb)):>10s}/s, "
          f"water {fmt_gy(surface_dose_rate(water, bb)):>10s}/s")

print("\nmap-averaged surface dose, 0.1 s per point, 40 deg incidence:")
for step in (0.25, 0.5, 1, 2, 5):
    for m in (ge, water):
        d_point = surface_dose_rate(m, b) * 0.1
        print(f"  step {step:>4} um, {m.name:9s}: {fmt_gy(map_dose(d_point, b, step, step, incidence_deg=40))}")"""))

cells.append(md(r"""## 7. Summary and next steps

* Flux uncertainty: *fitted* vs *nominal* differ by ×1.3 in flux and ×1.4 in power (the fitted spectrum is also
  softer, mean 17.3 vs 18.4 keV). The fitted scale includes the EIGER2 efficiency, so the true dose lies between the two.
* The local dose rate in the focused beam is extreme (≈10¹¹ Gy/s at the surface of Ge, ≈10⁹ Gy/s in water) but
  confined to ~0.1 µm²; for damage per map point and for radiolysis, the map-averaged dose (§6) and the depth profile
  (§3) are more meaningful.
* To add: (i) re-absorption of fluorescence in the sample (thick heavy samples: increases the dose in deeper/neighbouring
  regions), (ii) photo-electron transport (sets the true local dose for sub-µm beams), (iii) attenuators / sample
  environment windows upstream (`WhiteBeam.filtered`), (iv) the S3 opening and ring current of the actual scan
  (regenerate the spectrum with pyXRT `bm32_from_h5`), (v) temperature rise from the absorbed power."""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).resolve().parents[1] / "white_beam_dose_estimation.ipynb"
nbf.write(nb, out)
print("written", out)
