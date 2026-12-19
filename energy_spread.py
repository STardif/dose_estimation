# -*- coding: utf-8 -*-
"""
Order-of-magnitude estimate of where the energy absorbed by a particle ends up
(white beam hitting the centre of a spherical particle immersed in a liquid).

Model (deliberately simple):
* particle = sphere of diameter D, beam (w x w) through its centre, attenuated with the
  NIST total mu; only photoabsorption is followed (Compton / Rayleigh in the particle
  are a few % and leave as photons);
* each photoabsorption on shell s of element Z (xraylib partial cross sections, K, L1-3;
  outer shells lumped) gives
    - a photo-electron of energy E - E_s,
    - with probability omega_s a fluorescence photon (mean energy of the shell's lines),
      the rest of E_s being deposited on the spot (low-energy cascade),
    - otherwise an Auger electron of energy ~E_s (Coster-Kronig and cascades ignored);
* electrons: straight path in an isotropic direction (photo-electron anisotropy and
  back-scattering ignored), Kanaya-Okayama range R = 0.0276 A E^1.67 / (Z^0.889 rho) um
  (E in keV) and Thomson-Whiddington slowing down, continued with the residual energy
  when crossing the particle surface;
* fluorescence photons: self-absorption in the particle along the exit path (deposited
  in the particle), then exponential absorption in the liquid along a radial line, a
  fraction mu_en/mu of the absorbed energy being deposited (the rest is scattered further,
  not followed); the liquid is taken infinite (in a real cell, beyond ~0.1 mm the photons
  reach the window and the other components).

The direct beam crossing the liquid before and after the particle is reported separately
(energy per um of path), for comparison.

Distances are in um, energies in keV, powers in W.
"""
import numpy as np
import xraylib as xrl

from white_beam_dose import KEV, WBMaterial, trapezoid

SHELLS = {"K": (xrl.K_SHELL, ("KL2", "KL3", "KM2", "KM3", "KN2", "KN3")),
          "L1": (xrl.L1_SHELL, ("L1M2", "L1M3", "L1N2", "L1N3")),
          "L2": (xrl.L2_SHELL, ("L2M1", "L2M4", "L2N4", "L2O4")),
          "L3": (xrl.L3_SHELL, ("L3M1", "L3M4", "L3M5", "L3N1", "L3N5"))}


def _shell_data(Z):
    """[(name, shell, edge keV, fluorescence yield, mean line energy keV)] for the shells that exist."""
    out = []
    for name, (shell, lines) in SHELLS.items():
        try:
            edge = xrl.EdgeEnergy(Z, shell)
            omega = xrl.FluorYield(Z, shell)
        except ValueError:
            continue
        r, re = 0.0, 0.0
        for ln in lines:
            try:
                rr = xrl.RadRate(Z, getattr(xrl, ln + "_LINE"))
                r += rr
                re += rr * xrl.LineEnergy(Z, getattr(xrl, ln + "_LINE"))
            except ValueError:
                pass
        if r > 0:
            out.append((name, shell, edge, omega, re / r))
    return out


def ko_coefficient(material):
    """k such that the Kanaya-Okayama range is R(um) = k E(keV)^1.67."""
    import pandas as pd  # noqa: F401  (molw table already loaded in white_beam_dose)
    from white_beam_dose import ELEMENTS
    s = 0.0
    for Z, w in material.mass_fractions.items():
        A = float(ELEMENTS.loc[ELEMENTS["atomic_number"] == Z, "molecular_weight"].values[0])
        s += w * Z ** 0.889 / A
    return 0.0276 / s / material.density


def ko_range_um(material, e_kev):
    return ko_coefficient(material) * np.asarray(e_kev, float) ** 1.67


def sphere_exit(pos, u, R):
    """Distance from pos (N,3) along unit vectors u (N,3) to the sphere of radius R (pos inside)."""
    b = np.sum(pos * u, axis=1)
    c = np.sum(pos * pos, axis=1) - R * R
    return -b + np.sqrt(np.maximum(b * b - c, 0.0))


def spread(beam, particle, liquid, diameter_um=5.0, beam_size_um=0.3, n_events=200_000,
           edges_um=None, step_um=0.01, seed=0):
    """Monte Carlo of the energy deposited around a spherical particle.

    beam : WhiteBeam reaching the particle; particle, liquid : WBMaterial.
    Returns a dict with the radial bin edges (distance from the particle centre, um),
    the deposited power per spherical shell (W, total and per carrier), the powers in the
    particle and in the liquid,
    the line power of the direct beam in the liquid (W/um), and the budget.
    """
    rng = np.random.default_rng(seed)
    R = diameter_um / 2
    if edges_um is None:  # distance from the particle centre, um; R is one of the edges
        edges_um = np.unique(np.r_[0.0, np.logspace(-2, 4, 121), R])
    e = beam.energies_kev
    de = np.gradient(e) * 1e3  # eV
    mu_p = particle.mu_lin(e) * 1e-4  # 1/um
    L = 2 * R
    # photoabsorbed photons per second and per energy bin, split by element and shell
    absorbed = beam.flux_per_ev * de * (1 - np.exp(-mu_p * L))  # ph/s, all interactions
    channels = []  # (weight per energy bin [ph/s], edge, omega, line energy)
    mu_rho_tot = particle.mu_rho(e, "mu")
    for Z, w in particle.mass_fractions.items():
        photo_tot = np.array([xrl.CS_Photo(Z, x) for x in e])
        assigned = np.zeros_like(e)
        for name, shell, edge, omega, eline in _shell_data(Z):
            cs = np.array([xrl.CS_Photo_Partial(Z, shell, x) if x > edge else 0.0 for x in e])
            assigned += cs
            channels.append((absorbed * w * cs / mu_rho_tot, edge, omega, eline))
        rest = np.clip(photo_tot - assigned, 0, None)  # outer shells: electron of energy ~E, local rest
        channels.append((absorbed * w * rest / mu_rho_tot, 0.0, 0.0, 0.0))

    weights = np.array([c[0] for c in channels])  # (n_channels, n_e) ph/s
    p = weights.ravel() / weights.sum()
    idx = rng.choice(p.size, size=n_events, p=p)
    ich, ie = np.divmod(idx, e.size)
    w_event = weights.sum() / n_events  # ph/s represented by one event
    E = e[ie]
    edge = np.array([channels[i][1] for i in ich])
    omega = np.array([channels[i][2] for i in ich])
    eline = np.array([channels[i][3] for i in ich])

    # interaction point: depth along the chord (truncated exponential), lateral offset in the beam
    m = mu_p[ie]
    depth = -np.log(1 - rng.random(n_events) * (1 - np.exp(-m * L))) / m
    pos = np.c_[(rng.random(n_events) - .5) * beam_size_um, (rng.random(n_events) - .5) * beam_size_um,
                depth - R]
    inside = np.linalg.norm(pos, axis=1) < R
    pos[~inside] *= (0.999 * R / np.linalg.norm(pos[~inside], axis=1))[:, None]

    nb = len(edges_um) - 1
    dep = {k: np.zeros(nb) for k in ("electrons", "local", "fluorescence")}  # W per radial shell
    budget = dict(photo_electrons=0.0, auger=0.0, local=0.0, fluorescence=0.0)
    to_w = w_event * KEV

    def tally(r, energy, key):
        b = np.clip(np.searchsorted(edges_um, r, side="right") - 1, 0, nb - 1)
        np.add.at(dep[key], b, energy * to_w)

    r0 = np.linalg.norm(pos, axis=1)
    # --- electrons
    k_p, k_l = ko_coefficient(particle), ko_coefficient(liquid)
    fluo = rng.random(n_events) < omega
    e_photo = E - edge
    e_auger = np.where(fluo, 0.0, edge)
    local = np.where(fluo, edge - eline, 0.0)
    tally(r0, local, "local")
    budget["photo_electrons"] = e_photo.sum() * to_w
    budget["auger"] = e_auger.sum() * to_w
    budget["local"] = local.sum() * to_w
    for e0 in (e_photo, e_auger):
        sel = e0 > 0.05
        tally(r0[~sel], e0[~sel], "local")
        x = pos[sel].copy()
        en = e0[sel].copy()
        u = rng.normal(size=(sel.sum(), 3))
        u /= np.linalg.norm(u, axis=1)[:, None]
        while en.size:
            k = np.where(np.linalg.norm(x, axis=1) < R, k_p, k_l)
            en_new = np.clip(en ** 1.67 - step_um / k, 0, None) ** (1 / 1.67)
            tally(np.linalg.norm(x + 0.5 * step_um * u, axis=1), en - en_new, "electrons")
            x = x + step_um * u
            alive = en_new > 1e-3
            tally(np.linalg.norm(x[~alive], axis=1), en_new[~alive], "electrons")
            x, en, u = x[alive], en_new[alive], u[alive]

    # --- fluorescence photons
    sel = fluo & (eline > 0)
    x, ef, rf = pos[sel], eline[sel], r0[sel]
    u = rng.normal(size=(sel.sum(), 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    d_exit = sphere_exit(x, u, R)
    t = np.exp(-particle.mu_lin(ef) * 1e-4 * d_exit)
    budget["fluorescence"] = ef.sum() * to_w
    # re-absorbed in the particle: put at the emission point (photo-electrons of a few keV)
    tally(rf, ef * (1 - t) * particle.mu_rho(ef, "mu_en") / particle.mu_rho(ef, "mu"), "local")
    mu_lf = liquid.mu_lin(ef) * 1e-4
    en_frac = liquid.mu_rho(ef, "mu_en") / liquid.mu_rho(ef, "mu")
    s_lo = np.clip(edges_um[:-1] - R, 0, None)  # radial distance travelled in the liquid
    s_hi = np.clip(edges_um[1:] - R, 0, None)
    frac = np.exp(-np.outer(mu_lf, s_lo)) - np.exp(-np.outer(mu_lf, s_hi))
    dep["fluorescence"] += ((ef * t * en_frac)[:, None] * frac).sum(axis=0) * to_w
    smax = edges_um[-1] - R
    escaped_far = (ef * t * (1 - en_frac + en_frac * np.exp(-mu_lf * smax))).sum() * to_w

    # --- direct beam in the liquid (per um of path, before the particle)
    line_power = float(trapezoid(beam.flux_per_ev * e * KEV * liquid.mu_lin(e, "mu_en") * 1e-4, e * 1e3))

    inside = edges_um[1:] <= R + 1e-9
    total = dep["electrons"] + dep["local"] + dep["fluorescence"]
    return dict(edges_um=edges_um, inside=inside, deposited_W=total, by_carrier_W=dep,
                particle_W=total[inside].sum(), liquid_W=total[~inside].sum(),
                escaped_far_W=escaped_far, budget_W=budget,
                absorbed_photo_W=sum(budget.values()), line_power_W_per_um=line_power,
                radius_um=R, beam_size_um=beam_size_um,
                incident_W=beam.power_w(), absorbed_all_W=float((absorbed * e * KEV).sum()))


def shell_dose_rate(res, particle, liquid):
    """Mean dose rate (Gy/s) in each spherical shell (particle inside R, liquid outside)."""
    ed = res["edges_um"]
    vol_cm3 = 4 / 3 * np.pi * (ed[1:] ** 3 - ed[:-1] ** 3) * 1e-12
    rho = np.where(res["inside"], particle.density, liquid.density)
    return res["deposited_W"] / (rho * vol_cm3 * 1e-3)


def particle_dose_rate(res, particle):
    """Dose rate averaged over the whole particle (Gy/s)."""
    R = res["radius_um"]
    return res["particle_W"] / (particle.density * 4 / 3 * np.pi * R ** 3 * 1e-12 * 1e-3)


def summary_table(res, particle, liquid, ranges=((0, 0.15), (0.15, 1), (1, "R"), ("R", "R+0.1"),
                                                 ("R+0.1", "R+1"), ("R+1", "R+10"), ("R+10", "R+100"),
                                                 ("R+100", "R+1000"), ("R+1000", "R+10000"))):
    """Deposited power and mean dose rate in ranges of distance from the centre."""
    import pandas as pd
    R, ed = res["radius_um"], res["edges_um"]
    val = lambda v: R + float(v[2:]) if isinstance(v, str) and v.startswith("R+") else (R if v == "R" else v)
    rows = []
    for lo, hi in ranges:
        a, b = val(lo), val(hi)
        mid = 0.5 * (ed[:-1] + ed[1:])
        s = (mid >= a) & (mid < b)
        P = res["deposited_W"][s].sum()
        rho = particle.density if b <= R + 1e-9 else liquid.density
        vol = 4 / 3 * np.pi * (ed[1:][s][-1] ** 3 - ed[:-1][s][0] ** 3) * 1e-12
        rows.append({"region": "particle" if b <= R + 1e-9 else "liquid",
                     "r from centre (um)": f"{ed[:-1][s][0]:.3g} - {ed[1:][s][-1]:.3g}",
                     "deposited (uW)": P * 1e6,
                     "% of absorbed": 100 * P / res["absorbed_photo_W"],
                     "electrons (%)": 100 * res["by_carrier_W"]["electrons"][s].sum() / max(P, 1e-30),
                     "fluorescence (%)": 100 * res["by_carrier_W"]["fluorescence"][s].sum() / max(P, 1e-30),
                     "mean dose rate (Gy/s)": P / (rho * vol * 1e-3)})
    return pd.DataFrame(rows)
