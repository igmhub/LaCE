"""Reconstruct mean-density photoheating from the Australia20 UVB prescription.

Run with Python, NumPy, SciPy and Matplotlib. The simulation inputs are read only.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
from scipy.stats import pearsonr, spearmanr

from lace.cosmo.thermal_broadening import T0_from_broadening_kms

KB = 1.380649e-16  # erg/K
MP = 1.67262192369e-24  # g
EV = 1.602176634e-12  # erg
MPC = 3.08567758149e24  # cm
G = 6.67430e-8  # cgs
X = 0.76
Y4 = (1 - X) / 4
H_NUCLEI = X + Y4


def load_uvb_generator(manager):
    """Use the archived prescription with two compatibility edits in memory."""
    source = manager / "lace_manager/setup_simulations/gen_UVB.py"
    # The historic asciitable call reads a headerless numeric file.
    code = source.read_text().replace("import asciitable", "")
    code = code.replace('data = asciitable.read(input_file)',
                        'data = {f"col{i+1}": col for i, col in enumerate(numpy.loadtxt(input_file).T)}')
    code = code.replace("numpy.trapz(", "numpy.trapezoid(")
    namespace = {"__file__": str(source)}
    exec(compile(code, str(source), "exec"), namespace)
    os.environ["LACE_MANAGER_REPO"] = str(manager)
    return namespace["generate_treecool_file"]


def read_run(suite, label, histories):
    central_uvb = {
        "mpg_central": "central",
        "mpg_seed": "diffSeed_sim",
        "mpg_growth": "h_sim",
        "mpg_neutrinos": "nu_sim",
        "mpg_curved": "curved_sim",
        "mpg_running": "running_sim",
        "mpg_reio": "P18_sim",
    }
    if label in central_uvb:
        # The seed rerun and the Pedersen+21 h and neutrino tests share
        # the central reionization history, with their own backgrounds.
        metadata = json.loads((suite / "central/parameter_redundant.json").read_text())
        directory = suite / central_uvb[label]
    else:
        directory = suite / f"sim_pair_{label.split('_')[1]}"
        metadata = json.loads((directory / "parameter.json").read_text())

    def read_params(file):
        return dict(tuple(map(str.strip, line.split("=", 1))) for line in file.read_text().splitlines() if "=" in line)

    plus = read_params(directory / "sim_plus/paramfile.gadget")
    minus = read_params(directory / "sim_minus/paramfile.gadget")
    physical_keys = ("HeliumHeatAmp", "HeliumHeatExp", "Omega0", "OmegaLambda",
                     "OmegaBaryon", "HubbleParam", "HeliumHeatOn", "MinGasTemp")
    assert all(plus[key] == minus[key] for key in physical_keys), label
    amp = float(plus["HeliumHeatAmp"])
    assert np.isclose(amp, metadata["target_heat_amp"], atol=5e-7, rtol=0), label
    assert np.isclose(float(plus["HeliumHeatExp"]), metadata["target_heat_slo"], atol=5e-7, rtol=0), label
    assert plus["HeliumHeatOn"] == "1"
    hist = histories[label if label in central_uvb else label + "_0"]
    assert np.allclose(hist["val_scaling"], 1), label
    order = np.argsort(hist["z"])
    z = np.asarray(hist["z"])[order]
    temperature = T0_from_broadening_kms(np.asarray(hist["sigT_kms"])[order])
    assert np.all(temperature > 0) and np.all(np.diff(z) > 0), label
    hubble = 100 * float(plus["HubbleParam"])
    mnu = sum(float(plus.get(key, 0)) for key in ("MNue", "MNum", "MNut"))
    return SimpleNamespace(
        label=label, z=z, temperature=temperature, hubble=hubble, kF=np.asarray(hist["kF_Mpc"])[order],
        delta2_p=metadata["target_Delta2_star"], n_p=metadata["target_n_star"],
        omega_m=float(plus["Omega0"]), omega_b=float(plus["OmegaBaryon"]),
        omega_l=float(plus["OmegaLambda"]), amp=amp,
        slope=float(plus["HeliumHeatExp"]), z_rei=np.nan if label == "mpg_reio" else metadata["target_z_rei"],
        floor=float(plus["MinGasTemp"]),
        omega_bc=float(plus["Omega0"]) - mnu / (93.14 * (hubble / 100)**2),
    )


class MeanDensityGas:
    def __init__(self, run, table):
        self.run = run
        self.table_z = table[:, 0]
        rates = table[:, 1:]
        self.log_rates = np.full_like(rates, -9000.)
        np.log10(rates, out=self.log_rates, where=rates > 0)
        inv_s = run.hubble * 1e5 / MPC
        self.rho_b0 = (3 * inv_s**2 / (8 * np.pi * G)) * run.omega_b

    def hubble(self, z):
        return self.run.hubble * 1e5 / MPC * np.sqrt(self.run.omega_m * (1 + z)**3 + (1 - self.run.omega_m - self.run.omega_l) * (1 + z)**2 + self.run.omega_l)

    def state(self, z, *, energy=None, temperature=None):
        """Solve charge balance and return temperature, ion abundances and heating.

        Ion abundances are particles per proton mass of gas. Energy is
        thermal energy in erg per proton mass of gas. Rates use cgs.
        """
        rho_p = self.rho_b0 * (1 + z)**3 / MP
        logz = np.log10(1 + z)
        # MP-Gadget interpolates log rates in log10(1+z) and cuts off the upper end.
        rates = 10**np.array([np.interp(logz, self.table_z, col, right=-9000.)
                              for col in self.log_rates.T])

        def ions(electrons):
            temp = temperature if energy is None else energy / (1.5 * KB * (H_NUCLEI + electrons))
            temp = max(self.run.floor, temp)
            ne = max(electrons * rho_p, 1e-40)
            # Verner & Ferland radiative and He II dielectronic recombination.
            def recombine(amplitude, exponent, low, high):
                t0, t1 = math.sqrt(temp / low), math.sqrt(temp / high)
                return amplitude / (t0 * (1 + t0)**(1 - exponent) * (1 + t1)**(1 + exponent))

            ah = recombine(7.982e-11, 0.748, 3.148, 7.036e5)
            ahe1 = recombine(3.294e-11, 0.691, 15.54, 3.676e7)
            ahe1 += 1.9e-3 * temp**-1.5 * math.exp(-4.7e5 / temp) * (1 + 0.3 * math.exp(-9.4e4 / temp))
            ahe2 = recombine(1.891e-10, 0.7524, 9.37, 2.774e6)
            # Cen collisional ionization.
            root = math.sqrt(temp) / (1 + math.sqrt(temp / 1e5))
            bh = 5.85e-11 * root * math.exp(-157809.1 / temp)
            bhe0 = 2.38e-11 * root * math.exp(-285335.4 / temp)
            bhe1 = 5.68e-12 * root * math.exp(-631515.0 / temp)
            ih, ihe0, ihe1 = rates[:3] + ne * np.array([bh, bhe0, bhe1])
            rh, rhe1, rhe2 = ne * ah, ne * ahe1, ne * ahe2
            hi, hii = X * rh / (rh + ih), X * ih / (rh + ih)
            he0, he1, he2 = rhe1 * rhe2, ihe0 * rhe2, ihe0 * ihe1
            helium = Y4 / (he0 + he1 + he2)
            return temp, (hi, he0 * helium, he1 * helium), (hii, he1 * helium, he2 * helium), (ah, ahe1, ahe2), (bh, bhe0, bhe1)

        def charge(electrons):
            _, _, (hii, heii, heiii), _, _ = ions(electrons)
            return hii + heii + 2 * heiii - electrons

        fraction = brentq(charge, 0, X + 2 * Y4, xtol=1e-12)
        temp, absorbing, ionized, alpha, beta = ions(fraction)
        absorbing, ionized, alpha, beta = map(np.asarray, (absorbing, ionized, alpha, beta))
        heating = absorbing * rates[3:] * self.run.amp
        return temp, fraction, rho_p, absorbing, ionized, alpha, beta, heating

    def deriv(self, z, energy):
        """Thermal energy of an optically thin mean-density gas parcel."""
        temp, fraction, rho_p, absorbing, ionized, alpha, beta, heat = self.state(z, energy=energy)
        ne = fraction * rho_p
        excit = np.array([7.5e-19 * np.exp(-118348 / temp), 0.,
                          5.54e-17 * temp**-0.397 * np.exp(-473638 / temp)])
        excit /= 1 + np.sqrt(temp / 1e5)
        collisional = ne * (absorbing @ (excit + beta * EV * np.array([13.5984, 24.5874, 54.4178])))
        recombination = ne * KB * temp * (ionized @ alpha)
        free_free = ne * 1.426e-27 * 1.2 * np.sqrt(temp) * (ionized @ np.array([1., 1., 4.]))
        cmb = 2.7255 * (1 + z)
        compton = 5.65e-36 * (1 + z)**4 * (temp - cmb) * fraction
        hubble = self.hubble(z)
        net = heat.sum() - collisional - recombination - free_free - compton
        denergy_dt = net - 2 * hubble * energy
        return -denergy_dt / (hubble * (1 + z))


def filtering_length(run, z, thermal_grid=None):
    """Study convention: T0(4.5) held back to the run's H I midpoint."""
    a = 1 / (1 + z)
    start = run.z_rei if thermal_grid is None else thermal_grid[0][-1]
    ai = np.linspace(1 / (1 + start), a, 4000)
    redshift = 1 / ai - 1
    temp = np.interp(redshift, run.z, run.temperature)
    if thermal_grid is not None:
        grid, early = thermal_grid
        high = redshift > run.z[-1]
        temp[high] = np.interp(redshift[high], grid, early)

    sound_speed_squared = (5 / 3) * KB * temp / (0.59 * MP) / 1e10
    jeans_squared = ai * sound_speed_squared / (1.5 * run.omega_bc * run.hubble**2)
    return np.sqrt(3 / a * np.trapezoid(jeans_squared * (1 - np.sqrt(ai / a)), ai))


def reconstruct(run, table, step=0.01):
    gas = MeanDensityGas(run, table)
    z_hi = 18.
    z_join = run.z.max()
    # Integrate towards lower z with a midpoint step and a projected floor.
    thermal_z = np.linspace(z_hi, z_join, int(np.ceil((z_hi - z_join) / step)) + 1)
    thermal_energy = np.empty(len(thermal_z))
    floor_energy = 1.5 * KB * H_NUCLEI * run.floor
    thermal_energy[0] = floor_energy
    for i, (start, end) in enumerate(zip(thermal_z[:-1], thermal_z[1:])):
        dz = end - start
        start_energy = thermal_energy[i]
        midpoint_energy = max(floor_energy, start_energy + 0.5 * dz * gas.deriv(start, start_energy))
        thermal_energy[i + 1] = max(floor_energy, start_energy + dz * gas.deriv((start + end)/2, midpoint_energy))
    grid = np.unique(np.r_[np.linspace(run.z.min(), z_hi, round((z_hi - run.z.min()) / step) + 1),
                           10**table[:, 0] - 1, run.z, [4.2, 4.6, 5., 6., 12., 13.]])
    grid = grid[(grid >= run.z.min()) & (grid <= z_hi)]
    early = grid > z_join
    energy = np.interp(grid[early], thermal_z[::-1], thermal_energy[::-1])
    temp = np.interp(grid, run.z, run.temperature)
    state = [gas.state(z, temperature=t) for z, t in zip(grid, temp)]
    held_heat = np.array([row[-1] for row in state])
    one_zone_states = [gas.state(z, energy=e) for z, e in zip(grid[early], energy)]
    heat = held_heat.copy()
    heat[early] = [row[-1] for row in one_zone_states]
    temp[early] = [row[0] for row in one_zone_states]

    def cumulative(rates):
        integrated = -cumulative_trapezoid(
            (rates / (EV * gas.hubble(grid) * (1 + grid))[:, None])[::-1],
            grid[::-1], axis=0, initial=0)[::-1]
        assert np.all(np.isfinite(integrated)) and np.all(np.diff(integrated, axis=0) <= 1e-12)
        return integrated

    u = cumulative(heat)
    u_held = cumulative(held_heat)
    # Quantify sensitivity to including the last unit of the tabulated redshift range.
    tail = u[np.searchsorted(grid, 17.), :].sum()
    return grid, u, u_held, temp, tail


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--manager", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--central-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    histories = np.load(args.suite / "IGM_histories.npy", allow_pickle=True).item()
    generate_uvb = load_uvb_generator(args.manager)
    labels = ["mpg_central"]
    if not args.central_only:
        labels.extend(f"mpg_{i}" for i in range(30))
        labels.extend(("mpg_seed", "mpg_growth", "mpg_neutrinos", "mpg_curved", "mpg_running", "mpg_reio"))
    rows, diagnostics, boera, central_curve = [], [], [], []
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "treecool.txt"
        for label in labels:
            run = read_run(args.suite, label, histories)
            if label == "mpg_reio":
                table = np.loadtxt(args.manager / "lace_manager/setup_simulations/treecool/TREECOOL_P18.txt")
            else:
                generate_uvb(output_file=str(path), z_mid_HI_reion=run.z_rei)
                table = np.loadtxt(path)
            assert table.shape[1] == 7 and np.all(table[:, 1:] >= 0)
            grid, components, held, temp, tail = reconstruct(run, table)
            total = components.sum(axis=1)
            total_held = held.sum(axis=1)
            diagnostics.append(dict(simulation=label, T_onezone_at_4p5_K=temp[grid > 4.5][0],
                                    T_snapshot_at_4p5_K=run.temperature[-1], u0_above_17_eV_per_mp=tail))
            if label == "mpg_central":
                fine, c_fine, _, _, _ = reconstruct(run, table, step=0.005)
                error = np.max(np.abs(np.interp(run.z, grid, total)
                                      - np.interp(run.z, fine, c_fine.sum(axis=1))))
                print(f"Central refinement delta u0, max on snapshots: {error:.6f} eV/mp")
                assert error < 0.03
                for z, lower, upper in [(4.2, 4.2, 12.), (4.6, 4.6, 13.), (5., 6., 13.)]:
                    val = np.interp(lower, grid, total) - np.interp(upper, grid, total)
                    boera.append(dict(z_observation=z, z_lower=lower, z_upper=upper, u0_eV_per_mp=val))
                for z, u, uh, t in zip(grid, total, total_held, temp):
                    central_curve.append(dict(z=z, u0_eV_per_mp=u, u0_held_T_eV_per_mp=uh, T_used_K=t))
            for z, temperature, kf in zip(run.z, run.temperature, run.kF):
                hi, hei, heii = [np.interp(z, grid, column) for column in components.T]
                length = filtering_length(run, z, (grid, temp) if label == "mpg_reio" else None)
                rows.append(dict(simulation=label, z=z, z_rei=run.z_rei, heating_amplitude=run.amp,
                                 heating_slope=run.slope, Delta2_p_z3=run.delta2_p, n_p_z3=run.n_p, T0_K=temperature,
                                 kF_Mpc=kf, u0_eV_per_mp=hi+hei+heii,
                                 u0_HI_eV_per_mp=hi, u0_HeI_eV_per_mp=hei, u0_HeII_eV_per_mp=heii,
                                 u0_held_T_eV_per_mp=np.interp(z, grid, total_held),
                                 lambda_filt_Mpc=length, kF_filt_Mpc=1 / length))
    write_csv(args.output / "snapshot_histories.csv", rows)
    write_csv(args.output / "central_heating_history.csv", central_curve)
    write_csv(args.output / "central_boera_windows.csv", boera)
    write_csv(args.output / "thermal_diagnostics.csv", diagnostics)

    stats = []
    for z in np.unique([row["z"] for row in rows]):
        sample = [row for row in rows if row["z"] == z and row["simulation"].removeprefix("mpg_").isdigit()]
        if len(sample) < 3:
            continue
        u = np.array([row["u0_eV_per_mp"] for row in sample])
        l = np.array([row["lambda_filt_Mpc"] for row in sample])
        stats.append(dict(z=z, n=len(sample), pearson=pearsonr(u,l).statistic,
                          spearman=spearmanr(u,l).statistic, u0_min=u.min(), u0_max=u.max(),
                          lambda_min=l.min(), lambda_max=l.max()))
    if stats:
        write_csv(args.output / "fixed_redshift_correlations.csv", stats)
        plot(args.output, rows)


def plot(output, rows):
    """Compare the two wavenumbers and heating for central and whole-suite data."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "savefig.dpi": 180})
    fig, panels = plt.subplots(2, 2, figsize=(10, 7.3), layout="constrained")
    central = [row for row in rows if row["simulation"] == "mpg_central"]
    z = [row["z"] for row in central]
    history_axis = panels[0, 0]
    history_axis.plot(z, [row["kF_Mpc"] for row in central], "o-", color="#176487",
                      ms=3, label=r"$k_F$ measured")
    history_axis.plot(z, [row["kF_filt_Mpc"] for row in central], "s-", color="#ad5034",
                      ms=3, label=r"$k_{F,\mathrm{filt}}$ integrated")
    history_axis.set(xlabel="Redshift", ylabel=r"Wavenumber [comoving Mpc$^{-1}$]",
                     title="mpg_central: pressure smoothing", xlim=(4.55, 1.95))
    history_axis.legend(frameon=False, fontsize=9)

    heating_axis = panels[0, 1]
    heating_axis.plot(z, [row["u0_eV_per_mp"] for row in central], "o-",
                      color="#176d71", ms=3, label="Evolved early temperature")
    heating_axis.plot(z, [row["u0_held_T_eV_per_mp"] for row in central], "--",
                      color="#176d71", label="Held early temperature")
    heating_axis.set(xlabel="Redshift", ylabel=r"$u_0$ [eV/$m_p$]",
                     title="mpg_central: accumulated photoheating", xlim=(4.55, 1.95))
    heating_axis.legend(frameon=False, fontsize=9)

    comparisons = (("kF_Mpc", r"Measured $k_F$"), ("kF_filt_Mpc", r"Integrated $k_{F,\mathrm{filt}}$"))
    for axis, (key, title) in zip(panels[1], comparisons):
        for redshift, marker, color in [(4.5, "^", "#5a7291"), (3., "o", "#176d71"), (2., "s", "#bd6244")]:
            sample = [row for row in rows if row["z"] == redshift and row["simulation"].removeprefix("mpg_").isdigit()]
            heating = [row["u0_eV_per_mp"] for row in sample]
            wave = [row[key] for row in sample]
            r = pearsonr(heating, wave).statistic
            axis.scatter(heating, wave, marker=marker, c=color, s=22, alpha=0.8,
                         label=f"$z={redshift:g}$, $r={r:+.2f}$")
        axis.set(xlabel=r"Reconstructed $u_0$ [eV/$m_p$]",
                 ylabel=r"Wavenumber [comoving Mpc$^{-1}$]",
                 title=f"30 training runs: {title}")
        axis.legend(fontsize=8, frameon=False)
    fig.savefig(output / "heating_vs_filtering.png")
    fig.savefig(output / "heating_vs_filtering.pdf")


if __name__ == "__main__":
    main()
