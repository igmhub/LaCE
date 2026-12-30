"""Train lace_mpg_u0 (or, with LACE_LABEL=lace_mpg_kF, the same without u0), its leave-one-out models, and write its covariance.

    python train.py full                    # data/GPmodels/lace_mpg_u0
    python train.py l1o mpg_0 mpg_1 ...     # one model per left-out box, kernel re-optimized without it
    python train.py covariance              # data/covariance/l1O_cov_lace_mpg_u0.npy + error table

Leave-one-out models: $SCRATCH/lace_mpg_u0/GPmodels/lace_mpg_u0 (31 boxes: the 30 of the hypercube and mpg_central; each is
left out with all its mean-flux rescalings). The kernel optimization of each starts at the kernel of the full model.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
from fast_gp import optimize
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from lace.archive.gadget_archive import GadgetArchive
from lace.archive.thermal_histories import add_heating
from lace.configuration import get_data_path
from lace.emulator import set_emulator
from lace.emulator.gp_emulator_multi import GPEmulator
from lace.emulator.smoothing_manager import apply_smoothing

LABEL = os.environ.get("LACE_LABEL", "lace_mpg_u0")
assert LABEL in ("lace_mpg_u0", "lace_mpg_kF")
L1O = Path(os.environ["SCRATCH"]) / LABEL / "GPmodels" / LABEL
NORM = get_data_path(None) / "ff_mpgcen.npy"
BOXES = [f"mpg_{i}" for i in range(30)] + ["mpg_central"]
BANDS = ((0.05, 1), (1, 3), (3, 4.25), (4.25, 6))


def rms(error):
    k = K
    return " ".join(f"{100 * np.sqrt(np.mean(error[..., (k >= a) & (k < b)] ** 2)):.2f}" for a, b in BANDS)


def predict(emulator, archive, sim):
    """Raw, smoothed and emulated P1D of the 11 snapshots of a simulation at its own mean flux."""
    global K
    data = sorted(add_heating([dict(d) for d in archive.get_testing_data(sim)]), key=lambda d: d["z"])
    apply_smoothing(emulator, data)
    k = data[0]["k_iMpc"]
    use = (k > 0) & (k < emulator.kmax_Mpc)
    K = k[use]
    model = {name: np.array([d[name] for d in data]) for name in emulator.emu_params}
    return (np.array([d["z"] for d in data]), np.array([d["P1D_Mpc"][use] for d in data]),
            np.array([d["P1D_Mpc_smooth"][use] for d in data]), emulator.emulate_p1d_Mpc(model, K))


def main():
    task, archive = sys.argv[1], GadgetArchive(postproc="Cabayol23_fixp3d")
    if task == "full":
        tick = time.time()
        # near the optimum (amplitude_scan.py): the default starting kernel takes 5 minutes to the same place
        start = (ConstantKernel(99.0, (1e-3, 1e2)) * Matern([15, 210, 0.9, 19, 38, 47, 34], (1e-2, 1e4), nu=2.5)
                 + WhiteKernel(1.7e-5, (1e-9, 1e1)))
        # lace_mpg_kF: the kernel of GPEmulator, with the lengths of lace_mpg_u0
        emulator = GPEmulator(archive=archive, emulator_label=LABEL, train=True, initial_kernel=start if LABEL == "lace_mpg_u0" else None)
        print("kernel", emulator.gp[0].kernel_, "lnL", emulator.gp[0].log_marginal_likelihood_value_, f"{time.time() - tick:.0f} s")
    elif task == "l1o" and LABEL == "lace_mpg_kF":
        # the lengths of lace_mpg_u0 trained without the same box; amplitude and noise optimized without it
        for box in sys.argv[2:]:
            tick = time.time()
            other = GPEmulator(emulator_label="lace_mpg_u0", drop_sim=box, normalization_path=NORM,
                               model_path=L1O.parents[2] / "lace_mpg_u0/GPmodels/lace_mpg_u0")
            lengths = other.gp[0].kernel_.k1.k2.length_scale[:6]
            start = ConstantKernel(99.0, (1e-3, 1e2)) * Matern(lengths, "fixed", nu=2.5) + WhiteKernel(1.6e-3, (1e-9, 1e1))
            emulator = GPEmulator(archive=archive, emulator_label=LABEL, train=True, drop_sim=box, model_path=L1O,
                                  normalization_path=NORM, initial_kernel=start)
            _, _, smooth, emu = predict(emulator, archive, box)
            print("L1O", box, rms(emu / smooth - 1), emulator.gp[0].kernel_, f"{time.time() - tick:.0f} s", flush=True)
    elif task == "l1o":
        full = set_emulator(LABEL)
        gp = full.gp[0]
        rows = archive.get_training_data(emu_params=[p for p in full.emu_params if p != "u0_eV_per_mp"], average="both", z_max=5.5)
        groups = np.array([d["sim_label"] for d in rows] + ["mpg_central"] * 11)
        bounds = gp.kernel_.bounds
        # within a factor 5 of the full kernel: far away the covariance matrix is not positive definite
        near = np.clip(gp.kernel_.theta[:, None] + np.log(5) * np.array([-1, 1]), bounds[:, :1], bounds[:, 1:])
        for box in sys.argv[2:]:
            tick = time.time()
            # optimum without the box, standardized as GPEmulator does; its own optimizer then only confirms it
            x, y = gp.X_train_[groups != box], gp.y_train_[groups != box]
            point = optimize((x - x.mean(0)) / x.std(0), (y - y.mean(0)) / y.std(), gp.kernel_.theta, near)[0]
            if np.any(np.isclose(point, near[:, 0]) | (np.isclose(point, near[:, 1]) & (near[:, 1] < bounds[:, 1]))):
                print("L1O", box, "kernel at the edge of the local search")
            start = gp.kernel_.clone_with_theta(np.clip(point, bounds[:, 0], bounds[:, 1]))
            emulator = GPEmulator(archive=archive, emulator_label=LABEL, train=True, drop_sim=box, model_path=L1O,
                                  normalization_path=NORM, initial_kernel=start)
            _, _, smooth, emu = predict(emulator, archive, box)
            print("L1O", box, rms(emu / smooth - 1), emulator.gp[0].kernel_, f"{time.time() - tick:.0f} s", flush=True)
    elif task == "covariance":
        parts = []
        for box in BOXES:
            emulator = GPEmulator(emulator_label=LABEL, drop_sim=box, model_path=L1O, normalization_path=NORM)
            parts.append(predict(emulator, archive, box))
        zz, raw, smooth, emu = parts[0][0], *(np.array([p[i] for p in parts]) for i in (1, 2, 3))
        assert all(np.allclose(p[0], zz) for p in parts)
        rel = emu / smooth - 1
        per_box = 100 * np.sqrt((rel**2).mean((1, 2)))
        print("k bands", BANDS)
        print("leave-one-out, 30 boxes:", rms(rel[:30]), "| central:", rms(rel[30]), "| median box %.2f" % np.median(per_box))
        print("worst boxes:", [(BOXES[i], round(float(per_box[i]), 2)) for i in np.argsort(-per_box)[:5]])
        full = set_emulator(LABEL)
        for sim in ("mpg_central", "mpg_seed", "mpg_reio"):
            _, _, s, e = predict(full, archive, sim)
            print("full model,", sim, rms(e / s - 1))
        out = get_data_path(None) / "covariance" / f"l1O_cov_{LABEL}.npy"
        np.save(out, {
            "emulator_label": LABEL, "boxes": np.array(BOXES), "zz": zz, "k_iMpc": K, "k_iMpc_k": K,
            "zz_zk": np.repeat(zz, len(K)), "k_iMpc_zk": np.tile(K, len(zz)),
            "cov_k": np.cov(rel.reshape(-1, len(K)).T), "cov_zk": np.cov(rel.reshape(len(BOXES), -1).T),
            "P1D_Mpc_orig": raw, "P1D_Mpc_sm": smooth, "P1D_Mpc_emu": emu, "rel_diff": rel,
            "mask": np.ones(rel.shape[:2], dtype=bool)})
        print("saved", out)


if __name__ == "__main__":
    main()
