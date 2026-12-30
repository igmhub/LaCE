"""Lengths of the kernel without u0: fix some, optimize the rest, and compare the marginal likelihood, the leave-one-box-out error (same kernel for every box) and the response of the P1D to n_p at mpg_central, z = 3.

    LACE_LABEL=lace_mpg_kF python np_length.py n_p=20 Delta2_p=15      (lengths in training sd)
    ... kernel_lengths.py            the trained kernel
    ... kernel_lengths.py free       every length free

One case per call, so that several run at once. The other lengths stay free."""
import os
import sys
import time

import numpy as np
from fast_gp import covariance, left_out_residuals, optimize

from lace.archive.gadget_archive import GadgetArchive
from lace.archive.thermal_histories import add_heating
from lace.emulator import set_emulator

BANDS = ((0.05, 1), (1, 3), (3, 4.25), (4.25, 6))
emulator = set_emulator(os.environ.get("LACE_LABEL", "lace_mpg_kF"))
fixed = {name: float(value) for name, value in (word.split("=") for word in sys.argv[1:] if word != "free")}
gp, names = emulator.gp[0], list(emulator.emu_params)
x, y, theta = gp.X_train_, gp.y_train_, np.log(np.r_[gp.kernel_.k1.k1.constant_value, gp.kernel_.k1.k2.length_scale, gp.kernel_.k2.noise_level])
i_np = names.index("n_p")
tick = time.time()
if sys.argv[1:]:
    bounds = [(np.log(1e-3), np.log(1e2))] + [(np.log(1e-2), np.log(1e4))] * x.shape[1] + [(np.log(1e-9), np.log(10))]
    for name, length in fixed.items():
        theta[1 + names.index(name)] = np.log(length)
        bounds[1 + names.index(name)] = (np.log(length),) * 2
    theta, lnl, _ = optimize(x, y, theta, bounds)
else:
    lnl = gp.log_marginal_likelihood_value_
archive = GadgetArchive(postproc="Cabayol23_fixp3d")
rows = archive.get_training_data(emu_params=[p for p in names if p != "u0_eV_per_mp"], average="both", z_max=5.5)
groups = np.array([d["sim_label"] for d in rows] + ["mpg_central"] * 11)
nominal = np.array([np.isclose(d["val_scaling"], 1) for d in rows] + [True] * 11)
assert len(groups) == len(x)
k = rows[0]["k_iMpc"]
k = k[(k > 0) & (k < 6)]
to_lnp = lambda k: np.column_stack([emulator.func_poly(k / 6, *row) for row in np.eye(7)]) @ emulator.coeff_transform.T
error = np.expm1(-(left_out_residuals(theta, x, y, groups) * emulator.tscalings_std) @ to_lnp(k).T)[nominal & (groups != "mpg_central")]
rms = [round(100 * float(np.sqrt(np.mean(error[:, (k >= a) & (k < b)] ** 2))), 2) for a, b in BANDS]
central = next(d for d in add_heating([dict(d) for d in archive.get_testing_data("mpg_central")]) if np.isclose(d["z"], 3))
point = (np.array([central[p] for p in names]) - emulator.xscalings_mean) / emulator.xscalings_std
alpha = np.linalg.solve(covariance(theta, x), y)
steps = np.arange(-1, 4)


def ln_p1d(shift):
    """ln P1D (up to its normalization, which does not depend on n_p) at k = 1, 4, 5.5/Mpc."""
    at = point + shift * np.eye(len(names))[i_np]
    both = covariance(theta, np.vstack([x, at]))
    return (both[-1, :-1] @ alpha * emulator.tscalings_std) @ to_lnp(np.array([1.0, 4.0, 5.5])).T


slope = np.array([100 * (ln_p1d(s + 0.25) - ln_p1d(s - 0.25)) / 0.5 for s in steps])
print(f"fixed {fixed}: lnL {lnl:.1f}, leave-one-out rms% {rms}, lengths {np.round(np.exp(theta[1:-1]), 1)}, "
      f"noise {np.exp(theta[-1]):.1e}, {time.time() - tick:.0f} s\n   dlnP/dn_p [% per sd] at n_p = central {steps} sd, k = 4: {np.round(slope[:, 1], 1)}, "
      f"k = 5.5: {np.round(slope[:, 2], 1)}")
