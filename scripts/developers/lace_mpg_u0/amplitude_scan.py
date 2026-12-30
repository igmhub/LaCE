"""Leave-one-out error of lace_mpg_u0 for a kernel amplitude (python amplitude_scan.py 1e2): the other parameters re-optimized."""
import sys
import time

import numpy as np
from fast_gp import left_out_residuals, objective, optimize

from lace.archive.gadget_archive import GadgetArchive
from lace.emulator import set_emulator

emulator = set_emulator("lace_mpg_u0")
gp = emulator.gp[0]
x, y = gp.X_train_, gp.y_train_
theta = gp.kernel_.theta
value, gradient = objective(theta, x, y)
print("check against scikit-learn: lnL", -value, gp.log_marginal_likelihood_value_)
archive = GadgetArchive(postproc="Cabayol23_fixp3d")
data = archive.get_training_data(emu_params=emulator.emu_params[:-1], average="both", z_max=5.5)
groups = np.array([d["sim_label"] for d in data] + ["mpg_central"] * 11)
nominal = np.array([np.isclose(d["val_scaling"], 1) for d in data] + [True] * 11)
k = data[0]["k_iMpc"]
k = k[(k > 0) & (k < 6)]
basis = np.column_stack([emulator.func_poly(k / 6, *row) for row in np.eye(7)]) @ emulator.coeff_transform.T
for amplitude in map(float, sys.argv[1:]):
    tick = time.time()
    fixed = np.log(amplitude)
    start = np.r_[fixed, theta[1:-1] - 0.25 * (theta[0] - fixed), theta[-1]]
    bounds = [(fixed, fixed)] + [(np.log(1e-2), np.log(1e4))] * x.shape[1] + [(np.log(1e-9), np.log(10))]
    point, lnl, n = optimize(x, y, start, bounds)
    error = np.expm1(-(left_out_residuals(point, x, y, groups) * emulator.tscalings_std) @ basis.T)[nominal & (groups != "mpg_central")]
    rms = [round(100 * float(np.sqrt(np.mean(error[:, (k >= a) & (k < b)] ** 2))), 3) for a, b in ((0.05, 1), (1, 3), (3, 4.25), (4.25, 6))]
    print(f"amplitude {amplitude:g} lnL {lnl:.1f} rms% {rms} lengths {np.round(np.exp(point[1:-1]), 1)} noise {np.exp(point[-1]):.2e} "
          f"{n} evaluations {time.time() - tick:.0f} s", flush=True)
