# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: lace
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Compute the LaCE emulator covariance

# %%
# %load_ext autoreload
# %autoreload 2

from pathlib import Path

import numpy as np

import lace
from lace.archive import gadget_archive, nyx_archive
from lace.emulator.covariance import data_for_l10_lace
from lace.emulator import set_emulator
from lace.plotting import (
    plot_l1o_bias,
    plot_l1o_correlation,
    plot_l1o_covariance_robustness,
    plot_l1o_errors,
)

# %% [markdown]
# ## Load the emulator and matching archive

# %%
# emulator_label = "CH24_mpgcen_gpr"
emulator_label = "CH24_nyxcen_gpr"

if emulator_label == "CH24_mpgcen_gpr":
    suite = "mpg"
    archive = gadget_archive.GadgetArchive(postproc="Cabayol23_fixp3d")
elif emulator_label == "CH24_nyxcen_gpr":
    suite = "nyx"
    archive = nyx_archive.NyxArchive()
else:
    raise ValueError("Use CH24_mpgcen_gpr or CH24_nyxcen_gpr.")

emulator = set_emulator(emulator_label)

# %% [markdown]
# ## Run the leave-one-out calculation
#
# The L1O models are not distributed with LaCE. When prompted, provide their
# external root directory, such as
# ``/home/jchaves/Proyectos/projects/lya/data/lace/GPmodels_l10``. The selected
# emulator label must be a subdirectory of that root.
#
# The Nyx emulator covariance is restricted to $z \leq 4.2$, including the
# $z=4.2$ bin. Higher-redshift Nyx spectra are excluded before constructing
# the covariance, rather than retained as zero-valued masked entries. The MPG
# calculation continues to use every available redshift.

# %%
l1o_models_root_text = input("Root directory containing the L1O emulator directories: ").strip()
if not l1o_models_root_text:
    raise ValueError("An explicit non-blank L1O model root is required; L1O models are not distributed with LaCE.")
l1o_models_root = Path(l1o_models_root_text).expanduser()
l1o_model_path = l1o_models_root / emulator_label
if not l1o_model_path.is_dir():
    raise FileNotFoundError(
        f"L1O model directory does not exist: {l1o_model_path}"
    )

zz, k_iMpc, P1D_Mpc_orig, P1D_Mpc_sm, P1D_Mpc_emu, mask = data_for_l10_lace(
    archive,
    emulator_label,
    l1o_model_path,
    suite=suite,
)

redshift_mask = np.ones_like(zz, dtype=bool)
if suite == "nyx":
    redshift_mask = zz <= 4.2

zz = zz[redshift_mask]
P1D_Mpc_orig = P1D_Mpc_orig[:, redshift_mask]
P1D_Mpc_sm = P1D_Mpc_sm[:, redshift_mask]
P1D_Mpc_emu = P1D_Mpc_emu[:, redshift_mask]
mask = mask[:, redshift_mask]

rel_diff = P1D_Mpc_emu / P1D_Mpc_sm - 1
rel_diff[~mask] = 0
rel_diff[~np.isfinite(rel_diff)] = 0

rel_diff_zk = rel_diff.reshape(rel_diff.shape[0], -1)
rel_diff_k = rel_diff.reshape(-1, rel_diff.shape[-1])
cov_zk = np.cov(rel_diff_zk.T)
cov_k = np.cov(rel_diff_k.T)

# %% [markdown]
# ## Plot the covariance diagnostics

# %%
plot_l1o_correlation(cov_zk)

# %%
plot_l1o_errors(zz, k_iMpc, rel_diff, cov_zk)

# %% [markdown]
# ## Optionally store the covariance data

# %%
save_data = False

if save_data:
    # cup1d reads l1O_cov_<emulator_label>.npy (a pickled dict) to add the
    # emulator error to the likelihood: see
    # cup1d.likelihood.likelihood.emulator_covariance_path
    output_path = (
        Path(lace.__file__).resolve().parents[1]
        / "data"
        / "covariance"
        / f"l1O_cov_{emulator_label}.npy"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    covariance_data = {
        "zz": zz,
        "k_iMpc": k_iMpc,
        "k_iMpc_k": k_iMpc,
        # cov_zk is ordered redshift-major, as rel_diff_zk
        "zz_zk": np.repeat(zz, len(k_iMpc)),
        "k_iMpc_zk": np.tile(k_iMpc, len(zz)),
        "cov_k": cov_k,
        "cov_zk": cov_zk,
    }
    np.save(output_path, covariance_data)
    print(f"Saved {output_path}")

# %% [markdown]
# ## Check the emulator bias
#
# The mean leave-one-out residual is divided by the standard deviation inferred
# from the emulator covariance. Values close to zero indicate negligible bias;
# values approaching unity would mean that the mean offset is comparable to the
# assigned emulator uncertainty.

# %%
plot_l1o_bias(zz, k_iMpc, rel_diff, cov_zk)

# %% [markdown]
# ## Check covariance robustness
#
# We remove each simulation in turn and recompute the diagonal covariance
# errors. The curves show the scatter of the fractional change relative to the
# full-sample error. Small values mean that no individual simulation strongly
# controls the estimated covariance amplitude.

# %%
plot_l1o_covariance_robustness(zz, k_iMpc, rel_diff, cov_zk)

# %%
