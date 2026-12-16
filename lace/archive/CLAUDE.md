# lace/archive — simulation archives (MP-Gadget, Nyx)

## Modules
- `base_archive.py` — `BaseArchive`: `_set_labels` (builds `sim_label, ind_snap, ind_phase, ind_axis, ind_rescaling` arrays from `data`), `_average_over_samples(average, drop_axis)`, `get_training_data(emu_params, average, val_scaling, drop_sim, drop_z, drop_snap, drop_axis, z_min, z_max)`, `get_testing_data(sim_label, ind_rescaling, z_min, z_max, drop_axis, emu_params)`.
- `gadget_archive.py` — `GadgetArchive(postproc="Cabayol23_fixp3d", kp_Mpc=None, data_path=None, use_cache=True, z_star=3, kp_kms=0.009, ...)`; `MPG_SIM_REDSHIFTS` (2.0–4.5, step 0.25); `save_cache()`.
- `nyx_archive.py` — `NyxArchive(nyx_version=NYX_VERSION (lace/configuration/versions.py, the one place to change the default Nyx release for LaCE, cup1d and ForestFlow)", nyx_file=None, nyx_path=None, include_central=False, kp_Mpc=None, nfiles=18, use_cache=True, ...)`; `save_cache()`.
- `_gadget_io.py` — `read_gadget_paramfile`, `snapshot_redshifts`, `read_genic_paramfile`, `camb_from_genic` (only used when linP params are recomputed).

## Entry structure (`archive.data` is a list of dicts, one per sim × snapshot × phase × axis × rescaling)
- Labels: `sim_label`, `ind_snap`, `ind_phase`, `ind_axis`, `ind_rescaling`, `z`.
- Linear power at `kp_Mpc`: `Delta2_p`, `n_p`, `alpha_p`, `f_p`, `kp_Mpc`, `dkms_diMpc`; `star_params` = `{Delta2_star, n_star, alpha_star}` at (`z_star`, `kp_kms`); `cosmo_params` dict.
- IGM: `mF`, `T0`, `gamma`, `sigT_Mpc`, `kF_Mpc`, `val_scaling`.
- Power: `k_iMpc`, `P1D_Mpc`; if `also_P3D`: `k3d_iMpc`, `mu3d`, `P3D_Mpc`. On-disk legacy names (`k_Mpc`, `p1d_Mpc`, ...) are translated (`key_conv`, `canonicalize_unit_keys`).
- `list_sim_cube` (training hypercube), `list_sim_test`, `list_sim`, `list_sim_redshifts`, `list_sim_axes`, `scalings_avail`, `training_*` / `testing_*` defaults.

## Load chain
- Gadget: `__init__` → `_set_info_postproc` (dirs under `get_data_path()`/`sim_suites/...`, labels, defaults) → `_load_data` → `_read_cache` (`<fulldir>/archive_cache_<postproc>.npy`, checked against `_cache_signature` and `kp_Mpc`) or `_load_data_from_files` → per sim `_get_emu_cosmo` (reads `mpg_emu_cosmo.npy`; CAMB only if missing/`kp_Mpc` differs) → `_get_sim`/`_get_file_names` (JSON per phase/axis/snapshot) → `_set_labels`.
- Nyx: `get_nyx_path(nyx_path)` → HDF5 `models_Nyx_<nyx_version>.hdf5` (or `nyx_file`) → `_read_cache` (`archive_cache_<stem>.npy`, first in `get_data_path()/sim_suites/Nyx/` (where `save_cache` writes; 1.1 GB, 4 s vs 81 s for the HDF5), then beside the HDF5) or `_load_data_from_file` → `_get_emu_cosmo` (reads `nyx_emu_cosmo_models_Nyx_<nyx_version>.npy`) → entries → `_set_labels`.
- Rebuild caches with `scripts/developers/save_gadget_archive_cache.py --postproc ...` / `save_nyx_archive_cache.py`; cosmology caches with `save_mpg_emu_cosmo.py` / `save_nyx_emu_cosmo.py`. Do not regenerate as part of routine changes.

## Simulation labels
- MPG: hypercube `mpg_0`…`mpg_29`; tests `mpg_central, mpg_seed, mpg_growth, mpg_neutrinos, mpg_curved, mpg_running, mpg_reio`. `_sim2file_name` maps labels to dirs (`sim_pair_<i>`, `sim_pair_30` = central for Cabayol23*).
- Nyx: hypercube `nyx_0`…`nyx_{nfiles-1}` (HDF5 `cosmo_grid_<i>`; `cosmo_grid_14` is always skipped); tests `nyx_central, nyx_seed, nyx_cgan_base, nyx_cgan_val, nyx_3_ic, nyx_wdm, accel2, sherwood`. `include_central=True` moves `nyx_central` into `list_sim_cube`.

## Postproc / rescaling options
- Gadget `postproc`: `Pedersen21` (1 axis, `Australia20`, no P3D), `Cabayol23` / `Cabayol23_fixp3d` (3 axes × 2 phases, `post_768`, P3D; params from `Australia20`), `768_768`. `Cabayol23_fixp3d` reads `p1d_reshaped*` files for training sims and for `mpg_central`/`mpg_seed` only when those files exist.
- Gadget `ind_rescaling` from `scale_tau`: {1:0, 0.90:1, 0.95:2, 1.05:3, 1.1:4}; `val_scaling` stores the factor itself.
- Nyx `ind_rescaling`: 0 `native_parameters`, 1 `rescale_Fbar_fiducial`, 2–16 `thermal_grid_*`, 17–21 `new_thermal_lhd_*`; `val_scaling` = `tau_rescale_factor` (1 if absent).
- `get_testing_data` defaults: `ind_rescaling=1` for `nyx_central`/`nyx_seed`, else `testing_ind_rescaling` (0).

## Pitfalls
- Averaging (`average` = `both|axes|phases|individual`, `_`-joined, e.g. Cabayol23 default `"axes_phases_both"` returns all three sets concatenated): P1D/P3D are averaged as Σ(P·mF²)/(N·⟨mF⟩²), so `mF` must be averaged before `P1D_Mpc` (relies on dict key order).
- `_average_over_samples` is recomputed on every `get_training_data`/`get_testing_data` call (slow on big archives); `get_testing_data` always uses `average="both"`.
- `get_training_data(val_scaling=...)` takes a tau-rescaling *factor* (`entry["val_scaling"]`, e.g. 0.9/1/1.1, or `"all"`), validated against the factors in the data and matched with `np.isclose`; `get_testing_data(ind_rescaling=...)` takes an *index* (`scalings_avail`). Nyx factors are per-snapshot `tau_rescale_factor`s, so selecting a single factor there is rarely meaningful; use `"all"` (default).
- Entries with NaN in any requested `emu_params` or in `k_iMpc`/`P1D_Mpc` are silently dropped (print only with `verbose=True`). `A_lya, n_lya, omega_m, H_0, A_UVB` are accepted as params if `cosmo_params` exists.
- `drop_snap` strings are `"<sim>_<z>"` matched against `sim_label + "_" + str(z)`; `drop_sim` must be in `list_sim_cube`.
- Nyx derived IGM: `sigT_Mpc = thermal_broadening_kms(T0) / dkms_diMpc`; `kF_Mpc = 1/(1e-3·lambda_P)` (lambda_P in kpc); missing → NaN.
- Nyx linP recomputation (`force_recompute_linP_params` or new `kp_Mpc`) hard-codes `ombh2=0.02233`, `mnu=0`.
- `kp_Mpc=None` adopts the cached pivot; a different `kp_Mpc` forces CAMB for every sim (slow) and bypasses the archive cache.
- Missing-cache error messages mention `compute_nyx_emu_cosmo.py`, which does not exist; the scripts are `save_mpg_emu_cosmo.py` / `save_nyx_emu_cosmo.py`.
