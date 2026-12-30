# lace/emulator — GP P1D emulators

## Modules
- `emulator_manager.py` — `set_emulator(label, *, model_path, data_path, normalization_path)`: public factory; `SUPPORTED_EMULATORS = ("CH24_mpgcen_gpr", "CH24_nyxcen_gpr", "lace_mpg_u0", "lace_mpg_kF")`. Re-exported as `lace.emulator.set_emulator`.
- `gp_emulator_multi.py` — `GPEmulator` (load or train), `func_poly` (5-sigmoid basis), `optimizer` (L-BFGS-B for sklearn GP).
- `model_manifest.py` — `load_manifest`, `write_manifest`, `manifest_path`, `sha256`, `runtime_versions`, `ModelBundleError`, `MODEL_SCHEMA_VERSION`.
- `central_parameters.py` — `CENTRAL_PARAMETERS_Z3`, `get_central_parameters_z3(label)`: z=3 central-sim emulator inputs (no archive needed).
- `covariance.py` — `data_for_l10_lace(archive, emulator_label, model_path, suite)`: leave-one-out residual inputs for the emulator covariance (`data/covariance/l1O_cov_<label>.npy` are the products).
- `smoothing_manager.py` — `apply_smoothing(emulator, data)`: adds `P1D_Mpc_smooth` to archive entries in place (returns None).
- `poly_p1d.py` — `PolyP1D`, `fit_polynomial`: legacy log-polynomial P1D fits (used by `apply_smoothing` "polyfit" branch only).

## Labels → configuration (`GPEmulator.__init__`)
| label | emu_params (order matters) | training archive / central |
|---|---|---|
| `CH24_mpgcen_gpr` (supported) | `Delta2_p, n_p, mF, sigT_Mpc, gamma, kF_Mpc` | `GadgetArchive`; adds `mpg_central` |
| `CH24_nyxcen_gpr` (supported) | `Delta2_p, n_p, alpha_p, mF, sigT_Mpc, gamma, kF_Mpc` | `NyxArchive`; adds `nyx_central` |
| `lace_mpg_u0` (supported) | `Delta2_p, n_p, mF, sigT_Mpc, gamma, kF_Mpc, u0_eV_per_mp` | `GadgetArchive`; adds `mpg_central`; `u0` from `archive/thermal_histories.py` |
| `lace_mpg_kF` (supported) | `Delta2_p, n_p, mF, sigT_Mpc, gamma, kF_Mpc` | as `lace_mpg_u0`, without `u0` (control) |
| `CH24_mpg_gpr`, `CH24_nyx_gpr` | same as above | no central sim; accepted by `GPEmulator` only, no bundle in `data/GPmodels/` |
- `lace_mpg_u0` and `lace_mpg_kF` differ from the common settings below: `kmax_Mpc=6`, `func_poly7` (7 sigmoids), one GP (no mean-flux experts), kernel constant x Matern(ν=2.5) + white noise, targets = coefficients of the orthonormalized basis (`coeff_transform` in `meta.npy` takes them back to `func_poly7`'s). Leave-one-out models keep `mpg_central` unless it is the box left out. Training, covariance: `scripts/developers/lace_mpg_u0/` (`LACE_LABEL=lace_mpg_kF` for the second).
- Common (CH24): `emu_type="gpolyfit"`, `kmin_Mpc=0.02`, `kmax_Mpc=4.25` (1/Mpc), `z_max=5.5`, `average="both"`, `val_scaling=None` (→ archive default), Matern(ν=0.5) kernel, `ndeg=5`, `nelem_max=1200`.
- Units: `Delta2_p, n_p, alpha_p` at `kp_Mpc` stored in the bundle `meta.npy` (0.7 1/Mpc for both shipped bundles; `emu.kp_Mpc`); `sigT_Mpc` in Mpc; `kF_Mpc` in 1/Mpc; `mF` = mean transmitted flux; output P1D in Mpc on `k_iMpc` in 1/Mpc.

## Load chain
`set_emulator` → `GPEmulator(train=False)`: `get_data_path` → folder `<data_path>/GPmodels/<label>/` (or `model_path`) → `_normalization_path` (explicit, else `<folder>/../../ff_mpgcen.npy`, else `<data_path>/ff_mpgcen.npy`) → `load_manifest` (sha256 of `meta.npy`, `n{i}_full.pkl`, normalization file; schema; scikit-learn version) → `_load_normalization` (`input_norm`, `norm_imF` = interp in mF) → `_load_emu` (unpickles GP experts; overwrites `kmin_Mpc`, `kp_Mpc`, scalings, mF bins from meta).

## Predict chain
`emulate_P1D_Mpc(model, k_iMpc)` (canonical) → `emulate_p1d_Mpc` → `_prepare_model_input` (dict of scalars or equal-length 1-D arrays; missing key → ValueError) → `predict` → `_predict_rows`: standardize, pick mF expert(s) (central + overlapping neighbours, averaged) → 5 coefficients → `P1D = exp(func_poly(k/kmax_Mpc, *coeff)) * norm(k, mF)`.

## Train chain (only driver: `notebooks/emulator/training_emulator.py`)
`GPEmulator(archive=..., emulator_label=..., train=True, drop_sim=None)` → `archive.get_training_data(emu_params, drop_sim, average, val_scaling, z_max)` (+ `get_testing_data("<suite>_central")` if `*cen*` and no `drop_sim`) → `_initialize` → `_buildTrainingSets` (fit `func_poly` to log(P1D/norm) for k<kmax; drop non-finite rows) → standardize → split by mF percentiles into ceil(N/1200) overlapping experts → fit → `_save_emu` (pickles, `meta*.npy`, manifest with provenance).

## Pitfalls
- `GPEmulator`'s default `emulator_label` is `"CH24_nyx_gpr"` (unsupported, no shipped bundle). Always pass a label, preferably via `set_emulator`.
- All labels use the same normalization file `ff_mpgcen.npy`, and its checksum is bound in each manifest: a different normalization file fails `load_manifest` with `ModelBundleError`.
- `load_manifest` raises `ModelBundleError` when installed scikit-learn ≠ the version recorded in the manifest (pyproject pins `scikit-learn==1.5.2`). Missing manifest → only a "legacy bundle" UserWarning.
- Out-of-range k is only warned about with `verbose=True`; `emulate_p1d_Mpc` never clips. Parameter-space extrapolation is never checked.
- Output is always 2-D `(n_models, nk)`, even for scalar inputs. `k_iMpc` may be 1-D (shared) or 2-D with one row per model.
- `prime_prediction_cache(calls)` makes `predict` read ONLY the cache: an uncached row raises KeyError until `clear_prediction_cache()`.
- `emulate_P1D_Mpc(return_covar=True)` or `z=...` raise NotImplementedError (no GP covariance in production).
- L1O bundles: `drop_sim="mpg_3"` → `drop_mpg_3.pkl` experts, `meta_mpg_3.npy`, `manifest_drop_mpg_3.json`. The central sim is never added for L1O models.
- `data_for_l10_lace`: hard-codes 14 Nyx / 30 MPG sims; its first `GPEmulator(...)` (used only for `kmax_Mpc`) ignores `model_path` and needs the default bundle; for Nyx it interpolates missing `kF_Mpc` in z.
- `apply_smoothing` branches `"k_bin"`, `"polyfit"`, `"k_bin_sm"` are legacy; `GPEmulator` only has `"gpolyfit"` (and a dormant `"gkbin"` path).
- `_save_emu` writes into `folder_save` = `<data_path>/GPmodels/<label>` unless `model_path` is given: training can overwrite shipped bundles.
