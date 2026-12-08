# lace/cosmo — cosmology and linear-power compression

## Modules
- `base_cosmology.py` — `BaseCosmology`: abstract `compute_*` hooks + all shared derived quantities.
  - `get_linP_Mpc(z, k_iMpc, species="bc")` (Mpc^3), `get_linP_hMpc(z, k_hMpc)` ((Mpc/h)^3), `get_linP_kms(z, k_ikms)` ((km/s)^3).
  - `get_linP_Mpc_params(z, kp_Mpc)` → `{Delta2_p, n_p, alpha_p}`; `get_linP_kms_params(z, kp_kms)` → `{Delta2_star, n_star, alpha_star}`.
  - `get_dkms_diMpc(z)` = `get_dkms_dMpc(z)` = H(z)/(1+z) (same function, legacy name kept); `get_dkms_dhMpc`, `get_dAA_dMpc`, `get_drad_dMpc`, `get_ddeg_dMpc`, `get_darc_dMpc`.
  - `get_sigma8(z, species="bcnu")`, `get_growth_rate(z)`, `get_H0()`, `get_h()`.
  - Static batch helpers: `get_dkms_dMpc_for_cosmologies`, `get_linP_Mpc_params_for_cosmologies`, `get_linP_kms_params_for_cosmologies` (list of cosmologies → arrays shaped (ncosmo, nz)).
- `cosmology.py` — `Cosmology(cosmo_params_dict=None, cosmo_label=None, camb_kmax_Mpc=200.0)`: CAMB-backed implementation; `Cosmology.from_dict(params)`; `get_CAMBdata()`, `get_background_params()`, `get_background_changes(params)`, `same_background(params)`, `get_primordial_params()`, `get_mnu()`, `print_info()`.
- `rescale_cosmology.py` — `RescaledCosmology(fid_cosmo, new_params_dict)`: fiducial P(k) × primordial ratio; `IncompatibleBackgroundError`; `get_linP_Mpc_scaling(k_iMpc)`; inverse map (fixed background, closed form): `RescaledCosmology.primordial_for_linP_Mpc_params(fid_cosmo, z, kp_Mpc, Delta2_p, n_p, alpha_p=None)` -> `{As, ns, nrun}`, `RescaledCosmology.from_linP_Mpc_params(...)` -> cosmology.
- `parameters.py` — `normalize_cosmology_params` (aliases), `CAMB_PARAMETERS`, `COSMOLOGY_PARAMETERS`, `THETA_PARAMETERS`.
- `labeled_cosmologies.py` — `get_cosmo_params_dict_from_label(label)`, `get_sim_suite_cosmologies("mpg"|"nyx")`, `COSMOLOGY_LABELS`, `DEPRECATED_LABELS`, `DEFAULT_NYX_VERSION`.
- `thermal_broadening.py` — `thermal_broadening_kms(T_0)` = 9.1·sqrt(T0/1e4) km/s; inverse `T0_from_broadening_kms`.

## Call chain
`Cosmology(...)` → `normalize_cosmology_params` → `_build_camb_params` (fills defaults, BBN `YHe`, fluid/ppf dark energy) → CAMB is run lazily:
- `_ensure_camb_results()` → `camb.get_background` for H(z), D_A (cheap).
- `_ensure_camb_results(full=True)` → `camb.get_results` on z∈[0,10] (256 pts), kmax=`camb_kmax_Mpc`; builds `linP_Mpc_bc_interp` (var 8, delta_nonu) and `linP_Mpc_bcnu_interp` (var 7, delta_tot).
`get_linP_Mpc_params(z, kp)`: quadratic fit of ln P vs ln(k/kp) on 100 log points k/kp∈[0.5,2] (`LINP_FIT_K_OVER_KP`); `Delta2_p = exp(c0)·kp^3/(2π²)`, `n_p = c1`, `alpha_p = 2·c2`.
`get_linP_kms_params(z, kp_kms)`: converts `kp_Mpc = kp_kms·get_dkms_dMpc(z)` and reuses the Mpc fit.

## Labels (`get_cosmo_params_dict_from_label`)
- Fiducials: `Planck18_wonu` (default; mnu=0, DESI P1D baseline), `Planck18_wnu` (mnu=0.06), `Planck18_noBAO_wnu`. Old `Planck18`, `Planck18_mnu`, `Planck18_noBAO` map via `DEPRECATED_LABELS` with a warning.
- Variations: `Planck18_{high,low}_omh2`, `Planck18_{high,low}{1s,3s}_omh2`, `Planck18_h74`, `Planck18_mnu03`, `Planck18_mnu03_varh`, `DESIDR2_ACT`, `Planck18_nyx`, `Planck18_mpg`.
- Simulations: `mpg_<sim>` (reads `<data_path>/sim_suites/Australia20/mpg_emu_cosmo.npy`), `nyx_<sim>` (reads `<nyx_path>/nyx_emu_cosmo_<nyx_version>.npy`), `accel2`/`ACCEL2_6144_160`, `sherwood`/`Sherwood_2048_40`.

## Units and conventions
- Everything is comoving Mpc and 1/Mpc unless the name says `hMpc` or `kms`. `kp_Mpc` (emulator pivot; production GP bundles use 0.7) ≠ `kp_kms` (compressed-parameter pivot; archives use 0.009 s/km at `z_star=3`) ≠ CAMB primordial `pivot_scalar` (0.05 1/Mpc).
- `species="bc"` (CDM+baryons) is the default for linP and linP params; `get_sigma8` defaults to `"bcnu"` (total matter). Only `"bc"`/`"bcnu"` are accepted.
- `compute_growth_rate` returns CAMB fσ8/σ8 rescaled by σ8_tot/σ8_cb, interpolated on CAMB transfer redshifts.
- Param aliases: `omegabh2`→`ombh2`, `omegach2`→`omch2`, `omegak`→`omk`, `logA`→`As=exp(logA)/1e10`, `theta`/`theta_MC_100`→`cosmomc_theta`/100. Only one theta name; theta + `H0` together raises ValueError.

## Pitfalls
- `compute_linP_Mpc` raises ValueError outside the CAMB interpolator range (z∈[0,10], k up to ~`camb_kmax_Mpc`); z and k must be 0-D or 1-D. 1-D z returns a (nz, nk) grid.
- `RescaledCosmology` only rescales `As, ns, nrun, nrunrun`, requires fiducial `pivot_scalar == 0.05`, and raises `IncompatibleBackgroundError` for any background change (H0, omch2, mnu, nnu, w, theta...). `new_params_dict` is NOT passed through `normalize_cosmology_params`: an alias such as `logA` is silently ignored (no rescaling). Use canonical names.
- `RescaledCosmology.get_linP_Mpc_params` caches the fiducial fit on the fiducial object per (z, kp, species) and adds the analytic ln-scaling fit; `nrunrun` is projected (approximate). Validate against fresh CAMB when changing it (the test file was removed with the test-suite trim).
- `Cosmology.same_background` contains unreachable code after its `return`; the live logic is `get_background_changes`.
- `labeled_cosmologies.DEFAULT_NYX_VERSION` ("models_Nyx_Mar2025_with_CGAN_val_3axes") is not the `NyxArchive` default version (`"Sept2025_include_Nyx_fid_rseed"`, whose cosmology file is `nyx_emu_cosmo_models_Nyx_<version>.npy`). `nyx_*` labels may therefore read a different catalogue than the archive.
- The first full CAMB call is the slow step (seconds); avoid constructing many `Cosmology` objects in loops — use `RescaledCosmology` when only primordial parameters change.
