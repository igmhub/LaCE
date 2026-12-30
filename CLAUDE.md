@AGENTS.md

# LaCE quick map (for Claude)

`lace` computes linear-power summaries with CAMB, reads Lyα P1D simulation archives (MP-Gadget `mpg_*`, Nyx `nyx_*`), and loads/trains GP P1D emulators (P1D in Mpc from `Delta2_p, n_p[, alpha_p], mF, sigT_Mpc, gamma, kF_Mpc`). cup1d and ForestFlow (sibling repos) import it; keep it free of imports from them. Working rules, unit contracts and validation policy are in AGENTS.md (imported above).

## Layout
- `lace/cosmo/` — `Cosmology` (CAMB), `RescaledCosmology`, named cosmologies, linP compression. Has CLAUDE.md.
- `lace/archive/` — `BaseArchive` selection/averaging, `GadgetArchive`, `NyxArchive`. Has CLAUDE.md.
- `lace/emulator/` — `set_emulator` factory, `GPEmulator`, model manifests, L1O covariance inputs. Has CLAUDE.md.
- `lace/configuration/paths.py` — external data paths (see below); `cli.py` → console script `set_nyx_path`.
- `lace/configuration/versions.py` — `NYX_VERSION` / `NYX_FILE_STEM`: the default Nyx release for LaCE, cup1d and ForestFlow (change it only here).
- `lace/conventions.py` — canonical keys (`k_iMpc`, `P1D_Mpc`, ...), `canonicalize_unit_keys` for legacy files.
- `lace/plotting/` — `ArchivePlotter`, `EmulatorPrecisionPlotter`, L1O covariance plots, `apply_house_style`.
- `lace/utils/` — `purge_chains`, `ExceptionList`, `split_string`.
- `lace/setup_simulations/` — only stale `__pycache__`, no source; ignore.
- `data/` — in-checkout assets: `GPmodels/<label>/`, `ff_mpgcen.npy` (P1D normalization), `covariance/l1O_cov_*.npy`, `sim_suites/{Australia20,post_768}`.
- `scripts/developers/` — rebuild caches: `save_gadget_archive_cache.py`, `save_nyx_archive_cache.py`, `save_mpg_emu_cosmo.py`, `save_nyx_emu_cosmo.py`, `save_*_IGM.py`.
- `notebooks/` — Jupytext `.py` sources: `tutorials/Tutorial_{bookkeeping,cosmo,emulator}.py`; `emulator/training_emulator.py` (only GP training driver), `compute_cov.py`.
- `docs/` — Sphinx (`workflow.rst`, `emulators.rst`, `archives.rst`, `conventions.rst`).

## Entry points
```python
from lace.cosmo.cosmology import Cosmology            # cosmo_label="Planck18_wonu" by default
cosmo = Cosmology(cosmo_label="Planck18_wnu")         # or Cosmology(cosmo_params_dict={...})
cosmo.get_linP_Mpc(z, k_iMpc)                         # Mpc^3, species="bc" default
cosmo.get_linP_Mpc_params(z, kp_Mpc=0.7)              # Delta2_p, n_p, alpha_p (emulator inputs)
cosmo.get_linP_kms_params(3.0, 0.009)                 # Delta2_star, n_star, alpha_star (compressed params)
cosmo.get_dkms_dMpc(z)                                # H(z)/(1+z), km/s per Mpc

from lace.archive.gadget_archive import GadgetArchive # postproc="Cabayol23_fixp3d" default
from lace.archive.nyx_archive import NyxArchive       # needs Nyx HDF5 (get_nyx_path)
arch = GadgetArchive(); train = arch.get_training_data(emu_params); test = arch.get_testing_data("mpg_central")

from lace.emulator import set_emulator                # "CH24_mpgcen_gpr" | "CH24_nyxcen_gpr" | "lace_mpg_u0" | "lace_mpg_kF" only
emu = set_emulator("CH24_mpgcen_gpr"); P = emu.emulate_P1D_Mpc(test[0], k_iMpc)  # shape (n_models, nk)
from lace.emulator.central_parameters import get_central_parameters_z3  # emulator inputs without an archive
```

## Data / model locations (never hard-code machine paths)
- `lace.configuration.get_data_path(data_path=None)`: explicit arg > `paths.data_path` in `~/.config/lace/paths.toml` > `<repo>/data` (via `get_path_repo()`). Set with `set_data_path`.
- `get_nyx_path(nyx_path=None)`: explicit arg > `paths.nyx_path` in the same TOML > `DEFAULT_NYX_PATH` (NERSC). Set with `set_nyx_path` or the `set_nyx_path` CLI.
- `get_paths_config_path()` returns the TOML location. No environment variables are used.
- Emulators/archives also accept `model_path=`, `data_path=`, `normalization_path=`, `nyx_path=`, `nyx_file=` overrides.

## Tests (python: `~/miniconda3/envs/lace/bin/python`)
- One reference-value regression (~2 s, needs the packaged model): `tests/test_emulator.py::test_ch24_mpgcen_gpr_emulation` (`CH24_mpgcen_gpr` P1D in Mpc units vs stored numbers, rtol 1e-6).
- Full suite: `pytest -q` (`make test` also reinstalls with pip first). Docs: `make docs`.
