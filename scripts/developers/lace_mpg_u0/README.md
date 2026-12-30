# lace_mpg_u0: training, leave-one-out errors, covariance

LaCE GP of the P1D to 6/Mpc with two pressure inputs, `kF_Mpc` and `u0_eV_per_mp` (definition: `docs/emulators.rst`).

- `train.py full`: the emulator, `data/GPmodels/lace_mpg_u0`.
- `run_l1o.sh`: the 31 leave-one-out models (30 boxes + mpg_central), `$SCRATCH/lace_mpg_u0/GPmodels`. The kernel is optimized again
  without each box, so the errors are not helped by the box itself.
- `train.py covariance`: `data/covariance/l1O_cov_lace_mpg_u0.npy`, and the errors printed per k band.
- `amplitude_scan.py`: errors against the amplitude of the kernel. `fast_gp.py`: marginal likelihood with a fast gradient.

Choices: the likelihood keeps growing with the kernel amplitude (10 to 1e5), the leave-one-out errors do not change (0.80-0.84% at
4.25-6/Mpc) and rounding errors grow (1e-5 in the P1D at 1e5, 3e-9 at 100): amplitude at most 100. The normalization is `ff_mpgcen.npy`, not
the mean of the boxes: they share their random phases, so their mean has 1-2% ripples that are cosmic variance (mpg_seed does not have them).

## lace_mpg_kF (2026-12-29)

The same without `u0_eV_per_mp`: `LACE_LABEL=lace_mpg_kF` before `train.py` and `run_l1o.sh` (its leave-one-out models need those of lace_mpg_u0). Its kernel has the
lengths of lace_mpg_u0; only amplitude and noise are optimized. Free lengths memorize the boxes through n_p (`kernel_lengths.py`). Results: cup1d
`scripts/validation/lace_mpg_kF/README.md`.
