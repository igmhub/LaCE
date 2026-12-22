# Australia20 thermal histories

These developer scripts reconstruct cumulative photoheating at the mean baryon
density and compare it with the pressure-smoothing wavenumber measured in the
simulations and the Gnedin–Hui filtering wavenumber derived from their
temperature histories. The scripts take explicit paths and do not write to the
simulation archive.

## Reproduce the analysis

From the LaCE checkout, in the LaCE Python environment:

```bash
python scripts/developers/mpg_thermal_history/reconstruct.py \
    --suite data/sim_suites/Australia20 --manager /path/to/LaCE_manager \
    --output /path/to/results

```

Add `--central-only` to the reconstruction command to run just the central test
simulation. The `--manager` checkout supplies the historical HM12 table and
UVB generator. The script runs that trusted source with two in-memory
compatibility substitutions for its obsolete ASCII reader and NumPy trapezoid
function. The analysis used LaCE `01b3c89` and LaCE_manager `81d886a5`.

## Reconstruction and limits

- The UVB table is generated from each run's H I midpoint. The zoomed-in
  hydro temperature is supplied by the unrescaled archive (T_0) histories on
  (2 le z le 4.5). For earlier times, an optically thin mean-density parcel
  is evolved with equilibrium H and He abundances, adiabatic expansion,
  photoheating and approximate primordial cooling. Snapshot temperatures
  take over at (z=4.5); the early solution is not forced to match the first
  snapshot. The alternative column `u0_held_T_eV_per_mp` freezes (T_0(4.5))
  at higher redshift as a sensitivity check.
- Each species contributes its ion abundance per proton mass of gas times the
  TREECOOL heating rate. The saved heating amplitude multiplies the heating
  rate. The density exponent drops out at the mean density. Rates are
  interpolated in (log_{10}(1+z)) and log rate as in the public MP-Gadget
  implementation. The integrated heating begins at (z=18); the regenerated
  UVB is zero beyond its tabulated range. The Boera-window CSV instead
  integrates over the three windows of their Table 4.
- The result is a reconstruction from regenerated UVB tables, not a heating
  diagnostic from the original MP-Gadget timesteps. No original runtime
  TREECOOL files, high-redshift gas snapshots or 2019 cooling executable were
  used. The early-temperature comparison is a sensitivity test, not a
  calibrated uncertainty interval.
- The filtering integral uses the ForestFlow study convention, holding
  (T_0(4.5)) back to each run's H I midpoint. It is intentionally independent
  of the early gas model used for (u_0). Both archived `kF_Mpc` and integrated
  `kF_filt_Mpc` are comoving inverse lengths. `lambda_filt_Mpc` is the
  reciprocal (1/k_{F,mathrm{filt}}).

Sources: [Pedersen et al. (2021), §3](https://arxiv.org/pdf/2011.15127), [Boera et al. (2019), Eq. 2 and Table 4](https://arxiv.org/pdf/1809.06980), and [MP-Gadget cooling source](https://mp-gadget.github.io/MP-Gadget/cooling__rates_8c_source.html).

The packaged result is `lace/archive/mpg_thermal_histories.csv`. The table
covers all 30 hypercube simulations and the seven LaCE validation runs at their
archived redshifts. The seed, growth, neutrino, running and curved runs use the
central UVB prescription with their own Gadget background and heating records.
The filtering integral uses baryons plus CDM for its gravitational source.
For `mpg_reio`, `z_rei` is undefined for the midpoint-based prescription.
The calculation uses the LaCE_manager Puchwein UVB table and one-zone
temperature above the last snapshot for the filtering integral. The original
simulation names a TREECOOL file on another system, so its byte-level match
with the archived Puchwein table is unverified.
