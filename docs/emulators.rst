Emulators
=========

The supported emulator factory is ``lace.emulator.set_emulator(emulator_label)``.
Four labels are supported: ``CH24_mpgcen_gpr`` (MP-Gadget suite, central
simulation included), ``CH24_nyxcen_gpr`` (Nyx suite, central simulation
included), which cup1d calls ``lace_mpg`` and ``lace_nyx``, ``lace_mpg_u0``
and ``lace_mpg_kF`` (below). All are
:class:`lace.emulator.gp_emulator_multi.GPEmulator` instances that predict the
flux P1D in Mpc units from linear-power (``Delta2_p``, ``n_p`` and, for Nyx,
``alpha_p``) and IGM (``mF``, ``sigT_Mpc``, ``gamma``, ``kF_Mpc``) parameters.
``GPEmulator`` also trains the variants without the central simulation
(``CH24_mpg_gpr``, ``CH24_nyx_gpr``); their bundles are not distributed.
The neural-network emulators of earlier releases were removed (see the Git
history); the training workflow is ``notebooks/emulator/training_emulator.py``.

``lace_mpg_u0``
---------------

``lace_mpg_u0`` extends ``CH24_mpgcen_gpr`` to the scales of high-resolution
data. It has the same training simulations and normalization, and

- ``kmax_Mpc = 6`` 1/Mpc instead of 4.25;
- a second pressure input, ``u0_eV_per_mp``: the energy injected by
  photoheating per unit gas mass up to the redshift of the snapshot, in eV per
  proton mass (:func:`lace.archive.thermal_histories.add_heating`);
- seven basis functions (``func_poly7``) instead of five;
- one GP for all mean fluxes, with a Matern 5/2 kernel plus white noise, for the
  coefficients of an orthonormalized basis. Its P1D has continuous derivatives
  with respect to every input except across the nodes of the mean-flux
  normalization table, which is interpolated linearly.

``scripts/developers/lace_mpg_u0/`` trains it, its leave-one-out models, and
writes its covariance.

``lace_mpg_kF`` is the same emulator without ``u0_eV_per_mp``: same simulations,
basis, kernel and scales, and the six inputs of ``CH24_mpgcen_gpr``. It separates
the effect of ``u0`` from that of the new training. The same scripts train it
with ``LACE_LABEL=lace_mpg_kF``.

Emulator errors
---------------

The leave-one-out relative covariance of each supported emulator is stored as
``data/covariance/l1O_cov_<emulator_label>.npy`` and read by cup1d to add the
emulator error to the likelihood. ``notebooks/emulator/compute_cov.py``
regenerates it (``scripts/developers/lace_mpg_u0/train.py`` for ``lace_mpg_u0`` and ``lace_mpg_kF``).

The emulator training range, parameter conventions, and returned P1D units
are defined by the selected training archive. Requesting wavenumbers outside
the training range may require extrapolation and should be treated carefully.


What LaCE provides to the cup1d likelihood
------------------------------------------

cup1d (native) and lya_interface (Cobaya) use LaCE through
``cup1d.emulator.factory.Emulator``. The full evaluation chain, with the YAML
key behind every choice, is described in the cup1d documentation, page
"How the likelihood is evaluated" (``cup1d/docs/likelihood_evaluation.rst``).
LaCE contributes the following pieces.

GP emulator
   The cup1d YAML key ``emulator_label`` selects ``lace_mpg``
   (``CH24_mpgcen_gpr``), ``lace_nyx`` (``CH24_nyxcen_gpr``), ``lace_mpg_u0`` or ``lace_mpg_kF``, loaded with
   :func:`lace.emulator.emulator_manager.set_emulator`. The inputs
   (``GPEmulator.emu_params``) are ``Delta2_p``, ``n_p`` (and ``alpha_p`` for
   Nyx), ``mF``, ``sigT_Mpc``, ``gamma`` and ``kF_Mpc`` (and ``u0_eV_per_mp`` for ``lace_mpg_u0``), one value per
   (point, redshift) row. :meth:`lace.emulator.gp_emulator_multi.GPEmulator.emulate_p1d_Mpc`
   takes these inputs as scalars or as columns of equal length, and one
   shared ``k_iMpc`` grid or one grid per row, and returns ``P1D_Mpc`` with
   shape ``(n_row, n_k)``. cup1d flattens a batch of points and redshifts into
   ``n_batch * n_z`` rows and makes one call per likelihood evaluation;
   the GP experts (overlapping bins in mean flux) each predict all their rows
   at once.

Normalisation
   The GP predicts the five coefficients of a polynomial in ``k/kmax_Mpc``
   (``func_poly``) for ``ln(P1D/P_norm)``. ``P_norm(k; mF)`` is the reference
   P1D stored in ``ff_mpgcen.npy`` (``input_norm``), interpolated in mean flux
   (``norm_imF``) and in ``k``. The file is found beside an external
   ``GPmodels`` root, in the data path, or through ``normalization_path``.

Domain
   ``kmin_Mpc = 0.02``, ``kmax_Mpc = 4.25`` 1/Mpc (6 for ``lace_mpg_u0`` and ``lace_mpg_kF``) and ``z_max = 5.5`` are set
   per label in ``GPEmulator.__init__`` (not stored in the bundle).
   ``emulate_p1d_Mpc`` only warns (with ``verbose=True``) outside this range;
   cup1d raises instead: ``check_emulator_k_range`` compares the largest data
   wavenumber of every redshift, converted with the fiducial ``H(z)/(1+z)``,
   with ``kmax_Mpc``, and ``Emulator.check_redshifts`` requires
   ``2.0 <= z <= z_max`` (LaCE stores no lower limit; 2.0 is the lowest
   training snapshot, ``cup1d.emulator.factory.TRAINING_ZMIN``).

Linear-power pivot
   The pivot of ``Delta2_p``, ``n_p`` and ``alpha_p`` is the bundle's
   ``kp_Mpc`` (0.7 1/Mpc for both CH24 bundles, from ``meta.npy``).

Emulator covariance
   ``data/covariance/l1O_cov_<emulator_label>.npy`` (internal label, e.g.
   ``l1O_cov_CH24_mpgcen_gpr.npy``) is a pickled dictionary with the relative
   leave-one-out covariance on a ``(z, k_iMpc)`` grid (``zz_zk``,
   ``k_iMpc_zk``, ``cov_zk``; ``cov_k`` holds the per-redshift blocks; older
   files use ``k_Mpc`` keys, translated by
   :func:`lace.conventions.canonicalize_unit_keys`). cup1d maps it onto the
   data bins, multiplies it by the outer product of the smooth data P1D and
   by ``cov_factor.val_emu`` squared, and keeps the structure selected by
   ``emu_cov_type`` (``full``, ``block`` or ``diagonal``).

Cosmology and rescaling
   The fiducial cosmology (cup1d YAML ``fid_cosmo_label``, default
   ``Planck18_wonu``) is a :class:`lace.cosmo.cosmology.Cosmology` built from a
   named cosmology of :mod:`lace.cosmo.labeled_cosmologies` (see
   :doc:`cosmology`). CAMB runs once, on ``z = linspace(0, 10, 256)`` up to
   ``camb_kmax_Mpc = 200`` 1/Mpc, and the linear power is interpolated from
   that run. For every trial point cup1d builds a
   :class:`lace.cosmo.rescale_cosmology.RescaledCosmology` of the fiducial
   when only ``As``, ``ns``, ``nrun`` or ``nrunrun`` change (no new CAMB run;
   the primordial pivot must be 0.05 1/Mpc); a point that changes the
   background raises ``IncompatibleBackgroundError`` and cup1d builds a new
   ``Cosmology`` (new CAMB run).

Linear-power parameters
   :meth:`lace.cosmo.base_cosmology.BaseCosmology.get_linP_Mpc_params` fits a
   quadratic in ``ln(k/kp)`` to ``ln P_lin`` on 100 log-spaced points with
   ``k/kp`` in ``[0.5, 2]`` and returns ``Delta2_p``, ``n_p`` and
   ``alpha_p``. ``RescaledCosmology.get_linP_Mpc_params`` returns the cached
   fiducial fit plus the analytic shift of the primordial change.
   ``get_linP_Mpc_params_for_cosmologies`` and
   ``get_dkms_dMpc_for_cosmologies`` evaluate a batch of cosmologies at all
   redshifts. The compressed parameters :math:`\Delta^2_\star`,
   :math:`n_\star` (and :math:`\alpha_\star`) stored as sampler blobs come
   from ``get_linP_kms_params`` at the cup1d YAML keys ``z_star`` (3) and
   ``kp_kms`` (0.009 s/km).

Model assets, compatibility, and trust
--------------------------------------

Use external assets with an installed wheel, for example:

.. code-block:: python

   from lace.emulator import set_emulator
   emulator = set_emulator("CH24_mpgcen_gpr", model_path="/data/lace/GPmodels/CH24_mpgcen_gpr")

The associated ``ff_mpgcen.npy`` is resolved beside the external ``GPmodels``
root, from ``data_path``, or explicitly with ``normalization_path``. Loading
never creates directories; training creates its requested output directory.
L1O weights are historical validation assets and are never distributed: the
training and validation notebooks require an explicit, non-blank path.

Newly trained bundles include one JSON manifest per full or leave-one-out
model, checked before normalization data, NumPy object arrays, and pickle
checkpoints are read. It records schema, identity, excluded simulation,
provenance, LaCE/Python/dependency versions, and checksums.
Checksums detect damaged trusted bundles; they do not make arbitrary pickles
safe. Load weights only from a trusted source. Existing full CH24 bundles use
the documented legacy policy: they remain usable but their historical training
provenance is unknown. LaCE pins scikit-learn because pickle compatibility is
not guaranteed across releases. Retrain or migrate a model and numerically
validate representative predictions before changing the supported pin.
