Cosmology
=========

``lace.cosmo`` provides the shared cosmology interface used by LaCE and its
downstream analyses. ``Cosmology`` evaluates the requested cosmology with
CAMB. ``RescaledCosmology`` reuses a fiducial cosmology when the background
parameters are fixed and only primordial linear-power parameters change.

Use ``RescaledCosmology`` for changes in ``As``, ``ns``, or ``nrun`` with the
same background. Analyses that change the background should construct a new
``Cosmology`` object so CAMB recomputes the expansion history and transfer
function. ``notebooks/cosmology/compare_rescaled_cosmology.py`` demonstrates
the fixed-background comparison against fresh CAMB calculations, including the
``Delta2_star``, ``n_star``, and ``alpha_star`` parameters used by cup1d.

The API reference documents the available linear-power and compressed-parameter
methods.

For prepared numerical evaluators, ``primordial_power_scaling`` in
``lace.cosmo.rescale_cosmology`` accepts fixed positive comoving k arrays and
explicit fiducial/new primordial parameters, with NumPy or ``jax.numpy`` as
the numerical namespace. ``primordial_summary_as_ns`` gives the exact shifts
of ``Delta2_p``, ``n_p`` and ``alpha_p`` when only ``As`` and ``ns`` vary. They
perform no CAMB work; callers must first verify that the background, transfer
function, species and primordial pivot are unchanged and cache the fiducial
power and summaries at their evaluation grids.

Named cosmologies
-----------------

``Cosmology(cosmo_label=...)`` accepts every label defined in
``lace.cosmo.labeled_cosmologies``: the Planck 2018 fiducials
(``Planck18_wonu``, the default, ``Planck18_wnu`` and ``Planck18_noBAO_wnu``),
reference variations around them (``Planck18_high_omh2``, ``Planck18_mnu03``,
``DESIDR2_ACT``, ...), and the simulation cosmologies: ``mpg_<sim>`` (read from
``sim_suites/Australia20/mpg_emu_cosmo.npy`` in the configured data path),
``nyx_<sim>`` (read from the configured Nyx path), ``accel2`` and ``sherwood``.
cup1d's ``set_cosmo`` uses the same labels.
