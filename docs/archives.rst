Simulation archives
===================

LaCE supplies archive interfaces for the MPG Gadget and Nyx simulation suites.
Archives provide training and test snapshots, their cosmological and IGM
parameters, and P1D measurements. The concrete archive classes are
``GadgetArchive`` and ``NyxArchive``.

Nyx data is external to the Python package. LaCE uses the NERSC DESI location
(:data:`lace.configuration.DEFAULT_NYX_PATH`) by default and can persist a
local replacement in ``~/.config/lace/paths.toml`` with
:func:`lace.configuration.set_nyx_path` (or the ``set_nyx_path`` command), or
take ``nyx_path=`` for one archive.

Gadget simulation suites, emulator bundles (``GPmodels``) and the emulator
normalization file ``ff_mpgcen.npy`` are read from the LaCE data root,
:func:`lace.configuration.get_data_path`. It defaults to the ``data``
directory of the repository checkout and can be moved with
:func:`lace.configuration.set_data_path` (key ``paths.data_path`` of the same
TOML file) or overridden per call with ``data_path=`` (``GadgetArchive``,
``set_emulator``). An explicit argument takes precedence over the persistent
setting, which takes precedence over the checkout default.
