"""Default simulation-archive versions. Change them here: LaCE, cup1d and ForestFlow follow.

``NYX_VERSION`` names the Nyx release ``models_Nyx_<NYX_VERSION>.hdf5`` (the form
:class:`lace.archive.nyx_archive.NyxArchive` takes); ``NYX_FILE_STEM`` is the same
release as a file stem, the form of the Nyx cosmology catalogues
(``nyx_emu_cosmo_<stem>.npy``) and of the emulator training-set labels.
"""

#: Nyx release used by default everywhere (Sept2025: the archive the Nyx mocks come from;
#: Mar2025 lacks nyx_cgan_base/val and its nyx_seed is another simulation).
NYX_VERSION = "Sept2025_include_Nyx_fid_rseed"

#: ``NYX_VERSION`` as a file stem.
NYX_FILE_STEM = f"models_Nyx_{NYX_VERSION}"
