import warnings

import numpy as np
from pathlib import Path

from lace.cosmo.thermal_broadening import thermal_broadening_kms
from lace.configuration import NYX_VERSION, get_data_path, get_nyx_path
from lace.conventions import canonicalize_unit_keys
from lace.archive.base_archive import BaseArchive


class NyxArchive(BaseArchive):
    """
    Bookkeeping of Lya flux P1D & P3D measurements from a suite of Nyx simulations.
    """

    def __init__(
        self,
        nyx_version=NYX_VERSION,
        nyx_file=None,
        nyx_path=None,
        include_central=False,
        kp_Mpc=None,
        force_recompute_linP_params=False,
        verbose=False,
        nfiles=18,
        z_star=3,
        kp_kms=0.009,
        use_cache=True,
    ):
        """Load a Nyx flux-power archive and its simulation metadata.

        Parameters
        ----------
        nyx_version : str, default=NYX_VERSION (lace/configuration/versions.py)
            Named Nyx archive release.
        nyx_file, nyx_path : path-like, optional
            Explicit archive file or root directory used to resolve it.
        include_central : bool, default=False
            Include the fiducial simulation in the training cube.
        kp_Mpc : float, optional
            Comoving pivot for linear-power summaries.
        force_recompute_linP_params : bool, default=False
            Recompute cached linear-power summary parameters.
        verbose : bool, default=False
            Print loading diagnostics.
        nfiles : int, default=18
            Number of cosmology-grid simulations.
        z_star, kp_kms : float, default=3, 0.009
            Velocity-pivot redshift and wavenumber in s/km.
        use_cache : bool, default=True
            Read the whole archive from the single-file cache built by
            ``scripts/developers/save_nyx_archive_cache.py`` when it exists
            and matches the requested settings. If it is missing, a warning is
            issued and the (slower) HDF5 file is read. Set to ``False`` to
            always read the HDF5 file.
        """
        ## check input
        if isinstance(nyx_version, str) == False:
            raise TypeError("nyx_version must be a string")
        self.nyx_version = nyx_version

        if not isinstance(nyx_file, (str, Path, type(None))):
            raise TypeError("nyx_file must be a path or None")
        self.nyx_path = get_nyx_path(nyx_path)

        if isinstance(force_recompute_linP_params, bool) == False:
            raise TypeError("update_kp must be boolean")

        if force_recompute_linP_params:
            if isinstance(kp_Mpc, (int, float)) == False:
                raise TypeError(
                    "kp_Mpc must be a number if force_recompute_linP_params == True"
                )
        else:
            if isinstance(kp_Mpc, (int, float, type(None))) == False:
                raise TypeError("kp_Mpc must be a number or None")
        self.kp_Mpc = kp_Mpc
        self.z_star = z_star
        self.kp_kms = kp_kms

        if isinstance(verbose, bool) == False:
            raise TypeError("verbose must be boolean")
        self.verbose = verbose
        self.use_cache = bool(use_cache)
        ## done check input

        ## sets list simulations available for this suite
        # list of especial simulations
        self.list_sim_test = [
            "nyx_central",
            "nyx_seed",
            "nyx_cgan_base",
            "nyx_cgan_val",
            "nyx_3_ic",
            "nyx_wdm",
            "accel2",
            "sherwood",
        ]
        # list of hypercube simulations
        self.list_sim_cube = []
        # simulation 14 was identified as problematic by the Nyx team
        for ii in range(nfiles):
            self.list_sim_cube.append("nyx_" + str(ii))
        # add central simulation to cube if requested
        if include_central:
            self.list_sim_cube.append("nyx_central")
            # remove from test list since it's now in cube
            self.list_sim_test.remove("nyx_central")
        # list all simulations
        self.list_sim = self.list_sim_cube + self.list_sim_test
        ## done set simulation list

        self.list_sim_axes = [0, 1, 2]

        # get relevant flags for post-processing
        self._set_info_sim(nfiles)

        # load power spectrum measurements
        self._load_data(nyx_file, force_recompute_linP_params)
        # extract indexes from data
        self._set_labels()

    def _set_info_sim(self, nfiles):
        """Set Nyx archive conventions and simulation-label mappings.

        Parameters
        ----------
        nfiles : int
            Number of cosmology-grid simulations represented in the archive.
        """
        # number of simulation phases (IC)
        self.n_phases = 1
        # number of simulation axes in the post-processing
        self.n_axes = 3
        # P3D configuration for fine binning
        self.also_P3D = True
        self.mubins = 20
        self.kbins = 2047
        # available scalings at best for each simulation
        self.scalings_avail = list(np.arange(22))
        # training options
        self.training_average = "both"
        self.training_val_scaling = "all"
        self.training_z_min = 0
        self.training_z_max = 10
        # testing options
        self.testing_ind_rescaling = 0
        self.testing_z_min = 0
        self.testing_z_max = 10

        self.key_conv = {
            "Fbar": "mF",
            "T_0": "T0",
            "gamma": "gamma",
            "tau_rescale_factor": "val_scaling",
            "lambda_P": "kF_Mpc",
        }
        # sigT_Mpc missing after gamma

        # conversion between names of the simulations in Nyx
        # file and lace bookkeeping
        self.sim_conv = {
            "fiducial": "nyx_central",
            "bar_ic_grid_3": "nyx_3_ic",
            "Nyx_fid_rseed": "nyx_seed",
            "CGAN_4096_base": "nyx_cgan_base",
            "CGAN_4096_val": "nyx_cgan_val",
            "Sherwood_2048_40": "sherwood",
            "wdm_3.5kev_grid_1": "nyx_wdm",
            "ACCEL2_6144_160": "accel2",
        }
        for ii in range(nfiles):
            self.sim_conv["cosmo_grid_" + str(ii)] = "nyx_" + str(ii)

        # list of available redshifts at Nyx (not all sims have them)
        # self.list_sim_redshifts=np.append(np.arange(2.0,4.5,0.2),
        #        np.arange(4.6,5.5,0.4))
        self.list_sim_redshifts = [
            2.0,
            2.2,
            2.4,
            2.6,
            2.8,
            3.0,
            3.2,
            3.4,
            3.6,
            3.8,
            4.0,
            4.2,
            4.4,
            4.6,
            5.0,
            5.4,
        ]

        # conversion between nyx and lace snapshot names
        self.z_conv = {}
        for ii in range(len(self.list_sim_redshifts)):
            flag = "redshift_" + str(self.list_sim_redshifts[ii])
            self.z_conv[flag] = ii

        # conversion between scaling names
        self.scaling_conv = {
            "native_parameters": 0,
            "rescale_Fbar_fiducial": 1,
        }
        for ii in range(15):
            self.scaling_conv["thermal_grid_" + str(ii)] = ii + 2
        for ii in range(5):
            self.scaling_conv["new_thermal_lhd_" + str(ii)] = ii + 17

        self.axis_conv = {
            "x": 0,
            "y": 1,
            "z": 2,
        }

        # parameters that must be in each element of the
        # training and testing set
        self.emu_params = [
            "Delta2_p",
            "n_p",
            "mF",
            "sigT_Mpc",
            "gamma",
            "kF_Mpc",
        ]

    def _get_attrs(self, h5py_data):
        """Copy an HDF5 group's attributes into a plain dictionary.

        Parameters
        ----------
        h5py_data : h5py.Group or h5py.Dataset
            Object exposing an ``attrs`` mapping.

        Returns
        -------
        dict
            Attribute names and stored values.
        """
        dict_params = {}
        for ipar in h5py_data.attrs.keys():
            dict_params[ipar] = h5py_data.attrs[ipar]
        return dict_params

    def _get_emu_cosmo(self, nyx_data, sim_label, force_recompute_linP_params=False):
        """Return Nyx cosmology and linear-power summaries for one simulation.

        Parameters
        ----------
        nyx_data : h5py.File
            Open Nyx archive used when cached summaries must be rebuilt.
        sim_label : str
            Public Nyx simulation label.
        force_recompute_linP_params : bool, default=False
            Recompute summaries even for a cached matching pivot.

        Returns
        -------
        cosmo_params, linP_params, star_params : tuple of dict
            Cosmology inputs, comoving pivot summaries, and velocity-pivot
            summaries for the selected simulation.
        """

        isim = self.sim_conv[sim_label]

        # figure out whether we need to compute linP params
        compute_linP_params = False

        if force_recompute_linP_params:
            compute_linP_params = True
        else:
            # open file with precomputed values to check kp_Mpc
            try:
                file_cosmo = np.load(self.file_cosmo, allow_pickle=True).item()
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"Missing Nyx cosmology cache {self.file_cosmo}. Run save_nyx_emu_cosmo.py first."
                ) from error
            except PermissionError as error:
                raise PermissionError(f"Cannot read Nyx cosmology cache {self.file_cosmo}") from error
            except (OSError, ValueError, EOFError) as error:
                raise IOError(f"Corrupt Nyx cosmology cache {self.file_cosmo}: {error}") from error

            if isim not in file_cosmo:
                file_error = (
                    f"The file {self.file_cosmo} does not contain {isim}. To speed up "
                    "calculations, you can recompute the file by running "
                    "lace/scripts/developers/compute_nyx_emu_cosmo.py"
                )
                if self.verbose:
                    print(file_error)
                compute_linP_params = True
            else:
                # if kp_Mpc not defined, use precomputed value
                if self.kp_Mpc is None:
                    self.kp_Mpc = file_cosmo[isim]["linP_params"]["kp_Mpc"]

                # if kp_Mpc different from precomputed value, compute
                if self.kp_Mpc != file_cosmo[isim]["linP_params"]["kp_Mpc"]:
                    if self.verbose:
                        print("Recomputing kp_Mpc at " + str(self.kp_Mpc))
                    compute_linP_params = True
                else:
                    cosmo_params = file_cosmo[isim]["cosmo_params"]
                    linP_params = canonicalize_unit_keys(
                        file_cosmo[isim]["linP_params"]
                    )
                    star_params = file_cosmo[isim]["star_params"]

        if compute_linP_params == True:
            # this is the only place where you need CAMB
            if self.verbose:
                print("We are using CAMB")
            from lace.cosmo.cosmology import Cosmology

            cosmo_params = self._get_attrs(nyx_data[sim_label])
            if "h" not in cosmo_params:
                cosmo_params["h"] = cosmo_params["H_0"] / 100
            if isim == "accel2":
                cosmo_params["A_s"] = 2.20652e-09  # Planck16 tab 4
                cosmo_params["n_s"] = 0.96

            # if "A_s" not in cosmo_params:
            #     cosmo_params["A_s"] = 2.2e-9
            #     cosmo_params["n_s"] = 0.96

            # setup CAMB object
            sim_cosmo = Cosmology(
                cosmo_params_dict={
                    "H0": cosmo_params["H_0"],
                    "ombh2": 0.02233,
                    "omch2": cosmo_params["omega_m"] - 0.02233,
                    "mnu": 0.0,
                    "As": cosmo_params["A_s"],
                    "ns": cosmo_params["n_s"],
                    "nrun": cosmo_params.get("nrun", 0.0),
                }
            )

            # compute linear power parameters at each z (in Mpc units)
            linP_zs = [
                {
                    **sim_cosmo.get_linP_Mpc_params(z, self.kp_Mpc),
                    "f_p": sim_cosmo.get_growth_rate(z),
                }
                for z in self.list_sim_redshifts
            ]
            star_params = sim_cosmo.get_linP_kms_params(self.z_star, self.kp_kms)
            zs = np.array(self.list_sim_redshifts)
            # compute conversion from Mpc to km/s using cosmology
            dkms_diMpc_zs = sim_cosmo.get_dkms_dMpc(zs)

            linP_params = {}
            linP_params["kp_Mpc"] = self.kp_Mpc
            labels = ["z", "dkms_diMpc", "Delta2_p", "n_p", "alpha_p", "f_p"]
            for lab in labels:
                linP_params[lab] = np.zeros(zs.shape[0])
                for ii in range(zs.shape[0]):
                    if lab == "z":
                        linP_params[lab][ii] = zs[ii]
                    elif lab == "dkms_diMpc":
                        linP_params[lab][ii] = dkms_diMpc_zs[ii]
                    else:
                        linP_params[lab][ii] = linP_zs[ii][lab]

        return cosmo_params, linP_params, star_params

    def _resolve_nyx_file(self, nyx_file=None):
        """Return the HDF5 archive path selected by ``nyx_file`` or the version."""
        if nyx_file is None:
            nyx_file = self.nyx_path / f"models_Nyx_{self.nyx_version}.hdf5"
        return Path(nyx_file).expanduser()

    def _cache_files(self, nyx_file=None):
        """Candidate cache paths, in search order.

        First ``<LaCE data path>/sim_suites/Nyx/`` (user-writable, next to the
        MPG archive cache), then the directory of the HDF5 archive (often a
        shared, read-only data directory).
        """
        nyx_file = self._resolve_nyx_file(nyx_file)
        name = f"archive_cache_{nyx_file.stem}.npy"
        return [get_data_path() / "sim_suites" / "Nyx" / name, nyx_file.parent / name]

    def _cache_file(self, nyx_file=None):
        """Return the cache to read: the first existing candidate, else the
        user-writable one (where :meth:`save_cache` writes by default)."""
        candidates = self._cache_files(nyx_file)
        return next((path for path in candidates if path.is_file()), candidates[0])

    def _cache_signature(self, nyx_file=None):
        """Describe the settings and source file the archive contents depend on."""
        nyx_file = self._resolve_nyx_file(nyx_file)
        return {
            "nyx_version": self.nyx_version,
            "z_star": self.z_star,
            "kp_kms": self.kp_kms,
            "source_size": nyx_file.stat().st_size,
        }

    def save_cache(self, fname=None, nyx_file=None):
        """Save the loaded archive to a single file for fast reloading.

        Parameters
        ----------
        fname : path-like, optional
            Output path. Defaults to ``<LaCE data path>/sim_suites/Nyx/``,
            which :meth:`_load_data` reads automatically.
        nyx_file : path-like, optional
            HDF5 archive the data was read from, if it was passed explicitly.

        Returns
        -------
        str
            Path of the file written.
        """
        if fname is None:
            fname = self._cache_files(nyx_file)[0]
            fname.parent.mkdir(parents=True, exist_ok=True)
        fname = str(fname)
        payload = {
            "signature": self._cache_signature(nyx_file),
            "kp_Mpc": self.kp_Mpc,
            "data": self.data,
        }
        np.save(fname, payload, allow_pickle=True)
        return fname

    def _read_cache(self, nyx_file=None):
        """Load ``data`` from the cache if it exists and matches this archive.

        Returns
        -------
        bool
            Whether the archive was populated from the cache.
        """
        fname = self._cache_file(nyx_file)
        script = "lace/scripts/developers/save_nyx_archive_cache.py"
        if not fname.is_file():
            warnings.warn(
                f"No archive cache found at {fname}. Reading the HDF5 file is "
                f"slow; run {script} --nyx-version {self.nyx_version} to build "
                "it and speed up loading.",
                UserWarning,
                stacklevel=4,
            )
            return False
        try:
            payload = np.load(fname, allow_pickle=True).item()
            mismatch = payload["signature"] != self._cache_signature(nyx_file)
        except (OSError, ValueError, EOFError, KeyError, AttributeError):
            warnings.warn(
                f"Could not read the archive cache {fname}; rebuild it with "
                f"{script}. Falling back to the HDF5 file.",
                UserWarning,
                stacklevel=4,
            )
            return False
        if mismatch or (
            self.kp_Mpc is not None and self.kp_Mpc != payload["kp_Mpc"]
        ):
            warnings.warn(
                f"The archive cache {fname} does not match the requested "
                "settings or the current HDF5 file; ignoring it. Rebuild it "
                f"with {script}.",
                UserWarning,
                stacklevel=4,
            )
            return False
        if self.kp_Mpc is None:
            self.kp_Mpc = payload["kp_Mpc"]
        self.data = [canonicalize_unit_keys(entry) for entry in payload["data"]]
        self.file_cosmo = (
            self._resolve_nyx_file(nyx_file).parent
            / f"nyx_emu_cosmo_models_Nyx_{self.nyx_version}.npy"
        )
        return True

    def _load_data(self, nyx_file=None, force_recompute_linP_params=False):
        """Populate ``data``, from the single-file cache when available.

        Parameters
        ----------
        nyx_file : path-like, optional
            Explicit HDF5 archive; see :meth:`_load_data_from_file`.
        force_recompute_linP_params : bool, default=False
            Skips the cache and is forwarded to :meth:`_get_emu_cosmo`.
        """
        if self.use_cache and not force_recompute_linP_params:
            if self._resolve_nyx_file(nyx_file).is_file() and self._read_cache(nyx_file):
                return
        self._load_data_from_file(nyx_file, force_recompute_linP_params)

    def _load_data_from_file(self, nyx_file=None, force_recompute_linP_params=False):
        """Read Nyx measurements into the archive's normalized entry list.

        Parameters
        ----------
        nyx_file : path-like, optional
            Explicit HDF5 archive. When omitted, the configured Nyx root and
            ``nyx_version`` select the file.
        force_recompute_linP_params : bool, default=False
            Rebuild linear-power summary products while loading.

        Returns
        -------
        None
            Sets ``data`` to one dictionary per available simulation, snapshot,
            axis, and scaling measurement.

        Raises
        ------
        FileNotFoundError
            If the resolved Nyx HDF5 archive does not exist.
        """

        import h5py

        # Set nyx_file from the configured local Nyx directory if needed.
        if nyx_file is None:
            nyx_file = self.nyx_path / f"models_Nyx_{self.nyx_version}.hdf5"
            nyx_file = Path(nyx_file).expanduser()
        if not nyx_file.is_file():
            raise FileNotFoundError(
                f"Nyx data file not found: {nyx_file}. Set a local path with "
                "lace.configuration.set_nyx_path('/path/to/nyx_files') or "
                "pass nyx_path= when constructing NyxArchive."
            )

        print("Reading", nyx_file)
        ff = h5py.File(nyx_file, "r")
        self.file_cosmo = (
            nyx_file.parent / f"nyx_emu_cosmo_models_Nyx_{self.nyx_version}.npy"
        )

        # store each measurement as an entry of the following list
        # each entry is a dictionary containing all relevant info
        self.data = []
        # loop over simulations. always check if avail because there are some
        # configurations missing here and there
        sim_avail = list(ff.keys())
        print(sim_avail)
        for isim in sim_avail:
            # this simulation seems to have issues
            if isim == "cosmo_grid_14":
                continue
            # NOTE: cosmo_grid_14-17 have no "native_parameters" group, only new_thermal_lhd_0-3:
            # hypercube thermal points drawn independently at each z (T0 4600-27000 K and the mean
            # flux jump between neighbouring snapshots), not a coherent history. Fine as emulator
            # training points; not usable as test simulations / mocks (get_testing_data finds no
            # records for them). See cup1d docs/lessons_learned.md (2026-12-10).

            if self.verbose:
                print("read Nyx sim", isim)

            # read cosmo information and linear power parameters
            # (will only need CAMB if pivot point kp_Mpc is changed)
            cosmo_params, linP_params, star_params = self._get_emu_cosmo(
                ff, isim, force_recompute_linP_params
            )

            # loop over redshifts
            z_avail = list(ff[isim].keys())
            for iz in z_avail:
                zval = float(iz.split("_")[1])

                # find redshift index to read linear power parameters
                try:
                    ind_z = np.where(np.isclose(self.list_sim_redshifts, zval, 1e-10))[
                        0
                    ][0]
                except IndexError:
                    print("Could not find redshift", zval, "in ", isim)
                    continue

                scalings_avail = list(ff[isim][iz].keys())
                # loop over scalings
                for iscaling in scalings_avail:
                    if iscaling == "full_box_stats":
                        continue
                    # loop over axes
                    axes_avail = list(ff[isim][iz][iscaling]["individual_axes"].keys())
                    for iaxis in axes_avail:
                        # dictionary containing measurements and relevant info
                        _arch = {}
                        _arch["cosmo_params"] = cosmo_params
                        _arch["star_params"] = star_params
                        for lab in linP_params.keys():
                            if lab == "kp_Mpc":
                                _arch[lab] = linP_params[lab]
                            else:
                                _arch[lab] = linP_params[lab][ind_z]

                        _arch["sim_label"] = self.sim_conv[isim]
                        _arch["ind_snap"] = self.z_conv[iz]
                        # no multiple phases for any simulation
                        _arch["ind_phase"] = 0
                        _arch["ind_axis"] = self.axis_conv[iaxis]
                        _arch["ind_rescaling"] = self.scaling_conv[iscaling]

                        ## store IGM parameters
                        # store temperature parameters
                        _igm = self._get_attrs(ff[isim][iz][iscaling])
                        for key in _igm.keys():
                            _arch[self.key_conv[key]] = _igm[key]

                        key = "tau_rescale_factor"
                        if key not in _igm.keys():
                            _arch[self.key_conv[key]] = 1

                        # if isim == "cosmo_grid_3":
                        #     print(iz, iscaling, iaxis, _arch["T0"])

                        # compute thermal broadening in Mpc
                        if "T0" in _arch.keys():
                            sigma_T_kms = thermal_broadening_kms(_arch["T0"])
                            _arch["sigT_Mpc"] = (
                                sigma_T_kms / linP_params["dkms_diMpc"][ind_z]
                            )
                        else:
                            _arch["sigT_Mpc"] = np.nan

                        if "gamma" not in _arch.keys():
                            _arch["gamma"] = np.nan

                        # store pressure parameters
                        # not available in bar_ic_grid_3 and wdm_3.5kev_grid_1
                        # should it be the same as nyx_3 and nyx_1?
                        _pressure = self._get_attrs(ff[isim][iz])
                        key = "lambda_P"
                        if key in _pressure.keys():
                            _arch[self.key_conv[key]] = 1 / (1e-3 * _pressure[key])
                        else:
                            _arch[self.key_conv[key]] = np.nan
                        ## done store IGM parameters

                        ## store P1D and P3D measurements (if available)
                        _data = ff[isim][iz][iscaling]["individual_axes"][iaxis]
                        p1d = np.array(_data["1d power"])
                        _arch["k_iMpc"] = p1d["k"]
                        _arch["P1D_Mpc"] = p1d["Pk1d"]
                        if "3d power kmu" in _data:
                            if "fine binning" in _data["3d power kmu"]:
                                p3d = np.array(_data["3d power kmu"]["fine binning"])
                                _arch["k3d_iMpc"] = p3d["k"].reshape(
                                    self.kbins, self.mubins
                                )
                                _arch["mu3d"] = p3d["mu"].reshape(
                                    self.kbins, self.mubins
                                )
                                _arch["P3D_Mpc"] = p3d["Pkmu"].reshape(
                                    self.kbins, self.mubins
                                )
                        self.data.append(_arch)
        ff.close()
