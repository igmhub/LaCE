import numpy as np
import copy
import json
import warnings
from pathlib import Path

from lace.configuration import get_data_path
from lace.conventions import canonicalize_unit_keys

# Canonical redshifts of the MP-Gadget simulation archive.
MPG_SIM_REDSHIFTS = np.arange(2.0, 4.6, 0.25)
from lace.archive._gadget_io import camb_from_genic, read_gadget_paramfile, snapshot_redshifts
from lace.archive.base_archive import BaseArchive
from lace.utils.exceptions import ExceptionList


class GadgetArchive(BaseArchive):
    """
    Bookkeeping of Lya flux P1D & P3D measurements from a suite of Gadget simulations.

    Methods:
        __init__(self, postproc, linP_dir)
        _set_info_postproc(self, postproc)
        _sim2file_name(self, sim_label)
        _get_emu_cosmo(self, sim_label, force_recompute_linP_paramsi=False)
        _get_file_names(self, sim_label, ind_phase, ind_z, ind_axis)
        _get_sim(self, sim_label, ind_z, ind_axis)
        _load_data(self, force_recompute_linP_params=False)
    """

    def __init__(
        self,
        postproc="Cabayol23_fixp3d",
        kp_Mpc=None,
        force_recompute_linP_params=False,
        verbose=False,
        z_star=3,
        kp_kms=0.009,
        data_path=None,
        use_cache=True,
    ):
        """Load an MP-Gadget flux-power archive.

        Parameters
        ----------
        postproc : {"Pedersen21", "Cabayol23", "Cabayol23_fixp3d", "768_768"}, default="Cabayol23_fixp3d"
            Post-processing collection to load. The corrected default uses
            corrected training P3D measurements while retaining legacy test
            simulation files.
        kp_Mpc : float or None, optional
            Comoving linear-power pivot in 1/Mpc. Required when
            ``force_recompute_linP_params`` is true.
        force_recompute_linP_params : bool, default=False
            Recompute stored linear-power summaries even when their pivot
            matches ``kp_Mpc``.
        verbose : bool, default=False
            Print archive-loading diagnostics.
        z_star : float, default=3
            Velocity-space linear-power pivot redshift.
        kp_kms : float, default=0.009
            Velocity-space linear-power pivot in s/km.
        data_path : str or pathlib.Path, optional
            Override for the configured simulation-data root.
        use_cache : bool, default=True
            Read the whole archive from the single-file cache built by
            ``scripts/developers/save_gadget_archive_cache.py`` when it exists
            and matches the requested settings. If it is missing, a warning is
            issued and the (much slower) per-snapshot JSON files are read.
            Set to ``False`` to always read the JSON files.
        """

        ## check input

        if isinstance(postproc, str) == False:
            raise TypeError("postproc must be a string")
        postproc_all = ["Pedersen21", "Cabayol23", "Cabayol23_fixp3d", "768_768"]
        if postproc not in postproc_all:
            msg = "Invalid postproc value. Available options:"
            raise ExceptionList(msg, postproc_all)

        if isinstance(force_recompute_linP_params, bool) == False:
            raise TypeError("force_recompute_linP_params must be boolean")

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
        self.data_path = get_data_path(data_path)

        if isinstance(verbose, bool) == False:
            raise TypeError("verbose must be boolean")
        self.verbose = verbose
        self.use_cache = bool(use_cache)
        ## done check input

        ## sets list simulations available for this suite
        # list of especial simulations
        self.list_sim_test = [
            "mpg_central",
            "mpg_seed",
            "mpg_growth",
            "mpg_neutrinos",
            "mpg_curved",
            "mpg_running",
            "mpg_reio",
        ]
        # list of hypercube simulations
        self.list_sim_cube = []
        for ii in range(30):
            self.list_sim_cube.append("mpg_" + str(ii))
        # list all simulations
        self.list_sim = self.list_sim_cube + self.list_sim_test
        ## done set simulation list

        # list all redshifts
        self.list_sim_redshifts = MPG_SIM_REDSHIFTS.copy()

        # list all axes
        if postproc == "Pedersen21":
            self.list_sim_axes = [0]
        elif postproc in ["Cabayol23", "Cabayol23_fixp3d"]:
            self.list_sim_axes = [0, 1, 2]
        elif postproc == "768_768":
            self.list_sim_axes = [0, 1, 2]

        # get relevant flags for post-processing
        self._set_info_postproc(postproc)

        # load power spectrum measurements
        self._load_data(force_recompute_linP_params)

        # extract indexes from data
        self._set_labels()

    def _set_info_postproc(self, postproc):
        """Configure paths, labels, and sampling conventions for one postprocessor.

        Parameters
        ----------
        postproc : str
            Validated MP-Gadget post-processing collection.

        Returns
        -------
        None
            Sets archive paths, file labels, available scalings, and default
            training/testing selections.
        """

        self.postproc = postproc

        if postproc == "Pedersen21":
            # directory of the post-processing within LaCE
            self.basedir = "/data/sim_suites/Australia20/"
            # number of simulation phases (fix-and-paired IC)
            self.n_phases = 2
            # number of simulation axes in the post-processing
            self.n_axes = 1
            # internal labels specifying the name of the post-processing files
            self.p1d_label = "p1d"
            self.sk_label = "Ns500_wM0.05"
            # Reading parameters describing the simulations from here. This is only important for
            # Cabayol23, as it reads these parameters from the Pedersen21 post-processing.
            # It was implemented this way because the code used to compute these values,
            # fake_spectra, changed between Pedersen21 and Cabayol23
            self.basedir_params = "/data/sim_suites/Australia20/"
            self.p1d_label_params = self.p1d_label
            self.sk_label_params = "Ns500_wM0.05"
            # if files include P3D measurements
            self.also_P3D = False
            self.tag_param = "parameter_redundant.json"
            # available scalings for each simulation
            self.scalings_avail = [0, 1, 4]
            # training options
            self.training_average = "both"
            self.training_val_scaling = 1
            self.training_z_min = 0
            self.training_z_max = 10
            # testing options
            self.testing_ind_rescaling = 0
            self.testing_z_min = 0
            self.testing_z_max = 10
        elif postproc in ["Cabayol23", "Cabayol23_fixp3d"]:
            self.basedir = "/data/sim_suites/post_768/"
            self.n_phases = 2
            self.n_axes = 3
            self.p1d_label = "p1d_stau"
            self.sk_label = "Ns768_wM0.05"
            self.basedir_params = "/data/sim_suites/Australia20/"
            self.p1d_label_params = "p1d"
            self.sk_label_params = "Ns500_wM0.05"
            self.also_P3D = True
            self.tag_param = "parameter_redundant.json"
            self.scalings_avail = np.arange(5, dtype=int)
            self.training_average = "axes_phases_both"
            self.training_val_scaling = "all"
            self.training_z_min = 0
            self.training_z_max = 10
            self.testing_ind_rescaling = 0
            self.testing_z_min = 0
            self.testing_z_max = 10
        elif postproc == "768_768":
            self.basedir = "/data/sim_suites/post_768/"
            self.n_phases = 2
            self.n_axes = 3
            self.p1d_label = "p1d_stau"
            self.sk_label = "Ns768_wM0.05"
            self.basedir_params = "/data/sim_suites/post_768/"
            self.p1d_label_params = self.p1d_label
            self.sk_label_params = "Ns768_wM0.05"
            self.also_P3D = True
            self.tag_param = "parameter.json"
            self.scalings_avail = np.arange(5, dtype=int)
            self.training_average = "axes_phases_both"
            self.training_val_scaling = "all"
            self.training_z_min = 0
            self.training_z_max = 10
            self.testing_ind_rescaling = 0
            self.testing_z_min = 0
            self.testing_z_max = 10

        # ``data_path`` contains ``sim_suites`` and can be external to a wheel.
        self.fulldir = (
            str(self.data_path / self.basedir.lstrip("/").removeprefix("data/")) + "/"
        )
        self.fulldir_param = (
            str(self.data_path / self.basedir_params.lstrip("/").removeprefix("data/"))
            + "/"
        )

        # on-disk JSON key -> archive key (the JSON files keep legacy names)
        self.key_conv = {
            "mF": "mF",
            "sim_T0": "T0",
            "sim_gamma": "gamma",
            "sim_sigT_Mpc": "sigT_Mpc",
            "kF_Mpc": "kF_Mpc",
            "k_Mpc": "k_iMpc",
            "p1d_Mpc": "P1D_Mpc",
            "scale_tau": "val_scaling",
        }

        self.scaling_cov = {
            1: 0,
            0.90: 1,
            0.95: 2,
            1.05: 3,
            1.1: 4,
        }

    def _sim2file_name(self, sim_label):
        """Map a public MP-Gadget simulation label to stored file components.

        Parameters
        ----------
        sim_label : str
            Label in ``list_sim``.

        Returns
        -------
        tuple of str
            Post-processing simulation name, parameter-source simulation name,
            and parameter filename.
        """
        if self.postproc == "Pedersen21":
            dict_conv = {
                "mpg_central": "central",
                "mpg_seed": "diffSeed_sim",
                "mpg_growth": "h_sim",
                "mpg_neutrinos": "nu_sim",
                "mpg_curved": "curved_003",
                "mpg_running": "running_sim",
                "mpg_reio": "P18_sim",
            }
            dict_conv_params = dict_conv
        elif self.postproc in ["Cabayol23", "Cabayol23_fixp3d"]:
            dict_conv = {
                "mpg_central": "sim_pair_30",
                "mpg_seed": "diffSeed",
                "mpg_growth": "sim_pair_h",
                "mpg_neutrinos": "nu_sim",
                "mpg_curved": "curved_003",
                "mpg_running": "running",
                "mpg_reio": "P18",
            }
            dict_conv_params = {
                "mpg_central": "central",
                "mpg_seed": "diffSeed_sim",
                "mpg_growth": "h_sim",
                "mpg_neutrinos": "nu_sim",
                "mpg_curved": "curved_003",
                "mpg_running": "running_sim",
                "mpg_reio": "P18_sim",
            }
        elif self.postproc == "768_768":
            dict_conv = {
                "mpg_central": "sim_pair_30",
                "mpg_seed": "diffSeed",
                "mpg_growth": "sim_pair_h",
                "mpg_neutrinos": "nu_sim",
                "mpg_curved": "curved_003",
                "mpg_running": "running",
                "mpg_reio": "P18",
            }
            dict_conv_params = dict_conv

        for ii in range(30):
            dict_conv["mpg_" + str(ii)] = "sim_pair_" + str(ii)
            dict_conv_params["mpg_" + str(ii)] = "sim_pair_" + str(ii)

        if sim_label in self.list_sim_test:
            tag_param = self.tag_param
        else:
            tag_param = "parameter.json"

        return dict_conv[sim_label], dict_conv_params[sim_label], tag_param

    def _get_emu_cosmo(self, sim_label, force_recompute_linP_params=False):
        """Return simulation cosmology and linear-power summary parameters.

        Parameters
        ----------
        sim_label : str
            MP-Gadget simulation label.
        force_recompute_linP_params : bool, default=False
            Rebuild linear-power summaries rather than reusing a matching
            cached pivot.

        Returns
        -------
        cosmo_params, linP_params, star_params : tuple of dict
            Native cosmology inputs, comoving pivot summaries, and velocity
            pivot summaries for the selected simulation.
        """

        # figure out whether we need to compute linP params
        compute_linP_params = False

        if force_recompute_linP_params:
            compute_linP_params = True
        else:
            # open file with precomputed values to check kp_Mpc
            fname = self.fulldir + "mpg_emu_cosmo.npy"
            try:
                file_cosmo = np.load(fname, allow_pickle=True).item()
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"Missing Gadget cosmology cache {fname}. Run save_mpg_emu_cosmo.py or configure data_path."
                ) from error
            except PermissionError as error:
                raise PermissionError(
                    f"Cannot read Gadget cosmology cache {fname}"
                ) from error
            except (OSError, ValueError, EOFError) as error:
                raise IOError(
                    f"Corrupt Gadget cosmology cache {fname}: {error}"
                ) from error

            if sim_label not in file_cosmo:
                file_error = (
                    "The file "
                    + fname
                    + " does not contain "
                    + sim_label
                    + ". To speed up calculations, "
                    + " you can recompute the file by running "
                    + "lace/scripts/developers/compute_nyx_emu_cosmo.py"
                )
                if self.verbose:
                    print(file_error)
                compute_linP_params = True
            else:
                # if kp_Mpc not defined, use precomputed value
                if self.kp_Mpc is None:
                    self.kp_Mpc = file_cosmo[sim_label]["linP_params"]["kp_Mpc"]

                # if kp_Mpc different from precomputed value, compute
                if self.kp_Mpc != file_cosmo[sim_label]["linP_params"]["kp_Mpc"]:
                    if self.verbose:
                        print("Recomputing kp_Mpc at " + str(self.kp_Mpc))
                    compute_linP_params = True
                else:
                    cosmo_params = file_cosmo[sim_label]["cosmo_params"]
                    linP_params = canonicalize_unit_keys(
                        file_cosmo[sim_label]["linP_params"]
                    )
                    star_params = file_cosmo[sim_label]["star_params"]

        if compute_linP_params == True:
            # this is the only place you actually need CAMB
            from lace.cosmo.cosmology import Cosmology

            _, sim_name_param, tag_param = self._sim2file_name(sim_label)
            pair_dir = self.fulldir_param + "/" + sim_name_param

            # read gadget file
            gadget_fname = pair_dir + "/sim_plus/paramfile.gadget"
            gadget_cosmo = read_gadget_paramfile(gadget_fname)
            zs = snapshot_redshifts(gadget_cosmo)

            # setup cosmology from GenIC file
            genic_fname = pair_dir + "/sim_plus/paramfile.genic"
            cosmo_params = camb_from_genic(genic_fname)

            # setup CAMB object
            sim_cosmo = Cosmology(cosmo_params_dict=cosmo_params)

            # compute linear power parameters at each z (in Mpc units)
            linP_zs = [
                {
                    **sim_cosmo.get_linP_Mpc_params(z, self.kp_Mpc),
                    "f_p": sim_cosmo.get_growth_rate(z),
                }
                for z in zs
            ]

            # compute linear power parameters (in kms units)
            star_params = sim_cosmo.get_linP_kms_params(self.z_star, self.kp_kms)
            # compute conversion from Mpc to km/s using cosmology
            dkms_diMpc_zs = sim_cosmo.get_dkms_dMpc(np.array(zs))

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

    def _get_file_names(self, sim_label, ind_phase, ind_z, ind_axis):
        """Return measurement and parameter paths for one simulation snapshot.

        Parameters
        ----------
        sim_label : str
            MP-Gadget simulation label.
        ind_phase, ind_z, ind_axis : int
            Paired-phase, redshift, and sight-line-axis indices.

        Returns
        -------
        tuple of str
            Paths to the flux-power measurement and its simulation parameters.
        """
        """
        Get the file names for the specified simulation parameters and snapshot.

        Args:
            sim_label (int or str): Selected simulation.
            ind_phase (int): Index of the simulation phase.
            ind_z (int): Index of the redshift.
            ind_axis (int): Index of the simulation axis.

        Returns:
            tuple: A tuple containing the file names for data and parameter JSON files.
                - data_json (str): File name for the data JSON file.
                - param_json (str): File name for the parameter JSON file.

        Notes:
            - The `sim_label` argument refers to the selected simulation.
            - The `ind_phase` argument refers to the index of the simulation phase.
            - The `ind_z` argument refers to the index of the redshift.
            - The `ind_axis` argument refers to the index of the simulation axis.
        """

        sim_name, sim_name_param, tag_param = self._sim2file_name(sim_label)

        if ind_phase == 0:
            tag_phase = "sim_plus"
        else:
            tag_phase = "sim_minus"

        if self.postproc == "Pedersen21":
            _sk_label_data = self.sk_label
            _sk_label_params = self.sk_label_params
            # different number of mF scalings for each post-processing
            n_it_files = 1
        else:
            _sk_label_data = self.sk_label + "_axis" + str(ind_axis + 1)
            if self.postproc in ["Cabayol23", "Cabayol23_fixp3d"]:
                _sk_label_params = self.sk_label_params
            else:
                _sk_label_params = self.sk_label_params + "_axis" + str(ind_axis + 1)
            # for these simulations with have one file with all scalings, for others 2
            sim_one_scaling = ["diffSeed", "P18", "running", "curved_003"]
            if sim_name in sim_one_scaling:
                n_it_files = 1
            else:
                n_it_files = 2

        # Corrected P3D files exist for every training simulation and are
        # progressively becoming available for selected test simulations.  The
        # central simulation uses them as soon as its complete pair exists;
        # mpg_seed will switch automatically when its files are installed.
        legacy_labels = (
            [self.p1d_label] if n_it_files == 1 else [self.p1d_label, "p1d_setau"]
        )
        corrected_labels = ["p1d_reshaped", "p1d_reshaped_stau"]

        def data_paths(labels):
            return [
                self.fulldir
                + "/"
                + sim_name
                + "/"
                + tag_phase
                + "/"
                + label
                + "_"
                + str(ind_z)
                + "_"
                + _sk_label_data
                + ".json"
                for label in labels
            ]

        corrected_candidate = data_paths(corrected_labels)
        corrected_test_simulations = {"mpg_central", "mpg_seed"}
        use_corrected = self.postproc == "Cabayol23_fixp3d" and (
            sim_label not in self.list_sim_test
            or (
                sim_label in corrected_test_simulations
                and all(Path(path).is_file() for path in corrected_candidate)
            )
        )
        data_json = corrected_candidate if use_corrected else data_paths(legacy_labels)

        # path to parameters
        param_json = (
            self.fulldir_param
            + "/"
            + sim_name_param
            + "/"
            + tag_phase
            + "/"
            + self.p1d_label_params
            + "_"
            + str(ind_z)
            + "_"
            + _sk_label_params
            + ".json"
        )

        return data_json, param_json

    def _get_sim(self, sim_label, ind_z, ind_axis):
        """Load all phase/scaling entries for one simulation redshift and axis.

        Parameters
        ----------
        sim_label : str
            MP-Gadget simulation label.
        ind_z, ind_axis : int
            Redshift and sight-line-axis indices.

        Returns
        -------
        list of dict
            Archive entries for available phases and thermal/mean-flux scalings.
        """
        """
        Get the data and parameter information for the specified simulation parameters and snapshot.

        Args:
            self (object): The instance of the class containing this method.
            sim_label (str): Label of the simulation to retrieve.
            ind_z (int): Index of the redshift.
            ind_axis (int): Index of the simulation axis.

        Returns:
            tuple: A tuple containing the data and parameter information.
                - phase_data (list): List of dictionaries containing the data for each phase.
                - phase_params (list): List of dictionaries containing the parameter information for each phase.
                - arr_phase (list): List of phase indices corresponding to each data entry.

        Note:
            This function retrieves the data and parameter information for the specified simulation parameters and snapshot.
            The data is obtained by reading JSON files stored at specific paths.

        """
        phase_data = []
        phase_params = []
        arr_phase = []

        # open sim_plus and sim_minus (P1D + P3D & params)
        for ind_phase in range(self.n_phases):
            # get path to
            _ = self._get_file_names(sim_label, ind_phase, ind_z, ind_axis)
            path_data, path_param = _

            # read power spectrum
            for it in range(len(path_data)):
                with open(path_data[it]) as json_file:
                    phase_data.append(json.load(json_file))
                    arr_phase.append(ind_phase)

            # read params
            with open(path_param) as json_file:
                phase_params.append(json.load(json_file))

        return phase_data, phase_params, arr_phase

    def _cache_file(self):
        """Return the path of the single-file archive cache for this postproc."""
        return self.fulldir + "archive_cache_" + self.postproc + ".npy"

    def _cache_signature(self):
        """Describe the settings that determine the archive contents.

        Returns
        -------
        dict
            Post-processing, linear-power pivots and, for the corrected
            post-processing, which corrected test-simulation files are
            installed (these are picked up automatically when they appear).
        """
        corrected = []
        if self.postproc == "Cabayol23_fixp3d":
            for sim_label in ("mpg_central", "mpg_seed"):
                first_file = self._get_file_names(sim_label, 0, 0, 0)[0][0]
                corrected.append(Path(first_file).name.startswith("p1d_reshaped"))
        return {
            "postproc": self.postproc,
            "z_star": self.z_star,
            "kp_kms": self.kp_kms,
            "corrected_tests": corrected,
        }

    def save_cache(self, fname=None):
        """Save the loaded archive to a single file for fast reloading.

        Parameters
        ----------
        fname : str or pathlib.Path, optional
            Output path. Defaults to the cache file next to the simulation
            data, which :meth:`_load_data` reads automatically.

        Returns
        -------
        str
            Path of the file written.
        """
        fname = str(fname) if fname is not None else self._cache_file()
        payload = {
            "signature": self._cache_signature(),
            "kp_Mpc": self.kp_Mpc,
            "cube_data": getattr(self, "cube_data", None),
            "data": self.data,
        }
        np.save(fname, payload, allow_pickle=True)
        return fname

    def _read_cache(self):
        """Load ``data`` from the cache if it exists and matches this archive.

        Returns
        -------
        bool
            Whether the archive was populated from the cache.
        """
        fname = self._cache_file()
        if not Path(fname).is_file():
            warnings.warn(
                f"No archive cache found at {fname}. Loading the individual "
                "JSON files is slow; run "
                "lace/scripts/developers/save_gadget_archive_cache.py "
                f"--postproc {self.postproc} to build it and speed up loading.",
                UserWarning,
                stacklevel=4,
            )
            return False
        try:
            payload = np.load(fname, allow_pickle=True).item()
            mismatch = payload["signature"] != self._cache_signature()
        except (OSError, ValueError, EOFError, KeyError, AttributeError):
            warnings.warn(
                f"Could not read the archive cache {fname}; rebuild it with "
                "lace/scripts/developers/save_gadget_archive_cache.py. "
                "Falling back to the JSON files.",
                UserWarning,
                stacklevel=4,
            )
            return False
        if mismatch or (
            self.kp_Mpc is not None and self.kp_Mpc != payload["kp_Mpc"]
        ):
            warnings.warn(
                f"The archive cache {fname} does not match the requested "
                "settings (post-processing, pivots or installed files); "
                "ignoring it. Rebuild it with "
                "lace/scripts/developers/save_gadget_archive_cache.py.",
                UserWarning,
                stacklevel=4,
            )
            return False
        if self.kp_Mpc is None:
            self.kp_Mpc = payload["kp_Mpc"]
        self.data = [canonicalize_unit_keys(entry) for entry in payload["data"]]
        self.cube_data = payload["cube_data"]
        if self.cube_data is not None:
            self.nsamples = self.cube_data["nsamples"]
        return True

    def _load_data(self, force_recompute_linP_params):
        """Populate ``data``, from the single-file cache when available.

        Parameters
        ----------
        force_recompute_linP_params : bool
            Skips the cache and is forwarded to :meth:`_get_emu_cosmo`.
        """
        if self.use_cache and not force_recompute_linP_params:
            if self._read_cache():
                return
        self._load_data_from_files(force_recompute_linP_params)

    def _load_data_from_files(self, force_recompute_linP_params):
        """Populate ``data`` with all readable MP-Gadget archive entries.

        Parameters
        ----------
        force_recompute_linP_params : bool
            Forwarded to :meth:`_get_emu_cosmo` for each simulation.

        Returns
        -------
        None
            Sets the archive data list and records unavailable files as
            diagnostic messages when applicable.
        """
        """
        Setup the archive by gathering information from all measured power spectra in the simulations.

        Args:
            force_recompute_linP_params: recompute linP even if kp_Mpc matches

        Returns:
            None

        Notes:
        - This function reads and processes data from all measured power spectra in the simulations.
        - The function iterates over simulations, snapshots, and axes to retrieve the required data.
        - The retrieved data is stored in the `self.data` attribute as a list of dictionaries,
            with each dictionary representing a specific measurement and simulation configuration.

        """

        # All samples have an entry in this list, a dictionary that includes
        # P1D and P3D measurements and info about simulations
        self.data = []

        keys_in = list(self.key_conv.keys())

        ## read file containing information about simulation suite
        cube_json = self.fulldir + "/latin_hypercube.json"
        try:
            with open(cube_json) as json_file:
                self.cube_data = json.load(json_file)
        except FileNotFoundError:
            print(f"Error: Cube JSON file '{cube_json}' not found.")
        else:
            self.nsamples = self.cube_data["nsamples"]
        ## done

        ## read info from all sims, all snapshots, all rescalings
        # iterate over simulations
        for sim_label in self.list_sim:
            cosmo_params, linP_params, star_params = self._get_emu_cosmo(
                sim_label, force_recompute_linP_params
            )

            # iterate over snapshots
            for ind_z in range(linP_params["z"].shape[0]):
                # set linear power parameters describing snapshot
                snap_data = {}
                snap_data["cosmo_params"] = cosmo_params
                snap_data["star_params"] = star_params
                for lab in linP_params.keys():
                    if lab == "kp_Mpc":
                        snap_data[lab] = linP_params[lab]
                    else:
                        snap_data[lab] = linP_params[lab][ind_z]

                # iterate over axes
                for ind_axis in range(self.n_axes):
                    # read data from simulation (different phases and rescalings)
                    _ = self._get_sim(sim_label, ind_z, ind_axis)
                    phase_data, phase_params, arr_phase = _

                    # store measurements
                    len_phase_data = len(phase_data)
                    for ind_phase in range(len_phase_data):
                        # iterate over scalings
                        n_scalings = len(phase_data[ind_phase]["p1d_data"])
                        if (len_phase_data == 2) | (ind_phase % 2 == 0):
                            floor_scaling = 0
                        elif (len_phase_data > 2) & (ind_phase % 2 != 0):
                            floor_scaling = len(phase_data[0]["p1d_data"])

                        for pp in range(n_scalings):
                            temp_data = phase_data[ind_phase]["p1d_data"][pp]
                            _ind_phase = arr_phase[ind_phase]
                            temp_param = phase_params[_ind_phase]["p1d_data"][0]

                            sim_data = copy.deepcopy(snap_data)
                            # identify simulation
                            sim_data["sim_label"] = sim_label
                            sim_data["ind_snap"] = ind_z
                            sim_data["ind_phase"] = _ind_phase
                            sim_data["ind_axis"] = ind_axis
                            sim_data["ind_rescaling"] = self.scaling_cov[
                                temp_data["scale_tau"]
                            ]

                            # iterate over properties
                            all_keys = list(self.key_conv.keys())
                            for key_in in all_keys:
                                key_out = self.key_conv[key_in]
                                if (key_in == "mF") | (key_in == "scale_tau"):
                                    sim_data[key_out] = temp_data[key_in]
                                elif (key_in == "p1d_Mpc") | (key_in == "k_Mpc"):
                                    sim_data[key_out] = np.array(temp_data[key_in])
                                else:
                                    sim_data[key_out] = temp_param[key_in]

                                if self.also_P3D:
                                    sim_data["P3D_Mpc"] = np.array(
                                        temp_data["p3d_data"]["p3d_Mpc"]
                                    )
                                    sim_data["k3d_iMpc"] = np.array(
                                        temp_data["p3d_data"]["k_Mpc"]
                                    )
                                    sim_data["mu3d"] = np.array(
                                        temp_data["p3d_data"]["mu"]
                                    )

                            self.data.append(sim_data)
