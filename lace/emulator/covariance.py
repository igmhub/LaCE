import numpy as np
from scipy.optimize import curve_fit
from lace.emulator.gp_emulator_multi import GPEmulator


def data_for_l10_lace(archive, emulator_label, model_path, suite="nyx"):
    """Collect leave-one-out inputs for emulator covariance estimation.

    Parameters
    ----------
    archive : BaseArchive
        Simulation archive providing leave-one-out test entries.
    emulator_label : str
        GP emulator label.
    model_path : path-like
        Root containing leave-one-out emulator model bundles.
    suite : {"nyx", "mpg"}, default="nyx"
        Simulation suite whose hypercube members define the covariance sample.

    Returns
    -------
    tuple
        Redshifts, retained comoving k grid in 1/Mpc, original and smoothed
        P1D arrays in Mpc, emulator predictions, and availability mask.
    """

    # number of simulations
    if suite == "nyx":
        nsam = 14
    else:
        nsam = 30

    # load testing data from a random simulations of the hypercube
    # to get number of redshifts, k_iMpc, etc
    testing_data = archive.get_testing_data(suite + "_2")

    zz = []
    for iz in range(len(testing_data)):
        zz.append(testing_data[iz]["z"])
    zz = np.unique(np.array(zz))
    nz = len(zz)

    # load emulator to define kmax
    emulator = GPEmulator(emulator_label=emulator_label, train=False)

    _k_iMpc = testing_data[0]["k_iMpc"]
    ind = (_k_iMpc < emulator.kmax_Mpc) & (_k_iMpc > 0)
    k_iMpc = _k_iMpc[ind]
    k_fit = k_iMpc / emulator.kmax_Mpc

    # smooth simulation data and evaluate emulator
    P1D_Mpc_orig = np.zeros((nsam, nz, k_iMpc.shape[0]))
    P1D_Mpc_sm = np.zeros((nsam, nz, k_iMpc.shape[0]))
    P1D_Mpc_emu = np.zeros((nsam, nz, k_iMpc.shape[0]))
    mask = np.ones((nsam, nz), dtype=bool)
    for isim in range(nsam):
        # get testing data from target sim
        testing_data = archive.get_testing_data(suite + "_" + str(isim))
        if np.allclose(testing_data[0]["k_iMpc"][ind], k_iMpc) == False:
            raise ValueError(
                "k_iMpc not the same for simulation", suite + "_" + str(isim)
            )
        # Interpolate kF, only relevant for Nyx since all values are not available
        # and we would like to evaluate the emulator
        if suite == "nyx":
            kF = np.zeros(nz)
            for iz in range(len(testing_data)):
                diffz = np.abs(zz - testing_data[iz]["z"])
                iiz = np.argmin(diffz)
                if diffz[iiz] > 0.01:
                    continue
                kF[iiz] = testing_data[iz]["kF_Mpc"]
            _ = np.isfinite(kF) & (kF > 0)
            kFinter = np.interp(zz, zz[_], kF[_])

        # get emulator trained without target sim
        emulator = GPEmulator(
            emulator_label=emulator_label,
            train=False,
            drop_sim=suite + "_" + str(isim),
            model_path=model_path,
        )

        for iz in range(len(testing_data)):
            diffz = np.abs(zz - testing_data[iz]["z"])
            iiz = np.argmin(diffz)
            if diffz[iiz] > 0.01:
                continue

            norm = np.interp(
                k_iMpc,
                emulator.input_norm["k_iMpc"],
                emulator.norm_imF(testing_data[iz]["mF"]),
            )
            yfit = np.log(testing_data[iz]["P1D_Mpc"][ind] / norm)
            popt, _ = curve_fit(emulator.func_poly, k_fit, yfit)
            P1D_Mpc_sm[isim, iiz] = norm * np.exp(emulator.func_poly(k_fit, *popt))
            P1D_Mpc_orig[isim, iiz] = testing_data[iz]["P1D_Mpc"][ind]

            if suite == "nyx":
                int_data = testing_data[iz].copy()
                if ("kF_Mpc" not in int_data) | (
                    np.isfinite(int_data["kF_Mpc"]) == False
                ):
                    int_data["kF_Mpc"] = kFinter[iiz]
            else:
                int_data = testing_data[iz]

            use_data = True
            for par in emulator.emu_params:
                if par not in int_data:
                    use_data = False
                elif np.isfinite(int_data[par]) == False:
                    use_data = False

            if use_data:
                P1D_Mpc_emu[isim, iiz] = emulator.emulate_p1d_Mpc(int_data, k_iMpc)
            else:
                mask[isim, iiz] = False

    return zz, k_iMpc, P1D_Mpc_orig, P1D_Mpc_sm, P1D_Mpc_emu, mask
