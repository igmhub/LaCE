import numpy as np
from scipy.optimize import curve_fit

from lace.emulator import poly_p1d


def apply_smoothing(emulator, data, fprint=print):
    """Attach emulator-compatible smooth P1D arrays to archive entries.

    Parameters
    ----------
    emulator : object
        Emulator exposing ``emu_type``, k limits, and smoothing/normalization
        attributes appropriate to that type.
    data : mapping or list of mapping
        Entry or entries with ``k_iMpc`` in 1/Mpc and ``P1D_Mpc`` in Mpc.
        Entries are modified in place by adding ``P1D_Mpc_smooth``.
    fprint : callable, default=print
        Informational-output callable.

    Returns
    -------
    None
        The input containers carry the newly attached smoothed spectra.

    Raises
    ------
    ValueError
        If input spectra are absent or ``emu_type`` is unsupported.
    """

    type_data = type(data)
    if type_data is not list:
        data = [data]

    if (data[0]["P1D_Mpc"] is None) | (data[0]["k_iMpc"] is None):
        raise ValueError("P1D_Mpc or k_iMpc not defined")

    if emulator.emu_type == "k_bin":
        # No smoothing
        fprint("k-bin emulator, no smoothing is applied")
        pass
    elif emulator.emu_type == "polyfit":
        fprint("polyfit emulator, smoothing is applied")
        # Polynomial smoothing
        for ii in range(len(data)):
            fit_p1d = poly_p1d.PolyP1D(
                data[ii]["k_iMpc"],
                data[ii]["P1D_Mpc"],
                kmin_Mpc=1e-10,
                kmax_Mpc=emulator.kmax_Mpc,
                deg=emulator.ndeg,
            )
            data[ii]["P1D_Mpc_smooth"] = fit_p1d.P_Mpc(data[ii]["k_iMpc"])
    elif emulator.emu_type == "k_bin_sm":
        fprint("k_bin_sm emulator, smoothing is applied")
        # Nonlinear smoothing
        for ii in range(len(data)):
            _ = emulator.Kernel_Smoothing.apply_kernel_smoothing(
                data[ii]["k_iMpc"], data[ii]
            )
            data[ii]["P1D_Mpc_smooth"] = _
    elif emulator.emu_type == "gpolyfit":
        for ii in range(len(data)):
            ind_k = (data[ii]["k_iMpc"] > 0) & (
                data[ii]["k_iMpc"] < emulator.kmax_Mpc
            )
            k_iMpc = data[ii]["k_iMpc"][ind_k]
            k_fit = k_iMpc / emulator.kmax_Mpc

            norm = np.interp(
                k_iMpc,
                emulator.input_norm["k_iMpc"],
                emulator.norm_imF(data[ii]["mF"]),
            )

            y2fit = np.log(data[ii]["P1D_Mpc"][ind_k] / norm)
            par_fit, _ = curve_fit(emulator.func_poly, k_fit, y2fit)

            log_unorm_p1d = emulator.func_poly(
                data[ii]["k_iMpc"] / emulator.kmax_Mpc, *par_fit
            )

            norm = np.interp(
                data[ii]["k_iMpc"],
                emulator.input_norm["k_iMpc"],
                emulator.norm_imF(data[ii]["mF"]),
            )

            data[ii]["P1D_Mpc_smooth"] = np.exp(log_unorm_p1d) * norm
    else:
        raise ValueError(
            "Smoothing technique not recognized:", emulator.emu_type
        )

    if type_data is not list:
        data = data[0]
