"""Reference-value regression for the packaged MP-Gadget GP emulator.

``CH24_mpgcen_gpr`` is the emulator that cup1d calls ``lace_mpg``.
"""

import numpy as np
import pytest

from lace.archive.gadget_archive import GadgetArchive
from lace.archive.thermal_histories import add_heating
from lace.emulator import set_emulator
from lace.emulator.smoothing_manager import apply_smoothing


def test_ch24_mpgcen_gpr_emulation():
    """P1D(k) in Mpc units for fixed inputs matches the stored reference."""

    emulator = set_emulator("CH24_mpgcen_gpr")
    k_iMpc = np.geomspace(0.1, 4.0, 100)
    input_params = {
        "Delta2_p": [0.30, 0.35, 0.40],
        "n_p": [-2.3, -2.3, -2.3],
        "alpha_p": [-0.215, -0.215, -0.215],
        "mF": [0.66, 0.66, 0.66],
        "gamma": [1.5, 1.5, 1.5],
        "sigT_Mpc": [0.128, 0.128, 0.128],
        "kF_Mpc": [10.5, 10.5, 10.5],
    }

    P1D_Mpc = emulator.emulate_p1d_Mpc(input_params, k_iMpc)

    assert P1D_Mpc.shape == (3, len(k_iMpc))
    np.testing.assert_allclose(
        P1D_Mpc[:, [0, 49, 99]],
        [
            [0.54043298, 0.31625583, 0.04142718],
            [0.56596408, 0.32841439, 0.04143160],
            [0.59275015, 0.34078060, 0.04083727],
        ],
        rtol=1.0e-6,
    )


# lace_mpg_kF: the differences between boxes that u0 describes are noise for its GP, which does not interpolate the training set
@pytest.mark.parametrize("label, rtol", [("lace_mpg_u0", 1.0e-2), ("lace_mpg_kF", 2.0e-2)])
def test_lace_mpg_6_reproduces_central(label, rtol):
    """lace_mpg_u0 and lace_mpg_kF match the smoothed P1D of mpg_central (in their training set) up to 6/Mpc."""

    emulator = set_emulator(label)
    archive = GadgetArchive(postproc="Cabayol23_fixp3d")
    data = add_heating([dict(entry) for entry in archive.get_testing_data("mpg_central")])
    apply_smoothing(emulator, data)
    k_iMpc = data[0]["k_iMpc"]
    use = (k_iMpc > 0) & (k_iMpc < emulator.kmax_Mpc)
    model = {name: np.array([entry[name] for entry in data]) for name in emulator.emu_params}
    P1D_Mpc = emulator.emulate_p1d_Mpc(model, k_iMpc[use])

    assert emulator.kmax_Mpc == 6.0
    assert P1D_Mpc.shape == (11, use.sum())
    np.testing.assert_allclose(P1D_Mpc, [entry["P1D_Mpc_smooth"][use] for entry in data], rtol=rtol)
