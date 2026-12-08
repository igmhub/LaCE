"""Reference-value regression for the packaged MP-Gadget GP emulator.

``CH24_mpgcen_gpr`` is the emulator that cup1d calls ``lace_mpg``.
"""

import numpy as np

from lace.emulator import set_emulator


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
