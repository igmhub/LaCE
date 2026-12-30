"""Thermal-history quantities of the MP-Gadget simulations (``mpg_thermal_histories.csv``)."""

from importlib.resources import files

import numpy as np


def add_heating(entries):
    """Add ``u0_eV_per_mp`` to MP-Gadget archive entries, in place.

    ``u0_eV_per_mp`` is the energy injected by photoheating per unit gas mass
    up to the redshift of the snapshot, in eV per proton mass. All optical-depth
    rescalings, axes and phases of a simulation share it.

    Parameters
    ----------
    entries : list of dict
        Archive entries with ``sim_label`` and ``z``.

    Returns
    -------
    list of dict
        The same list.

    Raises
    ------
    KeyError
        If a simulation or redshift is not in the table.
    """
    with files("lace.archive").joinpath("mpg_thermal_histories.csv").open() as stream:
        table = np.genfromtxt(stream, delimiter=",", names=True, dtype=None, encoding="utf-8")
    values = {(str(row["simulation"]), round(float(row["z"]), 3)): float(row["u0_eV_per_mp"]) for row in table}
    for entry in entries:
        entry["u0_eV_per_mp"] = values[entry["sim_label"], round(float(entry["z"]), 3)]
    return entries
