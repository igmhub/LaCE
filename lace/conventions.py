"""Scientific naming and array conventions shared by LaCE interfaces."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

UNIT_SUFFIXES = {
    "iMpc": "Mpc^-1",
    "Mpc": "Mpc (or the corresponding positive power for a spectrum)",
    "ikms": "(km/s)^-1 = s/km",
    "kms": "km/s (or the corresponding positive power)",
}
# Spellings found in archives, caches, emulator metadata and saved results
# written before the inverse-unit convention. They are translated at load time
# only; code and newly written files use the canonical names.
LEGACY_UNIT_KEYS = {
    "k_Mpc": "k_iMpc",
    "k_kms": "k_ikms",
    "k1d_Mpc": "k1d_iMpc",
    "k3d_Mpc": "k3d_iMpc",
    "p1d_Mpc": "P1D_Mpc",
    "p3d_Mpc": "P3D_Mpc",
    "Pk_kms": "P1D_kms",
    "dkms_dMpc": "dkms_diMpc",
}
_LEGACY_KEY_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])("
    + "|".join(sorted(map(re.escape, LEGACY_UNIT_KEYS), key=len, reverse=True))
    + r")(?![A-Za-z0-9])"
)


def canonical_unit_key(key: Any) -> Any:
    """Return the canonical spelling of one serialized key.

    Legacy components are replaced where they are delimited by underscores or
    the ends of the key, so derived keys such as ``"p1d_Mpc_mF"`` or
    ``"k_Mpc_emu"`` become ``"P1D_Mpc_mF"`` and ``"k_iMpc_emu"``.

    Parameters
    ----------
    key : object
        Dictionary key; non-string keys are returned unchanged.

    Returns
    -------
    object
        Canonical key.
    """
    if not isinstance(key, str):
        return key
    return _LEGACY_KEY_PATTERN.sub(lambda m: LEGACY_UNIT_KEYS[m.group(1)], key)


def canonicalize_unit_keys(values: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy with legacy scientific keys made canonical.

    Use this only where dictionaries are read from files written before the
    inverse-unit convention (see :data:`LEGACY_UNIT_KEYS`).

    Parameters
    ----------
    values : dict
        Mapping that may contain legacy serialized science keys.

    Returns
    -------
    dict
        Shallow copy in which every legacy key is renamed to its canonical
        spelling. If both spellings are present the canonical value wins and
        the legacy entry is dropped.
    """
    result = {}
    for key, value in values.items():
        new = canonical_unit_key(key)
        if new != key and new in values:
            continue
        result[new] = value
    return result


def validate_wavenumber(values: Any, *, name: str) -> np.ndarray:
    """Return a finite, positive, one-dimensional wavenumber array.

    Parameters
    ----------
    values : array-like
        Wavenumbers in the units implied by ``name``.
    name : str
        Field name included in validation errors.

    Returns
    -------
    ndarray
        One-dimensional floating-point array.

    Raises
    ------
    ValueError
        If the input is not one-dimensional, finite, and strictly positive.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not np.all(np.isfinite(array)) or np.any(array <= 0):
        raise ValueError(f"{name} must be a finite, positive 1D array")
    return array
