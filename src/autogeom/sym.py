"""Point groups and rotational symmetry numbers, with MolSym."""

import pint

from ._convert import formula
from ._geometry import Geometry
from .exc import PointGroupError

try:
    import molsym
except ImportError as err:
    msg = "Point groups need MolSym: install `autogeom[sym]`."
    raise ImportError(msg) from err

__all__ = ["DEFAULT_TOL", "point_group", "rotational_symmetry_number"]

DEFAULT_TOL = 0.005
"""Detection tolerance in Å (≈ 1e-2 bohr).

Measured over 400 RGD1 minima (2026-12-09): finds Td for stored CH4, D∞h for
stored CO2, and no MolSym failures; 1e-4 to 1e-3 bohr fail on some molecules.
MolSym's tolerance is not a bound on atom displacements: a CH4 with one C-H
stretched by 0.004 Å comes out D2d here, neither its own C3v nor Td.
"""

_BOHR_PER_ANGSTROM = pint.Quantity(1, "angstrom").m_as("bohr")


def point_group(geo: Geometry, *, tol: float = DEFAULT_TOL) -> str:
    """Point group of a geometry, in MolSym's notation.

    Linear molecules are ``"C0v"`` (C∞v) and ``"D0h"`` (D∞h). Optimized
    geometries are only nearly symmetric, so the group is detected at a loose
    tolerance, without symmetrizing first.

    Args:
        geo: Geometry.
        tol: Detection tolerance in Å.

    Returns:
        The point group, e.g. ``"C2v"``.

    Raises:
        PointGroupError: If MolSym fails at this tolerance.

    Example:
        >>> import autogeom
        >>> from autogeom import sym
        >>> geo = autogeom.Geometry(
        ...     symbols=["O", "H", "H"],
        ...     coordinates=[[0, 0, 0.12], [0, 0.76, -0.48], [0, -0.76, -0.48]],
        ...     charge=0,
        ...     spin=0,
        ... )
        >>> sym.point_group(geo)
        'C2v'
    """
    return _symtext(geo, tol=tol).pg.str


def rotational_symmetry_number(geo: Geometry, *, tol: float = DEFAULT_TOL) -> int:
    """External rotational symmetry number (sigma) of a rigid geometry.

    The order of the point group's rotational subgroup: C_n gives n, D_n 2n,
    S_n n/2, T 12, O 24, I 60, C∞v 1, D∞h 2, and an atom 1.

    Args:
        geo: Geometry.
        tol: Detection tolerance in Å.

    Returns:
        The symmetry number.

    Raises:
        PointGroupError: If MolSym fails at this tolerance.
    """
    symtext = _symtext(geo, tol=tol)
    if symtext.pg.family == "K":  # an atom (Kh), for which MolSym gives None
        return 1
    return symtext.rotational_symmetry_number


def _symtext(geo: Geometry, *, tol: float) -> "molsym.Symtext":
    """MolSym's symmetry information for a geometry.

    Args:
        geo: Geometry.
        tol: Detection tolerance in Å.

    Returns:
        MolSym's `Symtext`.

    Raises:
        PointGroupError: If MolSym fails at this tolerance.
    """
    mol = molsym.Molecule(geo.symbols, geo.coordinates * _BOHR_PER_ANGSTROM, geo.masses)
    mol.tol = tol * _BOHR_PER_ANGSTROM
    try:
        return molsym.Symtext.from_molecule(mol)
    # MolSym raises bare `Exception`s (and `UnboundLocalError`) when detection and
    # atom mapping disagree at a tolerance
    except Exception as err:
        msg = (
            f"No point group for {formula(geo)} at tol={tol} Å: {err}. "
            "Try another tolerance."
        )
        raise PointGroupError(msg) from err
