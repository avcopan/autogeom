"""Tests for `autogeom.sym`."""

import importlib
import sys

import numpy as np
import pytest

pytest.importorskip("molsym")

from autogeom import Geometry, PointGroupError, sym


def _ring(symbol: str, n: int, radius: float, z: float = 0.0) -> list[list]:
    """``n`` atoms evenly spaced on a circle about the z axis."""
    angles = 2 * np.pi * np.arange(n) / n
    return [[symbol, radius * np.cos(a), radius * np.sin(a), z] for a in angles]


def _geometry(atoms: list[list], spin: int = 0) -> Geometry:
    """A geometry from ``[symbol, x, y, z]`` rows in Å."""
    return Geometry(
        symbols=[a[0] for a in atoms],
        coordinates=[a[1:] for a in atoms],
        charge=0,
        spin=spin,
    )


A = 0.629  # CH4's H at (±A, ±A, ±A)

#: Ideal geometries and their textbook rotational symmetry numbers
IDEAL = {
    "H": (_geometry([["H", 0, 0, 0]], spin=1), 1),
    "CH4": (
        _geometry(
            [
                ["C", 0, 0, 0],
                ["H", A, A, A],
                ["H", A, -A, -A],
                ["H", -A, A, -A],
                ["H", -A, -A, A],
            ]
        ),
        12,
    ),
    "CH3": (_geometry([["C", 0, 0, 0], *_ring("H", 3, 1.08)], spin=1), 6),
    "H2O": (
        _geometry([["O", 0, 0, 0.12], ["H", 0, 0.76, -0.48], ["H", 0, -0.76, -0.48]]),
        2,
    ),
    "NH3": (_geometry([["N", 0, 0, 0.38], *_ring("H", 3, 0.94)]), 3),
    "C2H4": (
        _geometry(
            [
                ["C", 0, 0, 0.665],
                ["C", 0, 0, -0.665],
                ["H", 0, 0.92, 1.23],
                ["H", 0, -0.92, 1.23],
                ["H", 0, 0.92, -1.23],
                ["H", 0, -0.92, -1.23],
            ]
        ),
        4,
    ),
    "HCN": (_geometry([["H", 0, 0, -1.066], ["C", 0, 0, 0], ["N", 0, 0, 1.156]]), 1),
    "CO2": (_geometry([["O", 0, 0, -1.16], ["C", 0, 0, 0], ["O", 0, 0, 1.16]]), 2),
    "C6H6": (_geometry([*_ring("C", 6, 1.39), *_ring("H", 6, 2.47)]), 12),
}


#: Stored, optimized geometries (RGD1, B3LYP/TZVP; `mol1` and `mol136573`)
STORED = {
    "CH4": Geometry(
        symbols=["C", "H", "H", "H", "H"],
        coordinates=[
            [-2.76794e-05, 0.0, -4.14359e-05],
            [1.0897872326, 0.0, 0.0001815358],
            [-0.3635890705, 0.0, 1.0273426092],
            [-0.3631850483, 0.8898277324, -0.5138911051],
            [-0.3631850484, -0.8898277324, -0.5138911051],
        ],
        charge=0,
        spin=0,
    ),
    "CO2": Geometry(
        symbols=["O", "C", "O"],
        coordinates=[
            [-1.0706879995, 0.0688029722, 0.0],
            [-3.1657e-06, -0.3791714028, 0.0],
            [1.0706846913, -0.8271470425, 0.0],
        ],
        charge=0,
        spin=0,
    ),
}


@pytest.mark.parametrize("name", IDEAL)
def test_rotational_symmetry_number_of_ideal_geometries(name: str) -> None:
    """The symmetry number from the point group matches the textbook value."""
    geo, sigma = IDEAL[name]
    assert sym.rotational_symmetry_number(geo) == sigma


@pytest.mark.parametrize(
    ("name", "group", "sigma"), [("CH4", "Td", 12), ("CO2", "D0h", 2)]
)
def test_stored_geometries_get_their_full_point_group(
    name: str, group: str, sigma: int
) -> None:
    """Optimized geometries are nearly symmetric: the default tolerance finds the group.

    The Gaussian logs say Cs (sigma 1) for this CH4 and C∞v (sigma 1) for this CO2: they
    were not symmetrized, so they are not a reference.
    """
    geo = STORED[name]
    assert sym.point_group(geo) == group
    assert sym.rotational_symmetry_number(geo) == sigma


def _stretched_ch4(by: float) -> Geometry:
    """Ideal CH4 with its first C-H bond stretched (Å)."""
    geo = IDEAL["CH4"][0]
    coords = geo.coordinates.copy()
    coords[1] *= 1 + by / np.linalg.norm(coords[1])
    return Geometry(symbols=geo.symbols, coordinates=coords, charge=0, spin=0)


def test_tolerance_is_in_angstrom() -> None:
    """A C-H stretched 0.001 Å is Td at the default 0.005 Å, but D2d at 0.005 bohr."""
    geo = _stretched_ch4(0.001)
    assert sym.point_group(geo) == "Td"
    assert sym.point_group(geo, tol=0.0026) == "D2d"


def test_molsym_failure_raises_point_group_error() -> None:
    """MolSym fails on a C-H stretched 0.002 Å at tol 0.002 Å; the error names both."""
    with pytest.raises(PointGroupError, match=r"CH4 at tol=0\.002 Å"):
        sym.point_group(_stretched_ch4(0.002), tol=0.002)


def test_import_without_molsym_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without MolSym, importing the module names `autogeom[sym]`."""
    monkeypatch.setitem(sys.modules, "molsym", None)
    monkeypatch.delitem(sys.modules, sym.__name__)
    with pytest.raises(ImportError, match=r"autogeom\[sym\]"):
        importlib.import_module(sym.__name__)
