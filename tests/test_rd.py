"""rdkit mol tests."""

import math

import numpy as np
import pytest

pytest.importorskip("rdkit")

from rdkit import Chem
from rdkit.Chem import Mol

from autogeom import GeometryConversionError, rd


@pytest.fixture
def water() -> Mol:
    """Water fixture."""
    return rd.from_smiles("O", with_coords=True)


def test__smiles_rt() -> None:
    """Test SMILES roundtrip."""
    smiles = "[H]O[H]"
    water = rd.from_smiles(smiles, with_coords=True)

    assert rd.smiles(water) == smiles


def test__inchi_rt() -> None:
    """Test InChI roundtrip."""
    smiles = "InChI=1S/H2O/h1H2"
    water = rd.from_inchi(smiles, with_coords=True)

    assert rd.inchi(water) == smiles


def test__xyz_rt() -> None:
    """Test XYZ roundtrip."""
    xyz = "1\n\nO      0.000000    0.000000    0.000000\n"
    water = rd.from_xyz_block(xyz)

    assert rd.xyz_block(water) == xyz


def test__coordinates_without_coordinates_raises() -> None:
    """Test that reading coordinates from a Mol without them is rejected."""
    no_coords = rd.from_smiles("O", with_coords=False)
    with pytest.raises(GeometryConversionError, match="no coordinates"):
        rd.coordinates(no_coords)


def test__from_connectivity_singlet_carbene() -> None:
    """Test that a closed-shell lone pair is not turned into radicals."""
    rdm = rd.from_connectivity(["C", "H", "H"], [(0, 1), (0, 2)], spin=0)

    assert rd.spin(rdm) == 0


@pytest.mark.parametrize(
    ("symbols", "bonds", "charge", "spin", "match"),
    [
        (["O", "H", "H"], [(0, 1), (0, 2)], 0, 1, "inconsistent"),
        (["H", "H", "H"], [(0, 1), (1, 2)], 0, 1, "cannot accommodate"),
        (["O", "H"], [(0, 0)], 0, 1, "Invalid bonds"),
        (["H", "H"], [(0, 1)], 0, 2, "No Lewis structure"),
    ],
)
def test__from_connectivity_raises(
    symbols: list[str],
    bonds: list[tuple[int, int]],
    charge: int,
    spin: int,
    match: str,
) -> None:
    """Test that impossible Lewis structures are rejected."""
    with pytest.raises(GeometryConversionError, match=match):
        rd.from_connectivity(symbols, bonds, charge=charge, spin=spin)


def test__from_connectivity_metal_raises() -> None:
    """Test that metals are not supported."""
    with pytest.raises(NotImplementedError, match="metals"):
        rd.from_connectivity(["Fe", "O"], [(0, 1)])


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [("H", 1), ("C", 4), ("N", 4), ("O", 3), ("F", 2), ("S", 6), ("Fe", math.inf)],
)
def test__max_bond_count(symbol: str, expected: float) -> None:
    """Test maximum bond counts, allowing for formal charges of +/-1."""
    assert rd.max_bond_count(symbol) == expected


@pytest.mark.parametrize(
    ("parser", "value"),
    [
        (rd.from_smiles, "C1CC"),
        (rd.from_inchi, "InChI=garbage"),
        (rd.from_xyz_block, "not xyz"),
    ],
)
def test__parse_invalid_raises(parser: object, value: str) -> None:
    """Test that invalid identifiers raise a clear error."""
    with pytest.raises(ValueError, match="Invalid"):
        parser(value)  # ty: ignore[call-non-callable]


def test__add_coordinates_reproducible() -> None:
    """Test that embedding is seeded by default, and can be randomized."""
    coords1 = rd.coordinates(rd.from_smiles("CCO", with_coords=True))
    coords2 = rd.coordinates(rd.from_smiles("CCO", with_coords=True))
    assert np.allclose(coords1, coords2)

    no_coords = rd.from_smiles("CCO")
    coords3 = rd.coordinates(rd.add_coordinates(no_coords, seed=None))
    assert coords3.shape == coords1.shape


def test__set_coordinates_wrong_shape_raises(water: Mol) -> None:
    """Test that coordinates of the wrong shape are rejected."""
    with pytest.raises(ValueError, match="shape"):
        rd.set_coordinates(water, np.zeros((2, 3)))


@pytest.mark.parametrize(
    "smiles",
    [
        # carbocation must not replace an onium
        "CC=[O+][O-]",
        "C=CC=[O+][O-]",
        "CC=[N+]([O-])C",
        "C=[N+]=[N-]",
        "C#[N+][O-]",
        "C=[O+][CH2-]",
        # unchanged
        "CC(=O)[O-]",
        "C[N+](=O)[O-]",
        "[O-][O+]=O",
        "[N-]=[N+]=[N-]",
        "N#[N+][O-]",
        "[C-]#[O+]",
        "O=S=O",
        "CS(C)=O",
        "O=S(=O)(O)O",
        "[O-][N+](=O)[O-]",
        "c1ccccc1",
        "c1ccncc1",
        "C[NH3+]",
        "C=C[O-]",
        "C=C[CH2+]",
        "[CH3+]",
        "B",
        "FB(F)F",
        "[CH3]",
        "C=C[CH2]",
        "[CH2]C=O",
        "[N]=O",
        "[O]N=O",
        "O[O]",
        "CO[O]",
        "[O][O]",
        "[CH2]",
        # no cyclic allene in a small ring; a ring triple bond stays
        "[c]1ccccc1",
        "C1#CCCC1",
    ],
)
def test__from_connectivity_lewis(smiles: str) -> None:
    """Test that the perceived Lewis structure matches the expected resonance form."""
    expected = Chem.AddHs(Chem.MolFromSmiles(smiles))
    symbols = [a.GetSymbol() for a in expected.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in expected.GetBonds()]
    charge = sum(a.GetFormalCharge() for a in expected.GetAtoms())
    spin = sum(a.GetNumRadicalElectrons() for a in expected.GetAtoms())
    rdm = rd.from_connectivity(symbols, bonds, charge=charge, spin=spin)

    assert Chem.MolToSmiles(Chem.RemoveHs(rdm)) == Chem.MolToSmiles(
        Chem.RemoveHs(expected)
    )


def test__from_connectivity_ignores_atom_order() -> None:
    """Test that tied resonance structures don't depend on the atom order."""
    # H2N-CH-NH-O: [NH2+]=CN[O-] and NC=[NH+][O-] have the same cost
    symbols = ["C", "N", "N", "O", "H", "H", "H", "H"]
    bonds = [(0, 1), (0, 2), (2, 3), (1, 4), (1, 5), (0, 6), (2, 7)]
    last = len(symbols) - 1

    rdm = rd.from_connectivity(symbols, bonds)
    reordered = rd.from_connectivity(
        symbols[::-1], [(last - i, last - j) for i, j in bonds]
    )

    assert rd.smiles(rdm) == rd.smiles(reordered)


@pytest.mark.parametrize(
    ("smiles", "count"),
    [
        ("C=C[C]=CC", 2),  # and [CH2]C=C=CC
        ("CC=C[O]", 2),  # and C[CH]C=O: the radical nudge doesn't count
    ],
)
def test__lewis_structures_ties(smiles: str, count: int) -> None:
    """Test that every lowest-cost structure is found."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    mols = rd.lewis_structures(symbols, bonds, spin=1)

    smis = {Chem.MolToSmiles(m, kekuleSmiles=True) for m in mols}
    assert len(mols) == len(smis) == count


def test__lewis_structures_keep_kekule_orders() -> None:
    """Test that the benzocyclopropenone radical's 3-ring fusion bond is double once."""
    # stjohn:459988_b73778: O=C1C2=C[C]=CC=C12, ring fusion bond (2, 7)
    symbols = ["O", "C", "C", "C", "C", "C", "C", "C", "H", "H", "H"]
    bonds = [(0, 1), (1, 2), (1, 7), (2, 3), (2, 7), (3, 4), (3, 8), (4, 5)]
    bonds += [(5, 6), (5, 9), (6, 7), (6, 10)]
    mols = rd.lewis_structures(symbols, bonds, spin=1)

    orders = sorted(m.GetBondBetweenAtoms(2, 7).GetBondTypeAsDouble() for m in mols)
    assert orders == [1.0, 2.0]


def test__lewis_structures_limit_raises() -> None:
    """Test that more structures than `max_count` raise rather than truncate."""
    symbols = ["C"] * 6 + ["H"] * 6
    bonds = [(i, (i + 1) % 6) for i in range(6)] + [(i, i + 6) for i in range(6)]
    with pytest.raises(rd.LewisStructureLimitError):
        rd.lewis_structures(symbols, bonds, max_count=1)
