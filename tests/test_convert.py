"""RDKit, InChI, SMILES, and formula conversion tests."""

import numpy as np
import pytest

pytest.importorskip("rdkit")

from rdkit import Chem

import autogeom
from autogeom import Geometry, rd


def test__inchi_roundtrip() -> None:
    """Test InChI -> Geometry -> InChI."""
    inchi = "InChI=1S/H2O/h1H2"
    assert autogeom.inchi(autogeom.from_inchi(inchi)) == inchi


def test__inchi_is_smallest_over_tied_structures() -> None:
    """Test that tied Lewis structures with different InChIs give the smallest."""
    # Tied with NC=[NH+][O-], whose InChI is InChI=1S/CH4N2O/...
    geo = autogeom.from_smiles("[NH2+]=CN[O-]")
    expected = "InChI=1S/CH3N2O/c2-1-3-4/h1H,(H2-,2,3,4)/q-1/p+1"
    assert autogeom.inchi(geo, resonance=True) == expected


def test__smiles_is_canonical() -> None:
    """Test that equivalent SMILES strings give one canonical SMILES."""
    geo = autogeom.from_smiles("C(C)CCC")
    assert autogeom.smiles(geo) == "CCCCC"


def test__smiles_includes_stereochemistry() -> None:
    """Test that stereochemistry is perceived from the coordinates."""
    smiles = autogeom.smiles(autogeom.from_smiles("C/C=C/C"))
    assert smiles == "C/C=C/C"


@pytest.mark.parametrize("smiles", ["[H]", "[H+]", "[H-]", "[H][H]", "[H].[H][H]"])
def test__smiles_keeps_hydrogens_of_all_hydrogen_species(smiles: str) -> None:
    """Test that a species made only of hydrogen doesn't get an empty SMILES."""
    assert autogeom.smiles(autogeom.from_smiles(smiles)) == smiles


@pytest.mark.parametrize(
    ("symbols", "expected"),
    [
        (["C", "H", "H", "H", "H"], "CH4"),
        (["Cl", "Cl"], "Cl2"),
        # Without carbon, H is ordered alphabetically (strict Hill order)
        (["H", "Cl"], "ClH"),
        (["N", "H", "H", "H"], "H3N"),
        # With carbon, C and H come first, then the rest alphabetically
        (["Cl", "C", "H", "H", "H", "Br", "N"], "CH3BrClN"),
    ],
)
def test__formula_hill_order(symbols: list[str], expected: str) -> None:
    """Test that formulas follow Hill order."""
    natms = len(symbols)
    nelec = sum(autogeom.element.number(s) for s in symbols)
    geo = Geometry(
        symbols=symbols, coordinates=np.eye(natms, 3), charge=0, spin=nelec % 2
    )
    assert autogeom.formula(geo) == expected


# RDKit conversion (C/H/O perception is covered in test_geom_to_mol.py)


@pytest.mark.parametrize(
    "smiles",
    [
        "C[N+](=O)[O-]",
        "[NH4+]",
        "CS(C)=O",
        "O=[N][O]",
        "[NH3+]CC(=O)[O-]",
        "F[C@H](Cl)Br",
    ],
)
def test__rdkit_mol_perceives_structure(smiles: str) -> None:
    """Test that heteroatom bond orders, charges, radicals, and stereo roundtrip."""
    geo = autogeom.from_rdkit_mol(rd.from_smiles(smiles, with_coords=True))
    mol = autogeom.rdkit_mol(geo)

    expected = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == expected
    assert rd.charge(mol) == geo.charge
    assert rd.spin(mol) == geo.spin


@pytest.mark.parametrize("with_coords", [False, True])
def test__from_rdkit_mol_keeps_or_embeds_coordinates(*, with_coords: bool) -> None:
    """Test that a Mol's coordinates are kept, and missing ones embedded."""
    mol = rd.from_smiles("O", with_coords=with_coords)
    geo = autogeom.from_rdkit_mol(mol)
    assert sorted(geo.symbols) == ["H", "H", "O"]
    if with_coords:
        assert np.allclose(
            np.sort(geo.coordinates, axis=0), np.sort(rd.coordinates(mol), axis=0)
        )
    else:
        assert geo.coordinates.shape == (3, 3)
