"""Functions on RDKit `Mol` objects."""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import Bounds, LinearConstraint, milp

from . import element
from .exc import GeometryConversionError
from .types import FloatArray, IntArray

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Mol, rdDetermineBonds
    from rdkit.Chem.rdDistGeom import EmbedMolecule
except ImportError as err:
    msg = "autogeom.rd needs RDKit: install `autogeom[rd]`."
    raise ImportError(msg) from err

__all__ = [
    "EMBED_SEED",
    "LewisStructureLimitError",
    "add_atom_numbers",
    "add_coordinates",
    "assign_stereochemistry",
    "canonical_ranks",
    "charge",
    "chiral_centers",
    "coordinates",
    "from_connectivity",
    "from_inchi",
    "from_smiles",
    "from_xyz_block",
    "has_coordinates",
    "inchi",
    "lewis_structures",
    "max_bond_count",
    "set_coordinates",
    "smiles",
    "spin",
    "symbols",
    "xyz_block",
]

EMBED_SEED = 0xF00D
"""Default random seed for coordinate embedding, for reproducible geometries."""


class LewisStructureLimitError(GeometryConversionError):
    """A molecule has more lowest-cost Lewis structures than the limit."""


# String and xyz conversion
def from_smiles(smi: str, *, with_coords: bool = False) -> Mol:
    """Parse a SMILES string.

    Args:
        smi: SMILES string.
        with_coords: If `True`, embed 3D coordinates.

    Returns:
        RDKit molecule with explicit hydrogens.

    Raises:
        ValueError: If the SMILES string cannot be parsed.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        msg = f"Invalid SMILES: {smi!r}"
        raise ValueError(msg)
    mol = Chem.AddHs(mol)
    if with_coords:
        add_coordinates(mol, in_place=True)
    return mol


def smiles(mol: Mol) -> str:
    """Write a canonical, non-isomeric SMILES string.

    Hydrogens are written as they appear in the molecule, so water with explicit
    hydrogens (e.g. from `from_smiles`) gives ``[H]O[H]``.

    Args:
        mol: RDKit molecule.

    Returns:
        SMILES string.
    """
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def from_inchi(inchi: str, *, with_coords: bool = False) -> Mol:
    """Parse an InChI string.

    Args:
        inchi: InChI string.
        with_coords: If `True`, embed 3D coordinates.

    Returns:
        RDKit molecule with explicit hydrogens.

    Raises:
        ValueError: If the InChI string cannot be parsed.
    """
    mol = Chem.MolFromInchi(inchi, sanitize=True, removeHs=False)
    if mol is None:
        msg = f"Invalid InChI: {inchi!r}"
        raise ValueError(msg)
    mol = Chem.AddHs(mol)
    if with_coords:
        add_coordinates(mol, in_place=True)
    return mol


def inchi(mol: Mol, *, stereo: bool = True) -> str:
    """Write a standard InChI string.

    Args:
        mol: RDKit molecule.
        stereo: Whether to include the stereo layers.

    Returns:
        InChI string.

    Raises:
        ValueError: If InChI generation fails.
    """
    options = "" if stereo else "-SNon"
    ich = Chem.inchi.MolBlockToInchi(
        Chem.rdmolfiles.MolToMolBlock(mol), options=options
    )
    if not ich:
        msg = f"InChI generation failed for {Chem.MolToSmiles(mol)!r}."
        raise ValueError(msg)
    return ich


def from_xyz_block(xyz_block: str) -> Mol:
    """Parse an xyz block, determining connectivity (but not bond orders).

    Args:
        xyz_block: The xyz block.

    Returns:
        RDKit molecule.

    Raises:
        ValueError: If the xyz block cannot be parsed.
    """
    raw_mol = Chem.MolFromXYZBlock(xyz_block)
    if raw_mol is None:
        msg = f"Invalid xyz block: {xyz_block!r}"
        raise ValueError(msg)
    conn_mol = Chem.Mol(raw_mol)
    rdDetermineBonds.DetermineConnectivity(conn_mol)
    return conn_mol


def xyz_block(mol: Mol) -> str:
    """Write an xyz block.

    Args:
        mol: RDKit molecule.

    Returns:
        The xyz block.
    """
    return Chem.MolToXYZBlock(mol)


# Accessors
def symbols(mol: Mol) -> list[str]:
    """Get the atomic symbols.

    Args:
        mol: RDKit molecule.

    Returns:
        Atomic symbols.
    """
    return [a.GetSymbol() for a in mol.GetAtoms()]


def coordinates(mol: Mol) -> FloatArray:
    """Get the atomic coordinates.

    Args:
        mol: RDKit molecule.

    Returns:
        Coordinates, shape ``(N, 3)``.

    Raises:
        GeometryConversionError: If the molecule has no coordinates.
    """
    if not has_coordinates(mol):
        msg = "Molecule has no coordinates. Did you forget to add them?"
        raise GeometryConversionError(msg)

    return np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)


def charge(mol: Mol) -> int:
    """Get the total formal charge.

    Args:
        mol: RDKit molecule.

    Returns:
        Molecular charge.
    """
    return Chem.GetFormalCharge(mol)


def spin(mol: Mol) -> int:
    """Get the number of unpaired electrons.

    Args:
        mol: RDKit molecule.

    Returns:
        Number of unpaired electrons.
    """
    return Descriptors.NumRadicalElectrons(mol)


def has_coordinates(mol: Mol) -> bool:
    """Check whether the molecule has a conformer.

    Args:
        mol: RDKit molecule.

    Returns:
        `True` if the molecule has coordinates.
    """
    return bool(mol.GetNumConformers())


# Coordinates
def set_coordinates(mol: Mol, coords: FloatArray, *, in_place: bool = False) -> Mol:
    """Set the atomic coordinates, replacing any existing conformers.

    Args:
        mol: RDKit molecule.
        coords: Coordinates, shape ``(N, 3)``.
        in_place: If `True`, modify `mol` instead of returning a copy.

    Returns:
        The molecule with the given coordinates.

    Raises:
        ValueError: If `coords` does not have shape ``(N, 3)``.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.shape != (mol.GetNumAtoms(), 3):
        msg = (
            f"Expected coordinates of shape ({mol.GetNumAtoms()}, 3), "
            f"got {coords.shape}."
        )
        raise ValueError(msg)

    mol = mol if in_place else Mol(mol)
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, (x, y, z) in enumerate(coords.tolist()):
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    return mol


def add_coordinates(
    mol: Mol, *, seed: int | None = EMBED_SEED, in_place: bool = False
) -> Mol:
    """Embed 3D coordinates if the molecule has none.

    Args:
        mol: RDKit molecule.
        seed: Random seed for embedding. If `None`, use a random seed.
        in_place: If `True`, modify `mol` instead of returning a copy.

    Returns:
        The molecule with coordinates, or `mol` unchanged if it already had
        them.

    Raises:
        GeometryConversionError: If embedding fails, even from random initial
            coordinates.
    """
    if has_coordinates(mol):
        return mol

    mol = mol if in_place else Mol(mol)
    seed = -1 if seed is None else seed
    if EmbedMolecule(mol, randomSeed=seed) == -1 and (
        EmbedMolecule(mol, randomSeed=seed, useRandomCoords=True) == -1
    ):
        msg = f"Failed to embed coordinates for {Chem.MolToSmiles(mol)!r}."
        raise GeometryConversionError(msg)
    return mol


# Labels and stereochemistry
def add_atom_numbers(
    mol: Mol, to_number: Mapping[int, int], *, in_place: bool = False
) -> Mol:
    """Label atoms for drawing as ``f"{symbol}{number}"``.

    Args:
        mol: RDKit molecule.
        to_number: Number for each atom index.
        in_place: If `True`, modify `mol` instead of returning a copy.

    Returns:
        The molecule with ``"atomLabel"`` properties set.
    """
    mol = mol if in_place else Mol(mol)
    for atom in mol.GetAtoms():
        number = to_number[atom.GetIdx()]
        atom.SetProp("atomLabel", f"{atom.GetSymbol()}{number}")
    return mol


def canonical_ranks(mol: Mol, *, break_ties: bool = True) -> list[int]:
    """Rank atoms canonically.

    Args:
        mol: RDKit molecule.
        break_ties: If `True`, break ties so that every rank is unique.

    Returns:
        Canonical rank of each atom.
    """
    ranks = Chem.CanonicalRankAtoms(mol=mol, breakTies=break_ties)
    return cast("list[int]", ranks)


def assign_stereochemistry(mol: Mol, *, in_place: bool = False) -> Mol:
    """Assign stereochemistry from the 3D coordinates.

    Args:
        mol: RDKit molecule.
        in_place: If `True`, modify `mol` instead of returning a copy.

    Returns:
        The molecule with stereochemistry tags.
    """
    mol = mol if in_place else Mol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def chiral_centers(mol: Mol) -> list[tuple[int, str]]:
    """Find chiral centers and their R/S labels.

    Args:
        mol: RDKit molecule.

    Returns:
        ``(index, label)`` pairs for all chiral centers.
    """
    mol = assign_stereochemistry(mol)
    return Chem.FindMolChiralCenters(mol, useLegacyImplementation=False)


# Lewis structure perception
# Integer program penalties. Charges cost more than valence expansion (DMSO is
# CS(C)=O, not C[S+](C)[O-]); a closed-shell lone pair costs more than a pair of
# charges (CO is [C-]#[O+]).
_CHARGE_COST = 10.0
_EXPANDED_VALENCE_COST = 4.0
_LONE_PAIR_COST = 25.0
# Incomplete octet (group 13 effective element, e.g. a carbocation): above the
# electronegativity tie-breaks, below a charge, so + goes on N/O onium atoms
_INCOMPLETE_OCTET_COST = 5.0
_MULTIRADICAL_ATOM_COST = 2.0
# Electronegativity tie-breakers, too small to override the penalties above
_CHARGE_EN_COST = 0.01
_RADICAL_EN_COST = 0.001
# An sp atom (two double bonds or a triple) in a small ring: below every real cost
# (>= 2), so it only breaks ties, e.g. the phenyl radical's Kekulé structures
# against its cyclic allenes
_SMALL_RING_SP_COST = 1.0
_SMALL_RING_MAX_SIZE = 8
# Costs are solved as integers on this grid, so that equal costs tie exactly
_COST_GRID = 1e-5
_MILP_INFEASIBLE = 2

_GROUP_13_NUMBERS = frozenset({5, 13, 31, 49, 81, 113})

_BOND_TYPES = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
}
_MAX_BOND_ORDER = 3
_MAX_RADICALS_PER_ATOM = 3


def max_bond_count(symbol: str, *, max_charge: int = 1) -> float:
    """Get the maximum number of bonds to an atom.

    Formal charges up to `max_charge` in magnitude are allowed, with a charged
    atom taking the valences of its isoelectronic neutral counterpart (as in
    `from_connectivity`), e.g. 4 for N (as N+), 3 for O (as O+), and 6 for S.

    Args:
        symbol: Atomic symbol.
        max_charge: Maximum magnitude of the formal charge.

    Returns:
        Maximum bond count, or `math.inf` if RDKit places no limit on the
        valence (e.g. for metals).
    """
    periodic_table = Chem.GetPeriodicTable()
    z = element.number(symbol)
    count = 0
    for chg in range(-max_charge, max_charge + 1):
        z_eff = z - chg
        if z_eff <= 0:
            continue
        valences = list(periodic_table.GetValenceList(z_eff))
        if -1 in valences:
            return math.inf
        count = max(count, *valences)
    return count


def from_connectivity(
    symbols: Sequence[str],
    bonds: Collection[tuple[int, int]],
    *,
    charge: int = 0,
    spin: int = 0,
    coords: ArrayLike | None = None,
) -> Mol:
    """Build a molecule from connectivity, perceiving its Lewis structure.

    Bond orders, formal charges, and radical electrons come from an integer
    linear program over the bonded atoms:

    - Each atom takes one (charge, valence) state from RDKit's valence model,
      where a charged atom uses the valences of its isoelectronic neutral
      counterpart.
    - Each bond takes an order of 1, 2, or 3.
    - Each atom's valence is saturated by its bond orders plus radical electrons.
    - Formal charges sum to `charge` and radical electrons sum to `spin`.

    The objective penalizes, from most to least severe: closed-shell lone pairs
    beyond the default valence (singlet carbenes), formal charges, valence
    expansion, incomplete octets (e.g. a carbocation, so that a needed + goes
    on an onium N or O), multiple radical electrons on one atom, and an sp atom
    (two double bonds or a triple) in a ring of up to 8 atoms. Ties put negative
    charge on more electronegative atoms, and positive charge and radicals on
    less electronegative ones.

    Args:
        symbols: Atomic symbols.
        bonds: Pairs of bonded atom indices.
        charge: Total molecular charge.
        spin: Number of unpaired electrons.
        coords: Coordinates, shape ``(N, 3)``, added as a conformer if given.

    Returns:
        Sanitized RDKit molecule with explicit hydrogens.

    Raises:
        NotImplementedError: If the molecule contains a metal.
        GeometryConversionError: If no Lewis structure is consistent with the
            connectivity, charge, and spin.
    """
    edges = _checked_edges(symbols, bonds, charge=charge, spin=spin)
    program = _LewisProgram.build(symbols, edges, charge=charge, spin=spin)
    sol = program.solve()
    if sol is None:
        msg = f"No Lewis structure found for charge {charge} and spin {spin}."
        raise GeometryConversionError(msg)
    return _lewis_mol(symbols, edges, program.decode(sol), coords=coords)


def _checked_edges(
    symbols: Sequence[str],
    bonds: Collection[tuple[int, int]],
    *,
    charge: int,
    spin: int,
) -> list[tuple[int, int]]:
    """Sort and check the bonds, and check the spin against the electron count.

    Raises:
        GeometryConversionError: If a bond or the spin is invalid.
    """
    natms = len(symbols)
    edges = sorted({(min(i, j), max(i, j)) for i, j in map(tuple, bonds)})
    if any(i == j or not 0 <= i < j < natms for i, j in edges):
        msg = f"Invalid bonds for {natms} atoms: {edges}"
        raise GeometryConversionError(msg)

    nelec = sum(map(element.number, symbols)) - charge
    if spin < 0 or spin > nelec or (nelec - spin) % 2:
        msg = f"Spin {spin} is inconsistent with {nelec} electrons (charge {charge})."
        raise GeometryConversionError(msg)
    return edges


def _lewis_mol(
    symbols: Sequence[str],
    edges: Sequence[tuple[int, int]],
    structure: tuple[list[int], list[int], list[int]],
    *,
    coords: ArrayLike | None,
) -> Mol:
    """Build and sanitize a molecule from a solved Lewis structure.

    `structure` holds the formal charge and radical electrons per atom and the bond
    order per edge.

    Raises:
        GeometryConversionError: If the structure fails sanitization.
    """
    charges, radicals, orders = structure
    rwmol = Chem.RWMol()
    for symb, chg, nrad in zip(symbols, charges, radicals, strict=True):
        atom = Chem.Atom(element.number(symb))
        atom.SetFormalCharge(chg)
        atom.SetNumRadicalElectrons(int(nrad))
        atom.SetNoImplicit(True)  # noqa: FBT003
        rwmol.AddAtom(atom)
    for (i, j), order in zip(edges, orders, strict=True):
        rwmol.AddBond(i, j, _BOND_TYPES[order])

    mol = rwmol.GetMol()
    if coords is not None:
        set_coordinates(mol, np.asarray(coords, dtype=np.float64), in_place=True)

    try:
        # Skip radical perception, which would turn closed-shell lone pairs
        # (e.g. singlet carbenes) into radicals
        Chem.SanitizeMol(
            mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_FINDRADICALS,
        )
    except Chem.MolSanitizeException as err:
        msg = f"Perceived Lewis structure failed sanitization: {err}"
        raise GeometryConversionError(msg) from err

    return mol


def lewis_structures(  # noqa: PLR0913
    symbols: Sequence[str],
    bonds: Collection[tuple[int, int]],
    *,
    charge: int = 0,
    spin: int = 0,
    coords: ArrayLike | None = None,
    max_count: int | None = 64,
) -> list[Mol]:
    """Find every lowest-cost Lewis structure of a connectivity.

    The cost is that of `from_connectivity`, apart from its electronegativity
    tie-break for radicals: an unpaired electron ties across positions that are
    otherwise equally good (vinoxy is both ``CC=C[O]`` and ``C[CH]C=O``), while a
    charge still goes on the more electronegative atom.

    Args:
        symbols: Atomic symbols.
        bonds: Pairs of bonded atom indices.
        charge: Total molecular charge.
        spin: Number of unpaired electrons.
        coords: Coordinates, shape ``(N, 3)``, added as a conformer if given.
        max_count: Most structures to return; `None` for no limit.

    Returns:
        Sanitized RDKit molecules with explicit hydrogens, in no particular order.
        Each keeps its structure's Kekulé bond orders, with RDKit's aromatic flags.

    Raises:
        NotImplementedError: If the molecule contains a metal.
        GeometryConversionError: If no Lewis structure is consistent with the
            connectivity, charge, and spin.
        LewisStructureLimitError: If there are more than `max_count` structures.
    """
    edges = _checked_edges(symbols, bonds, charge=charge, spin=spin)
    program = _LewisProgram.build(
        symbols, edges, charge=charge, spin=spin, radical_en=False
    )
    sols: list[IntArray] = []
    while (sol := program.solve(sols)) is not None:
        if sols and program.cost @ sol > program.cost @ sols[0]:
            break
        if max_count is not None and len(sols) == max_count:
            msg = f"More than {max_count} lowest-cost Lewis structures."
            raise LewisStructureLimitError(msg)
        sols.append(sol)
    if not sols:
        msg = f"No Lewis structure found for charge {charge} and spin {spin}."
        raise GeometryConversionError(msg)

    mols = []
    for sol in sols:
        structure = program.decode(sol)
        mol = _lewis_mol(symbols, edges, structure, coords=coords)
        # Sanitization made aromatic bonds AROMATIC; give back this structure's
        # orders, keeping the aromatic flags
        for bond, order in zip(mol.GetBonds(), structure[2], strict=True):
            bond.SetBondType(_BOND_TYPES[order])
        mols.append(mol)
    return mols


@dataclass(frozen=True, slots=True)
class _AtomState:
    """Candidate (charge, valence) state of an atom, with its cost."""

    atom: int
    charge: int
    valence: int
    cost: float


def _atom_states(
    idx: int, symbol: str, degree: int, max_charge: int
) -> list[_AtomState]:
    """Enumerate the (charge, valence) states of an atom that allow `degree` bonds.

    A charged atom takes the valences of its isoelectronic neutral counterpart
    (e.g. N+ ~ C, O- ~ F, F- ~ Ne), as in RDKit's valence model.

    Raises:
        NotImplementedError: If the atom is a metal.
        GeometryConversionError: If no state allows `degree` bonds.
    """
    if element.is_metal(symbol):
        msg = f"Bond perception is not implemented for metals (atom {idx}: {symbol})."
        raise NotImplementedError(msg)

    periodic_table = Chem.GetPeriodicTable()
    z = element.number(symbol)
    en = element.electronegativity(symbol) or 0.0

    states = []
    for chg in range(-max_charge, max_charge + 1):
        z_eff = z - chg
        if z_eff < 0:
            continue
        valences = [0] if z_eff == 0 else list(periodic_table.GetValenceList(z_eff))
        if -1 in valences:
            continue

        cost = _CHARGE_COST * abs(chg) + _CHARGE_EN_COST * chg * en
        if z_eff in _GROUP_13_NUMBERS:
            cost += _INCOMPLETE_OCTET_COST
        states.extend(
            _AtomState(idx, chg, val, cost + _EXPANDED_VALENCE_COST * rank)
            for rank, val in enumerate(valences)
            if val >= degree
        )
        # Closed-shell state with an extra lone pair (e.g. singlet carbene)
        val = valences[0] - 2
        if val >= degree and val not in valences:
            states.append(_AtomState(idx, chg, val, cost + _LONE_PAIR_COST))

    if not states:
        msg = f"Atom {idx} ({symbol}) cannot accommodate {degree} bonds."
        raise GeometryConversionError(msg)

    return states


def _connectivity_ranks(
    symbols: Sequence[str], edges: Sequence[tuple[int, int]]
) -> list[int]:
    """Rank the atoms canonically by elements and connectivity alone."""
    rwmol = Chem.RWMol()
    for symb in symbols:
        atom = Chem.Atom(element.number(symb))
        atom.SetNoImplicit(True)  # noqa: FBT003
        rwmol.AddAtom(atom)
    for i, j in edges:
        rwmol.AddBond(i, j, Chem.BondType.SINGLE)
    rwmol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(rwmol)
    return canonical_ranks(rwmol)


def _in_small_ring(atom: int, neighbors: Sequence[Sequence[int]]) -> bool:
    """Check whether a 2-coordinate atom's smallest ring has up to 8 atoms."""
    if len(neighbors[atom]) != 2:  # noqa: PLR2004
        return False
    start, end = neighbors[atom]
    dist = {start: 0}
    front = [start]
    while front and end not in dist:
        front_ = []
        for i in front:
            for j in neighbors[i]:
                if j != atom and j not in dist:
                    dist[j] = dist[i] + 1
                    front_.append(j)
        front = front_
    return end in dist and dist[end] + 2 <= _SMALL_RING_MAX_SIZE


@dataclass(frozen=True)
class _LewisProgram:
    """The integer program described in `from_connectivity`.

    It is written in canonical atom order, so that the solver's pick among tied
    structures doesn't depend on the input atom order. Each bond order is two 0/1
    variables (order >= 2, order >= 3), so that a no-good cut can exclude one
    structure. Costs are integers on `_COST_GRID`, so that ties are exact.

    Variables: state selectors | order >= 2 | order >= 3 | first radical |
    additional radicals | small-ring sp atoms.
    """

    natms: int
    states: list[_AtomState]
    pos: list[int]
    bond_order: list[int]
    cost: FloatArray
    amat: FloatArray
    lower: FloatArray
    upper: FloatArray
    var_upper: FloatArray

    @classmethod
    def build(
        cls,
        symbols: Sequence[str],
        edges: Sequence[tuple[int, int]],
        *,
        charge: int,
        spin: int,
        radical_en: bool = True,
    ) -> "_LewisProgram":
        """Build the program; `radical_en=False` leaves out the radical nudge."""
        natms, nbd = len(symbols), len(edges)
        neighbors = [
            [j for e in edges if i in e for j in e if j != i] for i in range(natms)
        ]

        # `pos` is each atom's place in canonical order, `order` the atom at each place
        pos = _connectivity_ranks(symbols, edges)
        order = np.argsort(pos).tolist()
        bond_order = sorted(range(nbd), key=lambda k: sorted(pos[i] for i in edges[k]))
        max_charge = max(1, abs(charge))
        states = [
            state
            for idx in order
            for state in _atom_states(
                idx, symbols[idx], len(neighbors[idx]), max_charge
            )
        ]
        strained = [i for i in order if _in_small_ring(i, neighbors)]

        nst = len(states)
        ibd2, ibd3, irad1 = nst, nst + nbd, nst + 2 * nbd
        irad2, istr = irad1 + natms, irad1 + 2 * natms
        nvar = istr + len(strained)

        radical_en_cost = _RADICAL_EN_COST if radical_en else 0.0
        ens = np.array([element.electronegativity(symbols[i]) or 0.0 for i in order])
        cost = np.zeros(nvar)
        cost[:nst] = [s.cost for s in states]
        cost[irad1:irad2] = radical_en_cost * ens
        cost[irad2:istr] = _MULTIRADICAL_ATOM_COST + radical_en_cost * ens
        cost[istr:] = _SMALL_RING_SP_COST
        cost = np.rint(cost / _COST_GRID)

        var_upper = np.ones(nvar)
        var_upper[irad2:istr] = _MAX_RADICALS_PER_ATOM - 1

        # Rows: one state per atom | valence saturation per atom | total charge |
        # spin | order >= 3 needs order >= 2 | small-ring sp atoms
        nrow = 2 * natms + 2 + nbd + 3 * len(strained)
        amat = np.zeros((nrow, nvar))
        lower = np.zeros(nrow)
        upper = np.zeros(nrow)
        lower[:natms] = upper[:natms] = 1
        lower[2 * natms : 2 * natms + 2] = upper[2 * natms : 2 * natms + 2] = (
            charge,
            spin,
        )
        for k, state in enumerate(states):
            amat[pos[state.atom], k] = 1
            amat[natms + pos[state.atom], k] = -state.valence
            amat[2 * natms, k] = state.charge
        var_of_edge = np.argsort(bond_order)
        for e, (i, j) in enumerate(edges):
            for start in (ibd2, ibd3):
                amat[natms + pos[i], start + var_of_edge[e]] = 1
                amat[natms + pos[j], start + var_of_edge[e]] = 1
            # The bond's order 1 takes one valence from each end
            lower[natms + pos[i]] -= 1
            lower[natms + pos[j]] -= 1
        upper[natms : 2 * natms] = lower[natms : 2 * natms]
        for i in range(natms):
            amat[natms + i, [irad1 + i, irad2 + i]] = 1
            amat[2 * natms + 1, [irad1 + i, irad2 + i]] = 1
        row, ks = 2 * natms + 2, np.arange(nbd)
        amat[row + ks, ibd3 + ks], amat[row + ks, ibd2 + ks] = 1, -1
        lower[row:] = -np.inf
        row += nbd
        # An sp atom in a small ring: both bonds of order >= 2, or either >= 3
        for k, i in enumerate(strained):
            ks = [var_of_edge[e] for e, edge in enumerate(edges) if i in edge]
            rows = amat[row + 3 * k : row + 3 * k + 3]
            rows[0, [ibd2 + kb for kb in ks]] = 1
            rows[1, ibd3 + ks[0]] = rows[2, ibd3 + ks[1]] = 1
            rows[:, istr + k] = -1
            upper[row + 3 * k] = 1

        return cls(
            natms=natms,
            states=states,
            pos=pos,
            bond_order=bond_order,
            cost=cost,
            amat=amat,
            lower=lower,
            upper=upper,
            var_upper=var_upper,
        )

    @property
    def _nbd(self) -> int:
        return len(self.bond_order)

    @property
    def _nkey(self) -> int:
        """Count the 0/1 variables that identify a structure (states, bond orders)."""
        return len(self.states) + 2 * self._nbd

    def solve(self, excluded: Sequence[IntArray] = ()) -> IntArray | None:
        """Solve for a lowest-cost structure, or `None` if there is none.

        Args:
            excluded: Solutions to exclude, each by a no-good cut over the
                variables that identify a structure.

        Raises:
            GeometryConversionError: If the solver fails for another reason.
        """
        nvar, nkey = len(self.cost), self._nkey
        constraints = [LinearConstraint(self.amat, self.lower, self.upper)]
        if excluded:
            on = np.array([sol[:nkey] == 1 for sol in excluded])
            cuts = np.zeros((len(excluded), nvar))
            cuts[:, :nkey] = np.where(on, -1, 1)
            constraints.append(LinearConstraint(cuts, 1 - on.sum(axis=1), np.inf))
        res = milp(
            self.cost,
            constraints=constraints,
            integrality=np.ones(nvar),
            bounds=Bounds(np.zeros(nvar), self.var_upper),
            options={"mip_rel_gap": 0},
        )
        if res.status == _MILP_INFEASIBLE:
            return None
        if res.x is None:
            msg = f"The Lewis structure solver failed: {res.message}"
            raise GeometryConversionError(msg)
        return np.rint(res.x).astype(np.int64)

    def decode(self, sol: IntArray) -> tuple[list[int], list[int], list[int]]:
        """Read the formal charge and radical electrons per atom and the bond orders."""
        nst, nbd, natms = len(self.states), self._nbd, self.natms
        charges = [0] * natms
        for k, state in enumerate(self.states):
            if sol[k]:
                charges[state.atom] = state.charge
        ibd2, ibd3, irad1 = nst, nst + nbd, nst + 2 * nbd
        rads = sol[irad1 : irad1 + natms] + sol[irad1 + natms : irad1 + 2 * natms]
        orders = 1 + sol[ibd2:ibd3] + sol[ibd3:irad1]
        var_of_edge = np.argsort(self.bond_order)
        return charges, rads[self.pos].tolist(), orders[var_of_edge].tolist()
