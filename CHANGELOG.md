# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]
### Added
- `rd.lewis_structures(symbols, bonds, *, charge=0, spin=0, coords=None, max_count=64)`: every lowest-cost Lewis structure of a connectivity, in no particular order, each a sanitized Mol that keeps its own Kekulé bond orders with RDKit's aromatic flags. Structures that differ only in the radical electronegativity tie-break are tied (vinoxy is both `CC=C[O]` and `C[CH]C=O`); the charge tie-break still counts. More than `max_count` structures raise the new `rd.LewisStructureLimitError` (a `GeometryConversionError`) rather than return a truncated list; `max_count=None` removes the limit.
- `inchi(geo, *, stereo=True, resonance=True)`: `resonance` (on by default) takes the smallest InChI over the lowest-cost Lewis structures, since a charged species' InChI can depend on the structure written (`[NH2+]=CN[O-]` and `NC=[NH+][O-]` differ even in the formula layer). `resonance=False` gives the one-structure InChI of before. `rd.inchi` and `smiles` are unchanged.

### Changed
- `rd.from_connectivity` (and so `rdkit_mol`, `smiles` and `inchi`) gives an sp atom (two double bonds or a triple) in a ring of up to 8 atoms a small cost, below every other penalty, so it only breaks ties: the phenyl radical `[c]1ccccc1` gets a Kekulé structure, never a cyclic allene, while cyclopentyne keeps its triple bond. The solver also runs with no MIP gap (HiGHS's default relative gap of 1e-4 was coarser than the electronegativity tie-breaks). Which of two tied structures comes out may differ from before.

## [0.0.9] - 2026-12-09
### Added
- `autogeom.sym`, behind the new `[sym]` extra (MolSym): `point_group` and `rotational_symmetry_number` (the external symmetry number sigma, 1 for an atom). The group is detected at a tolerance in Å (default `DEFAULT_TOL`, 0.005 Å), without symmetrizing first, so nearly symmetric optimized geometries get their full group. MolSym's failures are raised as the new `PointGroupError`.

## [0.0.8] - 2026-12-09
### Fixed
- `rd.from_connectivity` (and so `rdkit_mol`, `smiles` and `inchi`) broke ties between equal-cost resonance structures by the input atom order, so one species could get two Lewis structures, e.g. `[NH2+]=CN[O-]` and `N/C=[NH+]/[O-]`. The solver now works in canonical atom order. Which of two tied structures comes out may differ from before.

## [0.0.7] - 2026-12-08
### Added
- `autogeom.types`: shape-checked array fields, moved from ktdata. `Annotated[FloatArray, Shape(N, 3)]` converts input to float64, serializes to nested lists, and checks the shape; named dims (a `TypeVar` or a string) agree within an array and, in a `Shaped` model, across its fields; `Len(N)` ties a sequence's length to them. Also `IntArray`, `ShapeError`, and `Dim`.
- `autogeom.types.Units`: a field's unit, e.g. `Annotated[FloatArray, Shape(N, 3), Units("angstrom")]` or `Annotated[float, Units("hartree")]`. A `pint` quantity is converted to it (one with other dimensions raises), and a plain value is taken to be in it already. It composes with `Shape` in either order.
- A `test-core` Pixi environment and CI job that test the core without the extras.

### Changed
- **Breaking:** RDKit and the viewers are optional extras. `autogeom[rd]` adds RDKit, for `autogeom.rd` and the conversions (`from_smiles`, `from_inchi`, `smiles`, `inchi`, `rdkit_mol`, `from_rdkit_mol`) and `adjacency_matrix(..., enforce_valence=True)`. `autogeom[view]` adds py3Dmol and xyzrender, for `view`, `View`, `render_svg`, and `render_gif`. A plain install needs only NumPy, SciPy, Pydantic, pint, and pyparsing, and `import autogeom` works without the extras; a function that needs a missing one raises an `ImportError` naming it. The conda package is the core only.
- `VibrationalAnalysis` checks that its arrays agree in the number of modes and atoms, and `PESPoint` that its Hessian is square and its gradient has shape ``(N, 3)``, through `autogeom.types`.
- `Geometry` is a `Shaped` model: `symbols` (`Len(N)`) and `coordinates` (`Shape(N, 3)`, `Units("angstrom")`) share the dim `N`. A mismatch raises a `ShapeError` ("Dimension 'N' is 3 in 'symbols' but 2 in 'coordinates'") instead of the old "does not match" message.
- Under `validate_assignment`, a `Shaped` model keeps its old value when an assignment fails a dim check.
- The minimum Pydantic version is 2.11.
- **Breaking:** the public layout is a core root plus topic submodules. The root keeps `Geometry` and the everyday functions on it (xyz I/O, measurements, transforms, the SMILES and InChI conversions, `rotor_kind`). The viewers move to the public submodule `autogeom.view` (`View`, `view`, `render_svg`, `render_gif`), and vibrational analysis to `autogeom.vib` (`PESPoint`, `VibrationalAnalysis`, `vibrational_analysis`, `stationary_point_order`); they are no longer at the root. The root no longer imports `autogeom.rd`: write `from autogeom import rd`.

### Removed
- **Breaking:** `autogeom.types.FloatArrayField` and `autogeom.types.CoordinatesField`. Use `Annotated[FloatArray, Shape(...)]`, with `Units(...)` for a field in a unit.

## [0.0.6] - 2026-11-30
### Fixed
- `smiles` returned an empty string for a species made only of hydrogen (H, H+, H2, …); it now keeps those hydrogens, e.g. `[H][H]`. Other SMILES are unchanged.

## [0.0.5] - 2026-11-24
### Fixed
- `rd.from_connectivity` put a needed `+` on carbon as a sextet carbocation instead of on N or O as an onium with a full octet, e.g. the Criegee intermediate `CC=[O+][O-]` came out as `C[CH+]O[O-]`; atom states with an incomplete octet now cost extra.

## [0.0.4] - 2026-11-20
### Added
- `place(geo, ref, keys, distance, *, direction=None)`, which moves `geo` rigidly so that its atom `j` is `distance` (Å or a `pint` quantity) from atom `i` of `ref`, with the rest of `geo` turned away, e.g. to build a complex with `join([ref, place(...)])`. By default it approaches along the normal to `ref`'s best-fit plane, on atom `i`'s side, or along the axis of a linear `ref`; it raises a `ValueError` when no direction can be chosen.

## [0.0.3] - 2026-11-17
### Added
- `RotorKind` and `rotor_kind`, which classify a geometry as an atom, a linear molecule, or a nonlinear one.
- Vibrational analysis: `PESPoint`, `VibrationalAnalysis`, `vibrational_analysis`, and `stationary_point_order`.

## [0.0.2] - 2026-11-12
### Added
- `stereo: bool = True` flag to `autogeom.inchi` for toggling stereo on/off

## [0.0.1] - 2026-11-10

autogeom continues the `Geometry` part of [automol](https://github.com/avcopan/automol) 0.0.31 under a new name, which no longer clashes with the `automol` module of the older AutoMech codes.
The changes below are relative to automol 0.0.31.

### Added
- `inchi`, `smiles`, and `formula` (Hill order), which generate strings from a `Geometry`, and `from_inchi` and `from_smiles`, which embed a `Geometry` from one. They replace `rdkit_inchi.identity_fn`, `rdkit_smiles.identity_fn`, `hill_formula.identity_fn`, and the `geometry_fn`s.
- `ElementNotFoundError`, `GeometryConversionError`, `XYZFormatError`, and `ureg` are exported from the package root.

### Changed
- **Breaking:** the package is imported as `autogeom`.
- **Breaking:** everything in `automol.geom` is exported from the package root, and the `geom` module is gone: `automol.geom.center_of_mass(geo)` is now `autogeom.center_of_mass(geo)`.
- **Breaking:** `automol.rd.mol` is now `autogeom.rd`, e.g. `rd.mol.from_smiles` is `rd.from_smiles`.
- **Breaking:** `automol.utils.element`, `automol.utils.types`, and `automol.utils.exc` are now `autogeom.element`, `autogeom.types`, and `autogeom.exc`.

### Removed
- The identity framework (`Algorithm`, `AlgorithmRegistry`, `IdentityKind`, and the `rdkit_inchi`, `rdkit_smiles`, and `hill_formula` algorithms), which moves to [autostorage](https://github.com/avcopan/autostorage).
