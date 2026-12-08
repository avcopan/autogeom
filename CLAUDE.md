# CLAUDE.md

autogeom is a Python library for 3D molecular structures, centered on the Pydantic `Geometry` model (symbols, coordinates in Å, charge, and spin as the number of unpaired electrons).
Read `CONTRIBUTING.md` for the workflow and the design rules (functions at the package root, private modules, the import layers, where conversions live).
The user guide is in `user_guide/`, and `.claude/skills/` and `.claude/rules/` come from the copier template.

## Commands

- Run everything through Pixi (`pixi run <task>`, or `pixi run -e test python ...`).
  The dependencies are only installed in the Pixi environments, not in the system Python.
- `pixi run pre-commit` runs all checks. A single test: `pixi run -e test pytest tests/test_geom.py::test__center_of_mass`.

## Things that aren't obvious from the code

- The root holds `Geometry` and the everyday functions on it: users write `autogeom.center_of_mass(geo)`. Such a function goes in a private module (`_measure.py`, …) and must be added to `autogeom/__init__.py`. A topic with its own models, behind an extra, or specialist is a public submodule instead (`view`, `vib`, `rd`); see `CONTRIBUTING.md`.
- Docstring examples run as doctests and start with `import autogeom`, so they read as user code.
- `autogeom.rd` only handles RDKit `Mol` objects and never imports `Geometry`.
- RDKit (`autogeom[rd]`) and the viewers (`autogeom[view]`: py3Dmol, and xyzrender, which is only on PyPI) are optional extras, left out of the conda package (see `pixi.toml`).
  `import autogeom` must work without them: the root never imports `rd` or `view`, `_convert` and `_measure` import `rd` inside the functions that need it, and `rd` and `view` raise an `ImportError` naming the extra.
  `pixi run -e test-core test` runs the suite without them; tests that need one start with `pytest.importorskip`, and the root `conftest.py` skips the doctests of `rd`, `_convert`, and `view`.
- Units: geometries are in Å, while Hessians and gradients are atomic (Hartree/Bohr², Hartree/Bohr).
- autostorage's `GeometryRow` subclasses `Geometry`, so methods must keep working for subclasses (e.g. `relabel_atoms` uses `model_copy`).

## Style

Keep docstrings and comments short: one-line summaries where possible, without restating what a name or type hint already says.
