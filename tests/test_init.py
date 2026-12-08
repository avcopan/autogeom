"""Package import tests: the core works without the optional extras."""

import subprocess
import sys

CODE = """
import sys
sys.modules["rdkit"] = None  # as if neither extra were installed
sys.modules["py3Dmol"] = None
import autogeom

geo = autogeom.Geometry(
    symbols=["H", "H"], coordinates=[[0, 0, 0], [0, 0, 0.74]], charge=0, spin=0
)
assert autogeom.formula(geo) == "H2"
autogeom.adjacency_matrix(geo)
for name, extra in [("from_smiles", "rd"), ("rd", "rd"), ("view", "view")]:
    try:
        func = getattr(autogeom, name)
        if callable(func):
            func("O")
    except ImportError as err:
        assert f"autogeom[{extra}]" in str(err), err
    else:
        raise AssertionError(name)
"""


def test_import_works_without_the_extras() -> None:
    """Without RDKit and py3Dmol, the core works and the rest names its extra."""
    subprocess.run([sys.executable, "-c", CODE], check=True)  # noqa: S603
