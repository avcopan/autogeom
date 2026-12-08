"""Package import tests: the core works without the optional extras."""

import subprocess
import sys

CODE = """
import importlib
import sys
sys.modules["rdkit"] = None  # as if neither extra were installed
sys.modules["py3Dmol"] = None
import autogeom
assert "xyzrender" not in sys.modules  # only on PyPI, so imported lazily

geo = autogeom.Geometry(
    symbols=["H", "H"], coordinates=[[0, 0, 0], [0, 0, 0.74]], charge=0, spin=0
)
assert autogeom.formula(geo) == "H2"
autogeom.adjacency_matrix(geo)
for module, extra in [("autogeom.rd", "rd"), ("autogeom.view", "view")]:
    try:
        importlib.import_module(module)
    except ImportError as err:
        assert f"autogeom[{extra}]" in str(err), err
    else:
        raise AssertionError(module)
try:
    autogeom.from_smiles("O")
except ImportError as err:
    assert "autogeom[rd]" in str(err), err
else:
    raise AssertionError("from_smiles")
"""


def test_import_works_without_the_extras() -> None:
    """Without RDKit and py3Dmol, the core works and the rest names its extra."""
    subprocess.run([sys.executable, "-c", CODE], check=True)  # noqa: S603
