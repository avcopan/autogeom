"""Skip the doctests of modules whose optional extras aren't installed."""

from importlib.util import find_spec

collect_ignore = []
if find_spec("rdkit") is None:  # autogeom[rd]
    collect_ignore += ["src/autogeom/rd.py", "src/autogeom/_convert.py"]
if find_spec("py3Dmol") is None:  # autogeom[view]
    collect_ignore += ["src/autogeom/view.py"]
if find_spec("molsym") is None:  # autogeom[sym]
    collect_ignore += ["src/autogeom/sym.py"]
