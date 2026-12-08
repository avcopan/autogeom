"""Molecular geometries: the `Geometry` model and the functions that operate on it."""

__version__ = "0.0.6"

import importlib
from typing import TYPE_CHECKING

from . import element, types
from ._convert import (
    formula,
    from_inchi,
    from_rdkit_mol,
    from_smiles,
    inchi,
    rdkit_mol,
    smiles,
)
from ._geometry import (
    Geometry,
    RotorKind,
    from_xyz_block,
    from_xyz_file,
    join,
    remove_atoms,
    rotor_kind,
    select_atoms,
    xyz_block,
    xyz_file,
)
from ._measure import (
    adjacency_matrix,
    angle,
    angles,
    bonds,
    center_of_mass,
    dihedral,
    dihedrals,
    distance,
    distance_keys,
    distance_matrix,
    inertia_tensor,
    inertial_frame_rotation,
    principal_axes,
)
from ._trajectory import (
    from_xyz_trajectory_block,
    from_xyz_trajectory_file,
    xyz_trajectory_block,
    xyz_trajectory_comments,
    xyz_trajectory_file,
)
from ._transform import (
    alignment_rotation,
    axis_alignment_rotation,
    center,
    place,
    reflect,
    rotate,
    translate,
    twist,
    twist_angle,
)
from ._vib import (
    PESPoint,
    VibrationalAnalysis,
    stationary_point_order,
    vibrational_analysis,
)
from .exc import ElementNotFoundError, GeometryConversionError, XYZFormatError
from .units import ureg

if TYPE_CHECKING:
    from . import rd
    from ._view import View, render_gif, render_svg, view

# Loaded on first use, since they need the optional extras: `rd` needs RDKit
# (`autogeom[rd]`), and the viewers need py3Dmol (`autogeom[view]`)
_LAZY = {
    "rd": ("autogeom.rd", None),
    "View": ("autogeom._view", "View"),
    "render_gif": ("autogeom._view", "render_gif"),
    "render_svg": ("autogeom._view", "render_svg"),
    "view": ("autogeom._view", "view"),
}


def __getattr__(name: str) -> object:
    """Import `rd` and the viewers on first use."""
    if name not in _LAZY:
        msg = f"module 'autogeom' has no attribute {name!r}"
        raise AttributeError(msg)
    module_name, attr = _LAZY[name]
    module = importlib.import_module(module_name)
    return module if attr is None else getattr(module, attr)


__all__ = [
    "ElementNotFoundError",
    "Geometry",
    "GeometryConversionError",
    "PESPoint",
    "RotorKind",
    "VibrationalAnalysis",
    "View",
    "XYZFormatError",
    "adjacency_matrix",
    "alignment_rotation",
    "angle",
    "angles",
    "axis_alignment_rotation",
    "bonds",
    "center",
    "center_of_mass",
    "dihedral",
    "dihedrals",
    "distance",
    "distance_keys",
    "distance_matrix",
    "element",
    "formula",
    "from_inchi",
    "from_rdkit_mol",
    "from_smiles",
    "from_xyz_block",
    "from_xyz_file",
    "from_xyz_trajectory_block",
    "from_xyz_trajectory_file",
    "inchi",
    "inertia_tensor",
    "inertial_frame_rotation",
    "join",
    "place",
    "principal_axes",
    "rd",
    "rdkit_mol",
    "reflect",
    "remove_atoms",
    "render_gif",
    "render_svg",
    "rotate",
    "rotor_kind",
    "select_atoms",
    "smiles",
    "stationary_point_order",
    "translate",
    "twist",
    "twist_angle",
    "types",
    "ureg",
    "vibrational_analysis",
    "view",
    "xyz_block",
    "xyz_file",
    "xyz_trajectory_block",
    "xyz_trajectory_comments",
    "xyz_trajectory_file",
]
