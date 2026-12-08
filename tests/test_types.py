"""Array fields, shape matching, and named dims shared across a model's fields."""

from typing import Annotated, TypeVar

import numpy as np
import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from autogeom import ureg
from autogeom.types import Dim, FloatArray, Shape, Shaped, ShapeError, Units

N = TypeVar("N", bound=int)


class _Model(BaseModel, frozen=True):
    a: Annotated[FloatArray, Shape(N, 3)]
    b: Annotated[FloatArray, Shape(N, 3)] | None = None
    c: Annotated[FloatArray | None, Shape("n", "n")] = None


class _ShapedModel(Shaped, _Model, frozen=True):
    pass


@pytest.mark.parametrize(
    ("dims", "shape", "sizes"),
    [
        ((N, 3), (4, 3), {"N": 4}),
        (("n", "n"), (6, 6), {"n": 6}),
        ((..., 3), (2, 5, 3), {}),
        ((...,), (), {}),
    ],
)
def test_shape_match_gives_named_dim_sizes(
    dims: tuple[Dim, ...], shape: tuple[int, ...], sizes: dict[str, int]
) -> None:
    """A matching shape gives the size of each named dim (a TypeVar by its name)."""
    assert Shape(*dims).match(shape) == sizes


@pytest.mark.parametrize(
    ("dims", "shape"),
    [((N, 3), (4, 2)), ((N, 3), (4,)), (("n", "n"), (6, 5)), ((..., 3, 3), (3,))],
)
def test_shape_match_rejects_a_mismatch(
    dims: tuple[Dim, ...], shape: tuple[int, ...]
) -> None:
    """A wrong size, wrong number of dims, or disagreeing repeated name raises."""
    with pytest.raises(ShapeError):
        Shape(*dims).match(shape)


def test_array_field_rejects_a_bad_shape() -> None:
    """A field checks its shape on its own, without `Shaped`."""
    with pytest.raises(ValidationError):
        _Model(a=np.zeros((3, 2)))


def test_shaped_rejects_a_named_dim_that_differs_between_fields() -> None:
    """``N`` is 2 in ``a`` but 3 in ``b``."""
    _Model(a=np.zeros((2, 3)), b=np.zeros((3, 3)))  # without Shaped, each field alone
    with pytest.raises(ValidationError):
        _ShapedModel(a=np.zeros((2, 3)), b=np.zeros((3, 3)))


class _UnitsModel(BaseModel):
    after: Annotated[FloatArray, Shape(N, 3), Units("angstrom")]
    before: Annotated[FloatArray, Units("angstrom"), Shape(N, 3)]
    energy: Annotated[float, Units("hartree")] = 0.0


def test_units_converts_quantities_in_either_order_with_shape() -> None:
    """A quantity is converted and still shape-checked, whichever marker is first."""
    bohr = ureg.Quantity(np.eye(3)[:1], "bohr")
    inputs = {"after": bohr, "before": bohr}
    model = _UnitsModel.model_validate({**inputs, "energy": ureg.Quantity(1, "eV")})
    assert model.after[0, 0] == model.before[0, 0] == pytest.approx(0.529177, 1e-5)
    assert model.energy == pytest.approx(0.0367493, 1e-5)
    assert model.model_dump()["after"] == model.after.tolist()
    for field in inputs:
        with pytest.raises(ValidationError, match="length units"):
            _UnitsModel.model_validate({**inputs, field: ureg.Quantity(1, "s")})
        with pytest.raises(ValidationError, match="Expected Shape"):
            _UnitsModel.model_validate({**inputs, field: np.zeros((1, 2))})


def test_shaped_keeps_the_old_value_after_a_failed_assignment() -> None:
    """Under ``validate_assignment``, a dim mismatch leaves the model unchanged."""

    class Model(Shaped):
        model_config = ConfigDict(validate_assignment=True)
        a: Annotated[FloatArray, Shape(N, 3)]
        b: Annotated[FloatArray, Shape(N, 3)]

    model = Model(a=np.zeros((2, 3)), b=np.zeros((2, 3)))
    with pytest.raises(ValidationError, match="Dimension 'N'"):
        model.a = np.zeros((3, 3))
    assert model.a.shape == (2, 3)
