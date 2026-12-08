"""Array fields, shape matching, and named dims shared across a model's fields."""

from typing import Annotated, TypeVar

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from autogeom.types import Dim, FloatArray, Shape, Shaped, ShapeError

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
