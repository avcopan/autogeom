"""NumPy array types and shape checks for pydantic models.

``Annotated[FloatArray, Shape(N, 3)]`` converts input to float64, serializes to
nested lists and checks the shape. Named dims agree within an array and, in a
`Shaped` model, across its fields; `Len` ties a sequence's length to them.
``Units("angstrom")`` converts a `pint` quantity to its unit.

Examples:
    >>> from typing import Annotated, TypeVar
    >>> N = TypeVar("N", bound=int)
    >>> class Molecule(Shaped):
    ...     symbols: Annotated[list[str], Len(N)]
    ...     coordinates: Annotated[FloatArray, Shape(N, 3), Units("angstrom")]
    >>> Molecule(symbols=["H", "H"], coordinates=[[0, 0, 0], [0, 0, 0.74]])
    Molecule(symbols=['H', 'H'], coordinates=array([[0.  , 0.  , 0.  ],
           [0.  , 0.  , 0.74]]))
"""

from types import EllipsisType, NoneType, UnionType
from typing import Annotated, Any, Self, TypeVar, Union, get_args, get_origin

import numpy as np
import pint
from numpy import typing as npt
from pydantic import (
    BaseModel,
    GetCoreSchemaHandler,
    PydanticSchemaGenerationError,
    ValidationError,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_core import CoreSchema, core_schema

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

type Dim = int | str | TypeVar | EllipsisType | None


class Shape:
    """Array shape.

    An int is an exact length, None any length, a TypeVar or str a named length,
    and ``...`` any number of dimensions (at most once, anywhere).
    ``Shape(...)`` is any shape.

    As pydantic metadata on ``npt.NDArray[X]``, it converts input to X, serializes
    to nested lists and checks the shape. On any other type, it checks the shape of
    the validated value (``len`` for a sequence).
    """

    def __init__(self, *dims: Dim) -> None:
        """Initialize."""
        if dims.count(...) > 1:
            msg = "Shape takes at most one `...`"
            raise TypeError(msg)
        self.dims = tuple(d.__name__ if isinstance(d, TypeVar) else d for d in dims)

    def match(self, shape: tuple[int, ...]) -> dict[str, int]:
        """Match to another shape, returning the sizes of the named dims.

        Raises:
            ShapeError: If ``shape`` doesn't match.
        """
        dims = self.dims
        if ... in dims:
            i = dims.index(...)
            head, tail = dims[:i], dims[i + 1 :]
            ok = len(shape) >= len(head) + len(tail)
            shape_head = shape[: len(head)]
            shape_tail = shape[len(shape) - len(tail) :]
            pairs = zip(head + tail, shape_head + shape_tail, strict=True)
        else:
            ok = len(shape) == len(dims)
            pairs = zip(dims, shape, strict=True)

        named: dict[str, int] = {}
        ok = ok and all(
            dim is None
            or (
                named.setdefault(dim, size) == size
                if isinstance(dim, str)
                else dim == size
            )
            for dim, size in pairs
        )
        if not ok:
            msg = f"Expected {self!r} but got shape {shape}."
            raise ShapeError(msg)
        return named

    def __repr__(self) -> str:
        """Represent as a string."""
        return (
            f"{type(self).__name__}("
            + ", ".join("..." if d is ... else repr(d) for d in self.dims)
            + ")"
        )

    def __get_pydantic_core_schema__(
        self,
        source: Any,  # noqa: ANN401
        handler: GetCoreSchemaHandler,
    ) -> CoreSchema:
        """Build the pydantic schema for the annotated type."""
        if (dtype := _array_dtype(source)) is not None:
            return _tagged_after(self._check, _array_schema(source, handler, dtype))
        args = get_args(source)
        if get_origin(source) in (Union, UnionType) and NoneType in args:
            members = [a for a in args if a is not NoneType]
            if len(members) == 1 and (dtype := _array_dtype(members[0])) is not None:
                array = _tagged_after(self._check, _new_array_schema(dtype))
                return core_schema.nullable_schema(array)
        return core_schema.no_info_after_validator_function(
            self._check, handler(source)
        )

    def _check(self, value: object) -> Any:  # noqa: ANN401
        """Check a validated value's shape; return it unchanged."""
        if (shape := _shape_of(value)) is not None:
            self.match(shape)
        return value


class Len(Shape):
    """Length of a sequence: an int, or a name shared with `Shape` dims.

    For example, ``symbols: Annotated[list[str], Len(N)]``. For fixed bounds, put
    annotated-types' ``MinLen``/``MaxLen`` beside it.
    """

    def __init__(self, dim: int | str | TypeVar) -> None:
        """Initialize."""
        super().__init__(dim)


class Units:
    """Unit of a field: a `pint` quantity is converted to it, a plain value kept.

    Plain values are taken to be in the unit already. Works on arrays, beside
    `Shape` in either order (``Annotated[FloatArray, Shape(N, 3), Units("bohr")]``),
    and on scalars (``Annotated[float, Units("hartree")]``).
    """

    def __init__(self, unit: str) -> None:
        """Initialize, checking that pint knows the unit."""
        dims = str(pint.get_application_registry().Quantity(1, unit).dimensionality)
        if dims.count("[") == 1 and dims.startswith("[") and dims.endswith("]"):
            dims = dims[1:-1]  # "[length]" -> "length"
        self.unit = unit
        self._dims = dims

    def __repr__(self) -> str:
        """Represent as a string."""
        return f"{type(self).__name__}({self.unit!r})"

    def __get_pydantic_core_schema__(
        self,
        source: Any,  # noqa: ANN401
        handler: GetCoreSchemaHandler,
    ) -> CoreSchema:
        """Convert quantities before the rest of the field's validation."""
        if (dtype := _array_dtype(source)) is not None:
            inner = _array_schema(source, handler, dtype)
            return core_schema.no_info_before_validator_function(
                self._convert, inner, metadata={_ARRAY: True}
            )
        return core_schema.no_info_before_validator_function(
            self._convert, handler(source)
        )

    def _convert(self, obj: object) -> object:
        """Convert a quantity to the unit; return anything else unchanged."""
        if not isinstance(obj, pint.Quantity):
            return obj
        try:
            return obj.m_as(self.unit)
        except pint.DimensionalityError as err:
            msg = f"Expected {self._dims} units but got {obj.units:~}."
            raise ValueError(msg) from err


class Shaped(BaseModel):
    """Model whose named dims must agree across its fields.

    Names are scoped to one model: a nested `Shaped` model checks its own.
    Combine with other feature bases: ``class X(Shaped, Other, frozen=True)``.
    Under ``validate_assignment``, a failed assignment leaves the old value.
    """

    def __setattr__(self, name: str, value: Any) -> None:  # noqa: ANN401
        """Set an attribute, restoring the old value if validation fails."""
        old = self.__dict__.get(name, _UNSET)
        try:
            super().__setattr__(name, value)
        except ValidationError:
            # The dims are checked after the value is set, so put the old one back
            if old is not _UNSET:
                self.__dict__[name] = old
            raise

    @model_validator(mode="after")
    def _check_shared_dims(self) -> Self:
        sizes: dict[str, tuple[int, str]] = {}
        for name, field in type(self).model_fields.items():
            if (value_shape := _shape_of(getattr(self, name))) is None:
                continue
            for shape in _shapes(field):
                for dim, size in shape.match(value_shape).items():
                    first_size, first_name = sizes.setdefault(dim, (size, name))
                    if size != first_size:
                        msg = (
                            f"Dimension {dim!r} is {first_size} in {first_name!r} "
                            f"but {size} in {name!r}."
                        )
                        raise ShapeError(msg)
        return self


class ShapeError(ValueError):
    """A value's shape doesn't match its `Shape`, or named dims disagree."""


def _shape_of(value: object) -> tuple[int, ...] | None:
    """An array's shape, ``(len,)`` for another sized value, or None (also for str)."""
    if isinstance(value, np.ndarray):
        return value.shape
    if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
        return (len(value),)  # ty: ignore[invalid-argument-type]
    return None


_ARRAY = "autogeom.types.array"
"""Metadata key that marks the schema of an array field built by these markers."""

_UNSET = object()


def _new_array_schema(dtype: np.dtype) -> CoreSchema:
    """Convert to ``dtype`` and serialize to nested lists."""

    def validate(obj: object) -> np.ndarray:
        return np.asarray(obj, dtype=dtype)

    return core_schema.no_info_plain_validator_function(
        validate,
        json_schema_input_schema=core_schema.any_schema(),
        serialization=core_schema.plain_serializer_function_ser_schema(
            np.ndarray.tolist, return_schema=core_schema.list_schema()
        ),
        metadata={_ARRAY: True},
    )


def _array_schema(
    source: Any,  # noqa: ANN401
    handler: GetCoreSchemaHandler,
    dtype: np.dtype,
) -> CoreSchema:
    """The array schema the markers before this one built, or a new one.

    So that `Shape` and `Units` compose in either order on the same array.
    """
    try:
        inner = handler(source)
    except PydanticSchemaGenerationError:  # no marker before this one
        return _new_array_schema(dtype)
    # Under `arbitrary_types_allowed`, pydantic gives an isinstance check instead
    if (inner.get("metadata") or {}).get(_ARRAY):
        return inner
    return _new_array_schema(dtype)


def _tagged_after(func: Any, schema: CoreSchema) -> CoreSchema:  # noqa: ANN401
    """Run ``func`` after ``schema``, keeping the array mark."""
    return core_schema.no_info_after_validator_function(
        func, schema, metadata={_ARRAY: True}
    )


def _array_dtype(tp: object) -> np.dtype | None:
    """The dtype of an ndarray type, or `None` if it is not an ndarray."""
    origin = get_origin(tp)
    args = get_args(tp)
    if origin is npt.NDArray:  # NDArray[dtype]
        return np.dtype(args[0])
    if origin is np.ndarray:  # ndarray[shape, dtype]
        return np.dtype(get_args(args[1])[0])
    return None


def _shapes(field: FieldInfo) -> list[Shape]:
    """The `Shape`s on a field: in its metadata, or on a member of its union.

    The union form is ``Annotated[X, Shape(...)] | None``. Other generic arguments
    are not searched: a `Shape` on the items of ``list[Annotated[X, Shape(...)]]``
    checks each item alone.
    """
    found = [m for m in field.metadata if isinstance(m, Shape)]
    stack = [field.annotation]
    while stack:
        tp = stack.pop()
        if get_origin(tp) is Annotated:
            found += [m for m in get_args(tp)[1:] if isinstance(m, Shape)]
        elif get_origin(tp) in (Union, UnionType):
            stack += get_args(tp)
    return found
