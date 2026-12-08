"""Element data tests."""

from collections.abc import Callable

import pytest

from autogeom import ElementNotFoundError, element


@pytest.mark.parametrize(
    ("lookup", "key", "expected"),
    [
        (element.mass_number, "H", 1),
        (element.mass_number, 115, 287),
        (element.symbol, 115, "Mc"),
        (element.mass, "H", pytest.approx(1.008, abs=5e-4)),
        (element.mass, 115, pytest.approx(287.191, abs=5e-4)),
        (element.covalent_radius, "H", 0.32),
        (element.covalent_radius, 115, 1.62),
        (element.group, 115, 15),
        (element.period, 115, 7),
        (element.electronegativity, "O", 3.44),
        (element.electronegativity, "He", None),
        (element.is_metal, "Si", False),
        (element.is_metal, 26, True),
        (element.shell_capacity, 115, 32),
    ],
)
def test_element_lookups_give_tabulated_values(
    lookup: Callable[[str | int], object], key: str | int, expected: object
) -> None:
    """Lookups by symbol or atomic number give the tabulated values."""
    assert lookup(key) == expected


@pytest.mark.parametrize(
    ("lookup", "expected", "overridden"),
    [(element.valence, 1, 4), (element.bonding_capacity, 1, 6)],
)
def test_element_valence_override_replaces_the_default(
    lookup: Callable[..., int], expected: int, overridden: int
) -> None:
    """An override for a symbol replaces its tabulated valence or capacity."""
    assert lookup("H") == expected
    assert lookup("Mc", override={"Mc": overridden}) == overridden


@pytest.mark.parametrize("key", [999, "Xx"])
def test__from_key_not_found_raises(key: str | int) -> None:
    """Test that an unknown atomic number or symbol is rejected."""
    with pytest.raises(ElementNotFoundError):
        element.from_key(key)


def test__from_key_bad_type_raises() -> None:
    """Test that a non-int, non-str key is rejected."""
    with pytest.raises(TypeError, match="must be int or str"):
        element.from_key(1.5)  # ty: ignore[invalid-argument-type]
