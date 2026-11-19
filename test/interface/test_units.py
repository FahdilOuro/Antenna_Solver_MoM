"""Display units (interface/core/units.py)."""

import pytest

from interface.core.units import LENGTH_UNITS, format_length, format_number


@pytest.mark.parametrize("value, expected", [
    (1000.0, "1000"),        # the "g" format gave "1e+03"
    (12345.0, "12300"),      # 3 significant digits, still no exponent
    (500.0, "500"),
    (12.345, "12.3"),
    (1.0, "1.00"),
    (0.9996, "1.00"),        # rounding adds a digit before the point
    (999.6, "1000"),
    (0.012345, "0.0123"),
    (-0.02, "-0.0200"),
    (0.0, "0"),
    (-0.0, "0"),
    (float("nan"), "nan"),
    (float("inf"), "inf"),
])
def test_format_number(value, expected):
    assert format_number(value) == expected


def test_format_number_digits():
    assert format_number(3.14159, digits=5) == "3.1416"
    assert format_number(3.14159, digits=1) == "3"
    with pytest.raises(ValueError):
        format_number(1.0, digits=0)


@pytest.mark.parametrize("value_m, unit, expected", [
    (1.0, "mm", "1000 mm"),
    (1.0, "m", "1.00 m"),
    (1.0, "cm", "100 cm"),
    (0.5, "mm", "500 mm"),
    (0.0123, "m", "0.0123 m"),
    (12.5e-6, "µm", "12.5 µm"),
    (0.25, "cm", "25.0 cm"),
])
def test_format_length(value_m, unit, expected):
    assert format_length(value_m, unit) == expected


def test_every_unit_is_usable():
    for unit in LENGTH_UNITS:
        assert format_length(1.0, unit).endswith(f" {unit}")


def test_unknown_unit():
    with pytest.raises(ValueError, match="Unknown length unit 'in'"):
        format_length(1.0, "in")
