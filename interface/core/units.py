"""Display units.

The project and the solver work in SI (interface/README.md, "Units"): values
are stored and computed in metres. Units only matter when a value is *shown*,
so conversion happens here, at display time, and nowhere else.

To support another unit, add it to LENGTH_UNITS; nothing else changes.
"""

import math

# Size of one unit, in metres.
LENGTH_UNITS = {
    "m": 1.0,
    "cm": 1e-2,
    "mm": 1e-3,
    "µm": 1e-6,
}


def format_number(value: float, digits: int = 3) -> str:
    """`value` with `digits` significant digits, never in scientific notation.

    1000.0 -> "1000" (the "g" format would give "1e+03"), 12.345 -> "12.3",
    0.012345 -> "0.0123", 0.9996 -> "1.00".
    """
    if digits < 1:
        raise ValueError(f"digits must be >= 1, got {digits}")
    if value == 0:
        return "0"  # also for -0.0
    if not math.isfinite(value):
        return f"{value:g}"  # "nan", "inf", "-inf"
    # Round first, so that 0.9996 counts as 1.00 (one more digit before the point).
    rounded = float(f"{value:.{digits - 1}e}")
    decimals = max(0, digits - 1 - math.floor(math.log10(abs(rounded))))
    return f"{rounded:.{decimals}f}"


def _unit_size(unit: str) -> float:
    try:
        return LENGTH_UNITS[unit]
    except KeyError:
        raise ValueError(
            f"Unknown length unit {unit!r}; known: {', '.join(LENGTH_UNITS)}") from None


def format_length(value_m: float, unit: str = "mm", digits: int = 3) -> str:
    """A length given in metres, shown in `unit` (a key of LENGTH_UNITS)."""
    return f"{format_number(value_m / _unit_size(unit), digits)} {unit}"


def units_per_metre(unit: str) -> float:
    """How many `unit` make one metre: 1000 for "mm".

    Conversions divide or multiply by this whole number rather than by the
    size of the unit, because 1e-3 is not exact in binary: 12.5 * 1e-3 is
    0.012500000000000001, while 12.5 / 1000 is the float nearest to 0.0125.
    """
    return float(round(1.0 / _unit_size(unit)))


def to_metres(value: float, unit: str) -> float:
    """A length typed in `unit`, converted to metres (for storage)."""
    return value / units_per_metre(unit)


def from_metres(value_m: float, unit: str) -> float:
    """A length in metres, converted to `unit` (for an input field)."""
    return value_m * units_per_metre(unit)


# Frequency prefixes, largest first: the first one for which the value is >= 1 is used.
_FREQUENCY_UNITS = (("THz", 1e12), ("GHz", 1e9), ("MHz", 1e6), ("kHz", 1e3), ("Hz", 1.0))


def format_frequency(value_hz: float, digits: int = 4) -> str:
    """A frequency in Hz with the prefix that suits it: 75e6 -> "75.00 MHz"."""
    for unit, size in _FREQUENCY_UNITS:
        if abs(value_hz) >= size:
            return f"{format_number(value_hz / size, digits)} {unit}"
    return f"{format_number(value_hz, digits)} Hz"


def format_complex(value: complex, unit: str = "", digits: int = 4) -> str:
    """A complex value in the engineering form "73.13 + j42.52 Ω"."""
    re, im = value.real, value.imag
    if not (math.isfinite(re) and math.isfinite(im)):
        text = "∞" if math.isinf(re) or math.isinf(im) else "nan"
    else:
        sign = "-" if im < 0 else "+"
        text = f"{format_number(re, digits)} {sign} j{format_number(abs(im), digits)}"
    return f"{text} {unit}" if unit else text
