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


def format_length(value_m: float, unit: str = "mm", digits: int = 3) -> str:
    """A length given in metres, shown in `unit` (a key of LENGTH_UNITS)."""
    try:
        size = LENGTH_UNITS[unit]
    except KeyError:
        raise ValueError(
            f"Unknown length unit {unit!r}; known: {', '.join(LENGTH_UNITS)}") from None
    return f"{format_number(value_m / size, digits)} {unit}"
