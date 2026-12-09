"""
One unit system for the whole tool: metric or imperial.
"""

# ---------------------------------------------------------------------------
# UNITS
#
#   The model works in SI. Every number the app or a chart shows goes
#   through this module, so a single switch changes all of them at once
#   and nobody has to convert lbf/in, mm or km/h in their head.
#
#   Each quantity is named by its metric display unit. IMPERIAL maps that
#   unit to its imperial unit, the factor from the metric display value and
#   how many decimals to show instead:
#
#       metric   imperial      metric display value * factor = imperial
#       mm       in            1 / 25.4
#       km/h     mph           0.6214
#       N/mm     lbf/in        5.710
#       ...
#
#   Units not in the table (g, deg, Hz, s, %, ratios) are the same in both.
#   So is m²: ClA and CdA are quoted in m² (or as plain "Cl", "Cd") by the
#   aero team in either system, never in ft².
#
#   Usage:
#       units.show(0.075, "mm")        -> "2.953 in"   (SI value in)
#       units.value(0.075, "mm")       -> 2.953
#       units.label("mm")              -> "in"
#       units.set_system("metric")
# ---------------------------------------------------------------------------

import math

SYSTEMS = ("imperial", "metric")
DEFAULT_SYSTEM = "imperial"

_state = {"system": DEFAULT_SYSTEM}


def system():
    return _state["system"]


def set_system(name):

    if name not in SYSTEMS:
        raise ValueError(f"unit system must be one of {SYSTEMS}, not {name!r}")

    _state["system"] = name


def is_imperial():
    return _state["system"] == "imperial"


# SI value * METRIC_SCALE = metric display value
METRIC_SCALE = {
    "mm": 1000.0,
    "m": 1.0,
    "kg": 1.0,
    "N": 1.0,
    "km/h": 3.6,
    "N/mm": 0.001,
    "Nm/deg": math.pi / 180,        # SI is N*m/rad
    "kg·m²": 1.0,
    "kg/m³": 1.0,
    "m²": 1.0,
    "m/s": 1.0,
    "N·s/m": 1.0,
    "dist": 1.0,                    # distance along the road (m / ft)
}

# Quantities whose metric label is not their name
METRIC_LABEL = {"dist": "m"}

# metric unit -> (imperial unit, factor, decimals from the metric decimals)
IMPERIAL = {
    "mm": ("in", 1 / 25.4, lambda d: d + 1),
    "m": ("in", 1 / 0.0254, lambda d: max(d - 2, 1)),
    "kg": ("lb", 2.2046226, lambda d: max(d - 1, 0)),
    "N": ("lbf", 0.22480894, lambda d: d),
    "km/h": ("mph", 0.62137119, lambda d: d),
    "N/mm": ("lbf/in", 5.7101471, lambda d: max(d - 1, 0)),
    "Nm/deg": ("lbf·ft/deg", 0.73756215, lambda d: d),
    "kg·m²": ("lb·ft²", 23.730360, lambda d: d),
    "kg/m³": ("lb/ft³", 0.062427961, lambda d: d + 2),
    "m/s": ("in/s", 1 / 0.0254, lambda d: max(d - 2, 1)),
    "N·s/m": ("lbf·s/in", 0.0057101471, lambda d: d + 2),
    "dist": ("ft", 1 / 0.3048, lambda d: max(d - 1, 0)),
}


def converts(metric_unit):
    """True if this unit is shown differently in imperial."""

    return metric_unit in IMPERIAL


def label(metric_unit):
    """The unit to show for a quantity named by its metric unit."""

    if is_imperial() and metric_unit in IMPERIAL:
        return IMPERIAL[metric_unit][0]

    return METRIC_LABEL.get(metric_unit, metric_unit)


def factor(metric_unit):
    """Current display value = metric display value * factor."""

    if is_imperial() and metric_unit in IMPERIAL:
        return IMPERIAL[metric_unit][1]

    return 1.0


def decimals(metric_unit, metric_decimals):

    if is_imperial() and metric_unit in IMPERIAL:
        return IMPERIAL[metric_unit][2](metric_decimals)

    return metric_decimals


def scale(metric_unit):
    """Current display value = SI value * scale (units in METRIC_SCALE only)."""

    return METRIC_SCALE[metric_unit] * factor(metric_unit)


def value(si_value, metric_unit):
    """SI value (or numpy array) in the current display unit."""

    return si_value * scale(metric_unit)


def show(si_value, metric_unit, metric_decimals=0, unit=True, sign=False):
    """SI value as text in the current system, e.g. '2.95 in' or '75 mm'."""

    number = value(si_value, metric_unit)
    places = decimals(metric_unit, metric_decimals)
    text = f"{number:+.{places}f}" if sign else f"{number:.{places}f}"

    return f"{text} {label(metric_unit)}" if unit else text


def nice_step(step):
    """Round a sweep step to 1, 2, 2.5 or 5 x 10^k."""

    if step <= 0 or not math.isfinite(step):
        return step

    power = 10 ** math.floor(math.log10(step))

    for mantissa in (1, 2, 2.5, 5, 10):
        if step <= mantissa * power * 1.2:
            return mantissa * power

    return 10 * power


def places_for(step):
    """Decimals needed to show multiples of a step."""

    for places in range(0, 7):
        if abs(round(step, places) - step) < 1e-9 * max(1.0, abs(step)):
            return places

    return 6
