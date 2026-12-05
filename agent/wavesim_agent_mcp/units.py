"""Case-sensitive unit whitelist and dimension algebra.

The table mirrors ``wavesim_workbench/api_common.py`` (``UNITS`` / ``STORAGE_UNIT``)
in the workbench exactly, so a value the harness writes is read back the same
way by FreeCAD. Units are case-sensitive on purpose: ``MHz`` is megahertz and
``mHz`` millihertz.

Dimensions are tracked as exponent vectors over the SI base dimensions
``m`` (length), ``s`` (time), ``kg`` (mass), ``A`` (current) plus ``angle``
(kept separate so ``deg``/``rad`` never silently mix with plain numbers).
A vector is a ``dict`` with only non-zero exponents; dimensionless is ``{}``.
Angles are "SI" in **degrees** (FreeCAD's angle unit): ``rad`` converts to deg.
"""

from __future__ import annotations

import difflib
import math

#: unit -> (dimension name, factor to SI). Same table as the workbench.
UNITS: dict[str, tuple[str, float]] = {
    "m": ("length", 1.0), "mm": ("length", 1e-3), "um": ("length", 1e-6),
    "nm": ("length", 1e-9), "cm": ("length", 1e-2),
    "Hz": ("frequency", 1.0), "kHz": ("frequency", 1e3),
    "MHz": ("frequency", 1e6), "GHz": ("frequency", 1e9),
    "THz": ("frequency", 1e12), "mHz": ("frequency", 1e-3),
    "s": ("time", 1.0), "ms": ("time", 1e-3), "us": ("time", 1e-6),
    "ns": ("time", 1e-9), "ps": ("time", 1e-12), "fs": ("time", 1e-15),
    "S/m": ("conductivity", 1.0),
    "ohm": ("resistance", 1.0), "kohm": ("resistance", 1e3),
    "Mohm": ("resistance", 1e6), "mohm": ("resistance", 1e-3),
    "F": ("capacitance", 1.0), "mF": ("capacitance", 1e-3),
    "uF": ("capacitance", 1e-6), "nF": ("capacitance", 1e-9),
    "pF": ("capacitance", 1e-12), "fF": ("capacitance", 1e-15),
    "H": ("inductance", 1.0), "mH": ("inductance", 1e-3),
    "uH": ("inductance", 1e-6), "nH": ("inductance", 1e-9),
    "pH": ("inductance", 1e-12),
    "V": ("voltage", 1.0), "mV": ("voltage", 1e-3), "kV": ("voltage", 1e3),
    "A": ("current", 1.0), "mA": ("current", 1e-3), "uA": ("current", 1e-6),
    "deg": ("angle", 1.0), "rad": ("angle", 180.0 / math.pi),
    "-": ("dimensionless", 1.0),
}

#: Unit each dimension is stored in (FreeCAD properties, ``Params`` sheet).
STORAGE_UNIT: dict[str, str] = {
    "length": "mm", "frequency": "Hz", "time": "s", "conductivity": "S/m",
    "resistance": "ohm", "capacitance": "F", "inductance": "H",
    "voltage": "V", "current": "A", "angle": "deg", "dimensionless": "-",
}

#: Named dimension -> exponent vector over (m, s, kg, A, angle).
DIMENSIONS: dict[str, dict[str, int]] = {
    "length": {"m": 1},
    "frequency": {"s": -1},
    "time": {"s": 1},
    "conductivity": {"m": -3, "s": 3, "kg": -1, "A": 2},   # S/m
    "resistance": {"m": 2, "s": -3, "kg": 1, "A": -2},     # ohm
    "capacitance": {"m": -2, "s": 4, "kg": -1, "A": 2},    # F
    "inductance": {"m": 2, "s": -2, "kg": 1, "A": -2},     # H
    "voltage": {"m": 2, "s": -3, "kg": 1, "A": -1},        # V
    "current": {"A": 1},
    "angle": {"angle": 1},
    "dimensionless": {},
}

_BASE_ORDER = ("m", "kg", "s", "A", "angle")


class UnitError(ValueError):
    """Unknown unit or a unit of the wrong dimension."""


def _clean(vec: dict[str, int]) -> dict[str, int]:
    return {k: v for k, v in vec.items() if v}


def dim_vector(dimension: str) -> dict[str, int]:
    """Exponent vector of a named dimension (copy)."""
    return dict(DIMENSIONS[dimension])


def dim_mul(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + v
    return _clean(out)


def dim_div(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return dim_mul(a, {k: -v for k, v in b.items()})


def dim_equal(a: dict[str, int], b: dict[str, int]) -> bool:
    return _clean(a) == _clean(b)


def dimension_name(vec: dict[str, int]) -> str:
    """Name of a dimension vector: a whitelisted name or a formula like ``m^2``."""
    vec = _clean(vec)
    for name, ref in DIMENSIONS.items():
        if vec == ref:
            return name
    parts = []
    for base in _BASE_ORDER:
        exp = vec.get(base, 0)
        if exp:
            parts.append(base if exp == 1 else "{}^{}".format(base, exp))
    return "*".join(parts) if parts else "dimensionless"


def unit_dimension(unit: str) -> str:
    """Dimension name of a whitelisted unit; :class:`UnitError` otherwise."""
    if unit not in UNITS:
        raise UnitError(unknown_unit_message(unit))
    return UNITS[unit][0]


def suggest_units(unit: str) -> list[str]:
    """Plausible whitelisted spellings of *unit* (case variants first)."""
    lowered = unit.lower()
    case = [u for u in UNITS if u.lower() == lowered]
    close = [u for u in difflib.get_close_matches(unit, list(UNITS), n=3, cutoff=0.6)
             if u not in case]
    return case + close


def unknown_unit_message(unit: str) -> str:
    msg = "unit {!r} is not allowed".format(unit)
    suggestions = suggest_units(unit)
    if suggestions and any(s.lower() == unit.lower() for s in suggestions):
        msg += " \u2014 units are case-sensitive"
    if suggestions:
        quoted = ["'{}'".format(s) for s in suggestions]
        if len(quoted) == 1:
            msg += "; did you mean {}?".format(quoted[0])
        else:
            msg += "; did you mean {} or {}?".format(", ".join(quoted[:-1]), quoted[-1])
    else:
        msg += "; allowed units: {}".format(" ".join(UNITS))
    return msg


def to_si(number: float, unit: str) -> float:
    """*number* in *unit* -> SI (angles -> degrees)."""
    if unit not in UNITS:
        raise UnitError(unknown_unit_message(unit))
    return float(number) * UNITS[unit][1]


def si_to_storage(value_si: float, dimension: str) -> float:
    """SI value of *dimension* -> storage unit (only length differs: m -> mm)."""
    if dimension not in STORAGE_UNIT:
        raise UnitError("dimension {!r} has no storage unit".format(dimension))
    if dimension == "length":
        return float(value_si) * 1e3
    return float(value_si)


def to_storage(number: float, unit: str, dimension: str | None = None) -> float:
    """*number* in *unit* -> storage unit of its dimension (length -> mm, angle -> deg)."""
    dim = unit_dimension(unit)
    if dimension is not None and dim != dimension:
        raise UnitError("unit {!r} is a {} but a {} is expected".format(unit, dim, dimension))
    return si_to_storage(to_si(number, unit), dim)


def from_si(value_si: float, unit: str) -> float:
    """SI value -> *unit* (inverse of :func:`to_si`)."""
    if unit not in UNITS:
        raise UnitError(unknown_unit_message(unit))
    return float(value_si) / UNITS[unit][1]
