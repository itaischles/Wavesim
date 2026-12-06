"""Closed-form references, returned in the neutral result-quantity format.

``case["analytic"]["model"]`` selects the model:

``layered_spheres``
    A sphere of radius ``a`` (the case terminal, at its ``drive_V``) inside a
    grounded spherical shell of inner radius ``b``, concentric at ``center``,
    with dielectric layers ``[{"r_out": r, "eps_r": e}, ...]`` filling
    ``a < r < b`` in order (the last ``r_out`` equals ``b``)::

        C = 4 pi eps0 / sum_i (1/r_in,i - 1/r_out,i) / eps_i
"""

import numpy as np

from wavesim_solver.constants import EPS0

from . import schema


def _layered_spheres(case, p):
    c = np.asarray(p["center"], float)
    a, b = float(p["a"]), float(p["b"])
    layers, r_in = [], a
    for layer in p["layers"]:
        layers.append((r_in, float(layer["r_out"]), float(layer["eps_r"])))
        r_in = float(layer["r_out"])
    if abs(r_in - b) > 1e-12:
        raise ValueError("layered_spheres: the last layer must end at b")

    (term,) = schema.terminals(case)
    V = next(x["drive_V"] for x in case["conductors"] if x["name"] == term)
    k = 4.0 * np.pi * EPS0
    S = sum((1.0 / r0 - 1.0 / r1) / e for r0, r1, e in layers)
    C = k / S
    Q = C * V

    def phi(r):
        out = np.full_like(r, float(V))
        for r0, r1, e in layers:
            rr = np.clip(r, r0, r1)
            out -= Q / k * (1.0 / r0 - 1.0 / rr) / e
        return np.where(r >= b, 0.0, np.where(r <= a, V, out))

    def eps_at(r):
        out = np.ones_like(r)
        for r0, r1, e in layers:
            out = np.where((r > r0) & (r <= r1), e, out)
        return out

    q = {}
    out = case.get("outputs", {})
    if out.get("capacitance"):
        q["capacitance"] = {"names": [term], "maxwell_F": [[C]]}
    if out.get("energy"):
        q["energy_J"] = 0.5 * C * V * V
    lines = {}
    for line in out.get("lines", []):
        _, pts = schema.line_points(line)
        d = pts - c[None, :]
        r = np.linalg.norm(d, axis=1)
        if line["field"] == "phi":
            lines[line["name"]] = {"phi_V": phi(r).tolist()}
        else:
            inside = (r >= a) & (r <= b)
            mag = np.where(inside, Q / (k * eps_at(r) * np.maximum(r, a) ** 2), 0.0)
            E = mag[:, None] * d / np.maximum(r, 1e-300)[:, None]
            lines[line["name"]] = {"E_V_per_m": E.tolist()}
    if lines:
        q["lines"] = lines
    return q


MODELS = {"layered_spheres": _layered_spheres}


def quantities(case):
    """Analytic quantities for ``case``, or ``None`` if it has no model."""
    spec = case.get("analytic")
    if not spec:
        return None
    if spec["model"] not in MODELS:
        raise ValueError(f"unknown analytic model {spec['model']!r}")
    return MODELS[spec["model"]](case, spec)
