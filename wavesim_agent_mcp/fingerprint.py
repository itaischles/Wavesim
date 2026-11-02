"""Run fingerprints: what a result depends on, to detect stale runs.

A fingerprint records the resolved parameter values, the workbench's
canonical model/setup hashes and the software versions. ``archive.py``
compares a run's ``fingerprint.json`` with the current one; any difference
(outside the run's ``excluded_params``) makes the run stale.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

FINGERPRINT_VERSION = 1
REL_TOL = 1e-12


def _param_value(v: Any) -> Any:
    """Storage value of a ResolvedParam (or the plain value itself)."""
    if hasattr(v, "storage_value"):
        v = v.storage_value
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    return v


def make_fingerprint(params_resolved: Mapping[str, Any], model_fp: Mapping[str, Any] | None,
                     versions: Mapping[str, Any], excluded: Iterable[str] = ()) -> dict:
    """Build a fingerprint dict.

    *params_resolved*: ``{name: ResolvedParam | value}`` (storage values are
    recorded); *model_fp*: ``{"model_hash", "setup_hash"}`` from the workbench's
    ``model_fingerprint``; *versions*: ``{"harness", "workbench", "api"}``.
    """
    model_fp = model_fp or {}
    return {
        "version": FINGERPRINT_VERSION,
        "params": {k: _param_value(params_resolved[k]) for k in sorted(params_resolved)},
        "model_hash": model_fp.get("model_hash"),
        "setup_hash": model_fp.get("setup_hash"),
        "versions": dict(versions),
        "excluded_params": sorted(set(excluded)),
    }


def values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=REL_TOL, abs_tol=0.0)
    return a == b


def is_stale(run_fp: Mapping[str, Any], current_fp: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """``(stale, reasons)`` comparing a run's fingerprint with the current one.

    Params named in the *run's* ``excluded_params`` are ignored (a sweep's
    swept parameter). Reasons are for logs only.
    """
    reasons: list[str] = []
    if run_fp.get("version") != current_fp.get("version"):
        reasons.append("fingerprint version {} != {}".format(run_fp.get("version"),
                                                            current_fp.get("version")))
    for key in ("model_hash", "setup_hash"):
        if run_fp.get(key) != current_fp.get(key):
            reasons.append("{} changed".format(key))
    rv, cv = run_fp.get("versions") or {}, current_fp.get("versions") or {}
    for k in sorted(set(rv) | set(cv)):
        if rv.get(k) != cv.get(k):
            reasons.append("version {}: {!r} -> {!r}".format(k, rv.get(k), cv.get(k)))
    excluded = set(run_fp.get("excluded_params") or ())
    rp, cp = run_fp.get("params") or {}, current_fp.get("params") or {}
    for name in sorted((set(rp) | set(cp)) - excluded):
        if name not in rp:
            reasons.append("param {} added".format(name))
        elif name not in cp:
            reasons.append("param {} removed".format(name))
        elif not values_equal(rp[name], cp[name]):
            reasons.append("param {}: {!r} -> {!r}".format(name, rp[name], cp[name]))
    return bool(reasons), reasons


def save_fingerprint(path: Path | str, fp: Mapping[str, Any]) -> Path:
    """Write *fp* atomically as pretty JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(fp, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_fingerprint(path: Path | str) -> dict | None:
    """Fingerprint at *path*, or None when missing/unreadable."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
