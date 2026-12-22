"""
field_map.py — static fields saved to a file and read back for tracking.

Tracking can use fields solved in an earlier run. A field map is everything the
tracker needs and nothing else: the node coordinates, which cells are metal and
which part each belongs to (for walls and hit reports), and ``E`` and/or ``B``
on the Yee grid. It is one ``.npz``, so a job directory that carries it is
self-contained (it can be copied to another machine and run there).

Loading returns a :class:`FieldMap`, whose :attr:`~FieldMap.geometry` stands in
for an ``FDTDGrid`` wherever the particle code reads one (coordinates, metal,
part names) without allocating the field and material arrays a full grid
carries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from wavesim_solver.particles.fields import GridField

__all__ = ["GridGeometry", "FieldMap", "save_field_map", "load_field_map"]

FORMAT_VERSION = 1


@dataclass
class GridGeometry:
    """The geometry part of an ``FDTDGrid``: what particles need to know.

    ``x, y, z`` are the node coordinates (``N+1`` per axis). ``pec_mask``,
    ``pec_id`` and ``pec_names`` mean what they mean on the grid.
    """
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    pec_mask: np.ndarray = None
    pec_id: np.ndarray = None
    pec_names: dict = field(default_factory=dict)

    def __post_init__(self):
        self.x, self.y, self.z = (np.asarray(c, dtype=np.float64)
                                  for c in (self.x, self.y, self.z))
        self.xc, self.yc, self.zc = (0.5 * (c[:-1] + c[1:])
                                     for c in (self.x, self.y, self.z))
        self.Nx, self.Ny, self.Nz = (c.size - 1 for c in (self.x, self.y, self.z))

    @classmethod
    def of(cls, grid) -> "GridGeometry":
        return cls(grid.x, grid.y, grid.z, grid.pec_mask, grid.pec_id,
                   dict(grid.pec_names or {}))


@dataclass
class FieldMap:
    """Static ``E`` (V/m) and/or ``B`` (T) on a grid geometry."""
    geometry: GridGeometry
    E: tuple = None
    B: tuple = None

    def provider(self, scale: float = 1.0) -> GridField:
        """A :class:`~wavesim_solver.particles.fields.GridField` of this map."""
        return GridField(self.geometry, E=self.E, B=self.B, scale=scale)


def save_field_map(path, grid, E=None, B=None, dtype=np.float64) -> None:
    """Write ``E`` and/or ``B`` with ``grid``'s geometry to ``path`` (``.npz``).

    ``dtype=np.float32`` halves the file for large models; the fields are read
    back as float64 either way.
    """
    if E is None and B is None:
        raise ValueError("a field map needs E, B or both")
    geo = grid if isinstance(grid, GridGeometry) else GridGeometry.of(grid)
    shape = (geo.Nx, geo.Ny, geo.Nz)
    arrays = {"format_version": np.int64(FORMAT_VERSION),
              "x": geo.x, "y": geo.y, "z": geo.z}
    if geo.pec_mask is not None:
        arrays["pec_mask"] = np.packbits(np.asarray(geo.pec_mask, bool).ravel())
    if geo.pec_id is not None:
        arrays["pec_id"] = np.asarray(geo.pec_id, dtype=np.int32)
    names = sorted((geo.pec_names or {}).items(), key=lambda kv: kv[1])
    arrays["part_names"] = np.array([n for n, _ in names], dtype=str)
    arrays["part_ids"] = np.array([i for _, i in names], dtype=np.int64)
    for label, comps in (("E", E), ("B", B)):
        if comps is None:
            continue
        for a, comp in enumerate(comps):
            comp = np.asarray(comp)
            if comp.shape != shape:
                raise ValueError(f"{label}{'xyz'[a]} has shape {comp.shape}, "
                                 f"grid is {shape}")
            arrays[f"{label}{'xyz'[a]}"] = comp.astype(dtype)
    np.savez_compressed(path, **arrays)


def load_field_map(path) -> FieldMap:
    """Read a file written by :func:`save_field_map`."""
    with np.load(path, allow_pickle=False) as f:
        version = int(f["format_version"])
        if version > FORMAT_VERSION:
            raise ValueError(f"{path}: field map format {version} is newer than "
                             f"this solver reads ({FORMAT_VERSION})")
        x, y, z = f["x"], f["y"], f["z"]
        shape = (x.size - 1, y.size - 1, z.size - 1)
        pec_mask = None
        if "pec_mask" in f:
            n = int(np.prod(shape))
            pec_mask = np.unpackbits(f["pec_mask"], count=n).astype(bool).reshape(shape)
        pec_id = f["pec_id"] if "pec_id" in f else None
        names = {str(n): int(i) for n, i in zip(f["part_names"], f["part_ids"])}
        geo = GridGeometry(x, y, z, pec_mask, pec_id, names)
        comps = {}
        for label in ("E", "B"):
            keys = [f"{label}{c}" for c in "xyz"]
            if all(k in f for k in keys):
                comps[label] = tuple(f[k].astype(np.float64) for k in keys)
    return FieldMap(geo, comps.get("E"), comps.get("B"))
