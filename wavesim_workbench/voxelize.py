# -*- coding: utf-8 -*-
"""Geometry voxelisation and job-from-document building (FreeCAD side).

:func:`voxelize_materials` samples each Material's bodies onto a regular grid
(one planar ``Shape.slice`` per Z-layer, then a vectorised point-in-polygon test
of that cross-section over the layer's cell centres) to fill the per-cell
``eps``/``mu`` arrays and ``pec_mask`` the solver consumes via
``set_material_arrays``. With ``conformal=True`` a PEC body additionally
contributes the six Dey-Mittra open-fraction arrays (:data:`CONFORMAL_KEYS`), so
the solver can integrate the cut geometry instead of a staircase. A material
carrying a conductivity adds the three :data:`SIGMA_KEYS` arrays, which switch
the solver onto its lossy-dielectric E update.
:func:`build_job_from_document` derives a grid that bounds all material bodies,
voxelises into it, and returns a job spec plus the arrays to write as
``materials.npz``. Each future array-input concern (e.g. deferred array sources)
gets its own descriptively-named ``.npz`` rather than growing this one.

Empty voxels are filled with the Domain's chosen *background* Material (its
eps/mu/sigma/PEC), defaulting to vacuum; bodies overwrite the cells they cover.

This module is FreeCAD-side: it uses ``Part``/``Shape`` (FreeCAD's bundled
``numpy`` for the arrays) and is **not** importable by the solver Python.

Coordinate convention
---------------------
The solver grid has its origin at cell (0, 0, 0) == physical (0, 0, 0) and maps
a position to a cell by ``round(coord / d)`` (see ``grid.position_to_index``).
The voxel arrays already bake in the domain origin (cell ``i`` samples world
point ``origin + (i + 0.5)·d``), so the runner never needs the origin. Only
point-like inputs (the source) are emitted in the solver frame — i.e. measured
from the domain origin, not FreeCAD world coordinates.

Units: FreeCAD geometry is in millimetres; the job/solver work in metres. All
``*_m`` quantities are metres; voxelisation runs in mm and converts at the end.

The voxeliser works layer by layer: one OCC planar section per Z cell-plane,
then matplotlib's vectorised point-in-polygon over that layer's cell centres
(matplotlib + numpy are both in FreeCAD's bundled Python). This replaces the
original ``isInside``-per-cell sweep, which was O(N^3) BREP point queries.

The geometry is left to stop where the CAD stops -- nothing is extruded to meet a
port. A waveguide port's face carries no PML shell and no background gap (see
``domain.waveguide_port_faces``), so the domain face lands exactly on the material
bound and the port plane cuts the real cross-section. The port then terminates
the line at Z0 there; a conductor carried *past* it would put a second Z0 in
parallel with the port and reflect about a third of the wave back.
"""

import contextlib
import math
import os
import time

import FreeCAD

from wavesim_workbench import sectionpool

# Forward-slash JSON paths and mm->m conversion are the only unit handling here.
_MM_PER_M = 1000.0

# The three ``materials.npz`` conductivity keys (S/m), in the order
# ``wavesim_solver.set_material_arrays`` takes them. Written **all three or none**: the
# solver refuses a partial set, and a model with no conductivity anywhere emits
# none at all, which keeps it on the untouched one-coefficient E update.
SIGMA_KEYS = ("sigma_x", "sigma_y", "sigma_z")


class GridRequiredError(Exception):
    """Raised when materials are assigned but no Grid object exists.

    There is deliberately no default cell size: the run is refused so the user
    must create a Grid (Wavesim -> Create Grid) and choose the cell sizes
    explicitly before any voxelisation happens.
    """


class VoxelizationCancelled(Exception):
    """Raised when a voxelisation ``progress`` callback requests cancellation.

    The section sweep runs on the GUI thread and can still be slow on fine grids
    with many bodies; a caller showing a progress dialog returns truthy from the
    callback to abort, which surfaces here so the caller can clean up.
    """


def _gather(materials):
    """Return ``[(shape_mm, eps, mu, pec, sigma, body), ...]`` per assigned body.

    One entry per body (a material with several bodies contributes several
    entries sharing its parameters). Bodies without a solid shape are skipped.
    ``sigma`` is the electric conductivity in S/m, always 0 for a PEC body
    (:func:`wavesim_workbench.materials.material_sigma` owns that rule). ``body`` is the
    document object itself, carried so a conductor can be labelled by the solid
    it came from (see ``conductor_names`` in :func:`voxelize_materials`).
    """
    from wavesim_workbench.materials import material_sigma

    entries = []
    for mat in materials:
        eps = float(getattr(mat, "Eps", 1.0))
        mu = float(getattr(mat, "Mu", 1.0))
        pec = bool(getattr(mat, "Pec", False))
        sigma = material_sigma(mat)
        for body in getattr(mat, "Bodies", []) or []:
            shape = getattr(body, "Shape", None)
            if shape is None or not getattr(shape, "Solids", None):
                continue
            entries.append((shape, eps, mu, pec, sigma, body))
    return entries


def _combined_bbox(entries):
    """Union BoundBox (mm) of all entry shapes, or ``None`` if there are none."""
    bbox = None
    for shape, _eps, _mu, _pec, _sigma, _body in entries:
        bb = shape.BoundBox
        if bbox is None:
            bbox = FreeCAD.BoundBox(bb)
        else:
            bbox.add(bb)
    return bbox


def materials_bbox_mm(materials):
    """Union BoundBox (mm) of all solid bodies on *materials*, or ``None``."""
    return _combined_bbox(_gather(materials))


_AXIS_IDX = {"x": 0, "y": 1, "z": 2}

# The two transverse axes of a normal in the solver's mode-slice order (matching
# ``mode_solver._NORMAL_CFG`` and ``waveguide_port._TRANSVERSE``).
_TRANSVERSE_AXES = {"x": ("y", "z"), "y": ("x", "z"), "z": ("x", "y")}


def _expand_bbox_points(bbox, points_mm):
    """Grow *bbox* (mm, possibly ``None``) to include each ``(x, y, z)`` point."""
    for p in points_mm:
        v = FreeCAD.Vector(p[0], p[1], p[2])
        if bbox is None:
            bbox = FreeCAD.BoundBox(v.x, v.y, v.z, v.x, v.y, v.z)
        else:
            bbox.add(v)
    return bbox


def _expand_bbox_axis(bbox, axis_offsets_mm):
    """Grow *bbox* along single axes to include each ``(axis, value_mm)``.

    Unlike a point, a snapshot slice only constrains its normal axis (its
    in-plane extent already follows the domain), so each offset extends *bbox*
    on one axis only. A no-op when *bbox* is ``None`` (nothing else to bound it).
    """
    if bbox is None:
        return bbox
    for axis, value in axis_offsets_mm:
        c = bbox.Center
        p = [c.x, c.y, c.z]
        p[_AXIS_IDX[axis]] = value
        bbox.add(FreeCAD.Vector(*p))
    return bbox


def source_points_mm(sim):
    """World-mm positions of every point source under *sim* (empty if none)."""
    if sim is None:
        return []
    from wavesim_workbench import source as source_mod

    pts = []
    for src in source_mod.find_sources(sim):
        pos = src.Position
        pts.append((pos.x, pos.y, pos.z))
    return pts


def snapshot_axis_offsets(sim):
    """``[(axis, offset_mm), ...]`` of every snapshot slice under *sim*."""
    if sim is None:
        return []
    from wavesim_workbench import monitors as monitors_mod

    return monitors_mod.snapshot_axis_offsets(sim)


def path_monitor_points_mm(sim):
    """Bbox corners (mm) of every voltage/current monitor curve under *sim*."""
    if sim is None:
        return []
    from wavesim_workbench import monitors as monitors_mod

    return monitors_mod.path_monitor_points_mm(sim)


def lumped_port_points_mm(sim):
    """World-mm endpoints of every lumped R/L/C port's line under *sim*."""
    if sim is None:
        return []
    from wavesim_workbench import lumped_port as lumped_mod

    return lumped_mod.lumped_port_points_mm(sim)


def combined_bbox_mm(sim, materials):
    """Material union-bbox (mm) grown to include sources and monitor geometry.

    The domain auto-sizes to this combined box, so a source, snapshot slice,
    voltage/current monitor curve or lumped port placed outside
    the material bounds enlarges the domain to contain it.
    Returns ``None`` when there is nothing to bound.
    """
    bbox = materials_bbox_mm(materials)
    bbox = _expand_bbox_points(bbox, source_points_mm(sim))
    bbox = _expand_bbox_points(bbox, path_monitor_points_mm(sim))
    bbox = _expand_bbox_points(bbox, lumped_port_points_mm(sim))
    bbox = _expand_bbox_points(bbox, current_loop_points_mm(sim))
    bbox = _expand_bbox_points(bbox, current_port_points_mm(sim))
    bbox = _expand_bbox_axis(bbox, snapshot_axis_offsets(sim))
    return bbox


def current_loop_points_mm(sim):
    """World-mm bbox corners of every Set Current loop's curve under *sim*.

    In every mode, not only magnetostatic: a loop is geometry the user placed,
    and a domain that resized itself when the solver mode changed would move
    every cell under a stored full-wave or electrostatic setup.
    """
    if sim is None:
        return []
    from wavesim_workbench import current_loop as loop_mod

    return loop_mod.loop_points_mm(sim)


def current_port_points_mm(sim):
    """World-mm bbox corners of every DC Current Port's gap, in every mode.

    The gap lies between faces of bodies the materials already bound, so this
    normally changes nothing; it is here for the same reason as
    :func:`current_loop_points_mm`.
    """
    if sim is None:
        return []
    from wavesim_workbench import current_port as port_mod

    return port_mod.port_points_mm(sim)


def _grid_extent(bbox, cell_mm, spacing_lo_mm, spacing_hi_mm, pad_lo, pad_hi):
    """Per-axis ``(counts, origin_mm)`` for the given sizing.

    The grid is the material bounds grown by ``spacing_lo_mm`` /
    ``spacing_hi_mm`` on the low/high side of each axis and rounded up to whole
    cells. ``pad_lo``/``pad_hi`` are the per-side PML cells, which sit **inside**
    that box (its outermost cells *are* the absorber) and so add nothing to the
    extent -- they only impose a floor of ``pad_lo + pad_hi + 1`` cells, below
    which the solver would quietly make the axis's PML inert. The origin is the
    min corner of the box, absorber included.
    """
    exts = (bbox.XLength, bbox.YLength, bbox.ZLength)
    mins = (bbox.XMin, bbox.YMin, bbox.ZMin)
    counts = []
    origin = []
    for a in range(3):
        grown = exts[a] + float(spacing_lo_mm[a]) + float(spacing_hi_mm[a])
        inner = max(1, int(math.ceil(grown / cell_mm[a])))
        counts.append(max(inner, int(pad_lo[a]) + int(pad_hi[a]) + 1))
        origin.append(mins[a] - float(spacing_lo_mm[a]))
    return tuple(counts), tuple(origin)


def _sizing_for(sim, default_padding):
    """Resolve ``(spacing_lo, spacing_hi, pad_lo, pad_hi, domain)`` for *sim*.

    Uses the Domain object's per-face spacing and PML padding when one exists
    (with beam faces forced to PML and waveguide-port faces stripped of
    their pad and gap, matching the drawn box and the run so the derived cell
    counts are the ones the job will use); otherwise (no simulation or domain)
    ``default_padding`` cells on every side with no background spacing.
    """
    from wavesim_workbench import domain as domain_mod
    from wavesim_workbench.commands import is_static

    dom = domain_mod.find_domain(sim) if sim else None
    if dom is not None:
        p = domain_mod.domain_grid_params(
            dom,
            force_pml_faces=domain_mod.beam_faces(sim),
            waveguide_faces=domain_mod.waveguide_port_faces(sim),
            static=is_static(sim),
        )
        return p["spacing_lo"], p["spacing_hi"], p["pad_lo"], p["pad_hi"], dom
    pad = (default_padding, default_padding, default_padding)
    return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), pad, pad, None


def derive_grid_dims(sim, cell_size_m, padding_cells=8):
    """Cheap (bbox-only) grid dims for the given cell sizes; no voxelisation.

    Returns ``{Nx, Ny, Nz, dx, dy, dz}`` (spacings in metres) or ``None`` if the
    simulation has no material-assigned geometry yet. Used by the Grid object to
    show derived cell counts without paying for a full ``isInside`` sweep.
    """
    from wavesim_workbench import materials as materials_mod

    if sim is None:
        return None
    bbox = combined_bbox_mm(sim, materials_mod.find_materials(sim))
    if bbox is None:
        return None
    sp_lo, sp_hi, pad_lo, pad_hi, _dom = _sizing_for(sim, padding_cells)
    cell_mm = tuple(c * _MM_PER_M for c in cell_size_m)
    (Nx, Ny, Nz), _origin = _grid_extent(
        bbox, cell_mm,
        tuple(s * _MM_PER_M for s in sp_lo), tuple(s * _MM_PER_M for s in sp_hi),
        pad_lo, pad_hi,
    )
    return {
        "Nx": Nx, "Ny": Ny, "Nz": Nz,
        "dx": cell_size_m[0], "dy": cell_size_m[1], "dz": cell_size_m[2],
    }


# OCC's ``Shape.slice`` returns *nothing* for a plane lying within a tolerance
# band of a planar face of the solid, and that band scales with the shape rather
# than with the model unit: measured 3e-4 mm on a 100 mm cylinder, 3e-5 mm on a
# 1 mm one, 1e-6 mm on a 2 mm box. A conductor whose end face sits on a grid node
# plane -- the *normal* case, since a transmission line runs the full length of
# the domain -- therefore sections as empty, which reads as "no metal here at
# all" rather than as an error. This is what silently emptied the whole z = 0
# node plane of the conformal fractions; see :func:`_section_nudge`.
#
# A plane *tangent* to a curved face is the same degeneracy with the opposite
# symptom, and the more dangerous one because it produces geometry rather than
# none: the section comes back as a single **open** wire that walks the outer
# boundary and the inner one as one path. Discretised it is a polygon covering
# the body's whole footprint, so the layer reads as solid metal from wall to
# wall. Measured on a 250x320 mm casing with a 12.5 mm cable bore -- the plane
# tangent to that bore, which is a *node* plane because ``gridbuild`` snaps one
# onto the 12.5 mm jacket's bbox face:
#
#     z = -12.4999   2 wires, both closed   ->  23.1% of the plane inside
#     z = -12.5000   1 wire,  open          ->  97.8% of the plane inside
#
# Both planes then carried a full sheet of zero open fractions (3564 of 3564
# y-edges), the electrostatic solve took the two sheets for conductor and walled
# the cable off from the rest of the box, and every field in the domain came out
# identically zero. A solid's section is a set of *closed* curves, so an open
# wire is never geometry: :func:`_section_polygons` treats a section carrying one
# as degenerate and steps off the plane exactly as it does for an empty one.
_SLICE_DEAD_BAND = 1.0e-5           # of the shape's own extent (~30x measured)


def _section_nudge(body_shape, sub_mm):
    """How far (mm) to step off a degenerate section plane for *body_shape*.

    Large enough to clear :data:`_SLICE_DEAD_BAND` for a shape this size, and
    capped at a quarter of the finest sub-cell *sub_mm* so the retry can never
    smear geometry that genuinely varies within one sub-layer. A body enormous
    next to its sub-cell can hit that cap and still land inside the band; it
    then behaves exactly as it does today (empty layer), so the cap trades a
    rare unfixed case for never sampling the wrong sub-cell.
    """
    bb = body_shape.BoundBox
    extent = max(bb.XLength, bb.YLength, bb.ZLength, 1.0e-9)
    return min(_SLICE_DEAD_BAND * extent, 0.25 * sub_mm)


# Chord tolerance for the coarse (cell-centre) sweep's section polygons, as a
# fraction of the smallest in-plane cell.
#
# This decides ``pec_mask`` and the dielectric snap, so the polygon's radial
# error is a *whole cell* of mask error wherever a cell centre falls inside it.
# Two things follow, and the second is the reason this is 0.0025 and not the
# 0.25 it was until 2026-08-08:
#
# * **Systematic.** ``discretize`` inscribes, so every curved conductor comes out
#   undersized by the deflection. At 0.25 the reference coax's r = 9 mm shield
#   became a 22-gon of inscribed radius 8.909 mm -- 0.091 mm, 23% of a 0.4 mm
#   cell -- and the shield ate 2.8% more cells than it owns.
# * **Asymmetric.** ``Wire.discretize`` walks from the wire's seam, so the
#   polygon is not mirror-symmetric: measured on that shield, the boundary sits
#   at r = 9.00000 along +x against 8.98214 along -x. Cell centres landing in
#   that 0.018 mm window get opposite answers on the two sides, which put 4
#   stray cells per cross-section into the mask -- and a mask with a dipole
#   moment scatters TEM into a mode the waveguide port cannot absorb, leaving a
#   static m = 1 pile at both port planes (-31 dB) and a DC current the current
#   monitor reads forever. Tightening is the only lever: the error is bounded by
#   the deflection but *not* monotone in it (0.05 measured worse than 0.25), so
#   there is no safety factor to reason about, only "small enough that no sample
#   point lands in the window".
#
# Measured on that coax (48x48x252 graded, 0.4 mm cells), mask asymmetry against
# wall time -- the mirror mismatch vanishes at 0.01 and the cost does not move,
# because OCC sectioning dominates every mode and the scanline is linear in
# vertices off a small base:
#
#     fraction   deflection   verts   x-asym cells   plain   subpixel   conformal
#     0.25       0.100 mm       23        1008       3.88 s   10.71 s    46.78 s
#     0.05       0.020 mm       51        1512(!)      --        --         --
#     0.01       0.004 mm      113           0         --        --         --
#     0.0025     0.001 mm      222           0       4.03 s   10.24 s    45.76 s
#
# (those wall times isolate *this* fraction; tightening all three costs ~10%.)
#
# 0.0025 is 4x inside the measured threshold. **This deliberately re-baselines
# every staircase result** -- ``pec_mask`` moves by 2.8% of the metal on that
# model -- which is why the conformal work tightened only the conformal
# sampler's tolerance and left this one alone: that scoping kept the
# bit-identical promise for existing runs, and was wrong, because the asymmetry
# it left behind is the same defect in the coarse mask.
# ``tools/check_mask_symmetry.py`` is the gate.
COARSE_CHORD_FRACTION = 0.0025


# --------------------------------------------------------------------------- #
# Prefetched sections
#
# ``Shape.slice`` is ~80% of a conformal voxelisation and holds the GIL, so the
# only way to make it faster is to cut planes in other *processes*
# (:mod:`wavesim_workbench.sectionpool`). Every sampler below has the same shape -- a
# loop over Z planes whose full plane list is knowable before the loop starts --
# so one hook serves all three: cut the whole list up front in parallel, park the
# polygons in this cache, and let the untouched serial loop find them here.
#
# The cache is consulted by :func:`_section_polygons` itself, so a plane that was
# *not* prefetched (or a pool that declined) simply falls through to the OCC call
# it always made. That is what keeps the pool an accelerator rather than a second
# source of truth: the worst case is the old speed, never a different answer.
# --------------------------------------------------------------------------- #

_MISSING = object()

# Set only for the duration of one sampler's pass over one body; see
# :func:`_prefetched`. Module-level rather than threaded through every call so
# the samplers keep their signatures.
_ACTIVE_CACHE = None

# ``[seconds, count]`` while a serial pass is being timed to decide whether the
# pool is worth starting, else None. It accumulates the time spent *cutting*
# only, deliberately not the sampler's own point-in-polygon work: the pool moves
# the sections and nothing else, so timing the whole loop overstates what it can
# save. On a 361x98x98 model whose in-plane scanline dwarfs its simple sections
# that error was enough to talk the pool into a 3.1 s sweep it returned in 5.0 s.
_SECTION_TIMER = None

# Every plane cut for one body during one sampler run, whichever way it was cut;
# see :func:`_memoized`. None outside such a run.
_BODY_MEMO = None

# How many planes of a batch are cut in-process to measure what a plane of this
# geometry costs, when the pool has no measurement yet. The pool used to learn
# that by cutting the run's whole first batch serially -- 280 planes at 0.16 s,
# 48 s of a 165 s spark-gap voxelisation, while the workers it went on to start
# sat unborn. A handful, spread over the batch, measures the same thing: the
# probes are cut on the very path the serial loop takes, and the decision is
# then made exactly as before, on that number.
_PROBE_PLANES = 8


class _SectionCache(object):
    """Polygons for one shape, keyed by the arguments that produced them."""

    __slots__ = ("shape", "planes")

    def __init__(self, shape):
        self.shape = shape
        self.planes = {}


def _is_z_axis(axis):
    """Whether *axis* is the +Z direction the cache keys assume."""
    return (getattr(axis, "x", None) == 0.0 and getattr(axis, "y", None) == 0.0
            and getattr(axis, "z", None) == 1.0)


def _worker_setting():
    """The ``voxelize_workers`` setting, or ``'auto'`` when it can't be read.

    Voxelisation must not fail because a settings file is missing or unreadable,
    so anything unexpected here falls back to the default rather than raising.
    """
    try:
        from wavesim_workbench import settings

        return settings.get_voxelize_workers()
    except Exception:
        return "auto"


def _prefetched(pool, body_shape, planes, deflection, nudge=0.0, on_layer=None):
    """Context manager: cut *planes* in parallel, cache them, tear down after.

    *planes* is an iterable of Z coordinates, all to be cut at the same
    *deflection* and *nudge*. Yields ``True`` when the pool ran -- in which case
    every plane has already been ticked on *on_layer*, so the caller's own
    per-section tick must not count them again -- and ``False`` when nothing was
    prefetched and the caller should behave exactly as before.

    Two things keep planes off OCC altogether. A plane this body already had cut
    in the current :func:`_memoized` run is not requested again. And when the
    pool has no measurement of this geometry yet, :data:`_PROBE_PLANES` planes
    spread over the batch are cut here and timed, and the pool decides on the
    rest with that number; the probes' polygons are kept either way, so nothing
    is ever cut twice.
    """
    import contextlib

    z_axis = FreeCAD.Vector(0.0, 0.0, 1.0)

    def _tick(count):
        for _ in range(count):
            if on_layer is not None and on_layer():
                raise VoxelizationCancelled()

    @contextlib.contextmanager
    def _caching(planes_dict):
        global _ACTIVE_CACHE

        cache = _SectionCache(body_shape)
        cache.planes.update(planes_dict)
        previous = _ACTIVE_CACHE
        _ACTIVE_CACHE = cache
        try:
            yield
        finally:
            _ACTIVE_CACHE = previous

    @contextlib.contextmanager
    def _run():
        global _SECTION_TIMER

        requests = [(float(z), float(deflection), float(nudge)) for z in planes]
        memo = _BODY_MEMO
        known = 0
        if memo is not None and memo.shape is body_shape:
            todo = [r for r in requests if r not in memo.planes]
            known = len(requests) - len(todo)
            requests = todo
        if pool is None or not requests:
            # Nothing for the pool; the serial loop ticks every plane, memo
            # hits included, exactly as before.
            yield False
            return

        probed = {}
        if pool.wants_probe(len(requests), _PROBE_PLANES):
            n = len(requests)
            picks = sorted({min(n - 1, int((i + 0.5) * n / _PROBE_PLANES))
                            for i in range(_PROBE_PLANES)})
            started = time.perf_counter()
            for i in picks:
                z, defl, nud = requests[i]
                probed[requests[i]] = _cut_section(body_shape, z_axis, z, defl,
                                                   nud)
            pool.observe(len(picks), time.perf_counter() - started)
            requests = [r for r in requests if r not in probed]

        try:
            results = pool.sections(body_shape, requests, on_progress=on_layer)
        except sectionpool.SectionPoolCancelled:
            raise VoxelizationCancelled()
        if results is None:
            # Declined. The serial loop cuts the rest and ticks every plane
            # itself, finding any probes in the cache rather than recutting
            # them. Its cuts are timed and reported, so a pool still waiting
            # for a measurement (no probe this time: the batch was too small to
            # bother) learns what this geometry costs from it.
            timer = [0.0, 0]
            previous_timer = _SECTION_TIMER
            _SECTION_TIMER = timer
            try:
                with _caching(probed):
                    yield False
            finally:
                _SECTION_TIMER = previous_timer
            pool.observe(timer[1], timer[0])
            return

        found = dict(probed)
        for request, polys in zip(requests, results):
            # A plane the pool could not answer -- one whose section raised, or
            # one a dead batch never reached -- comes back as a string, never as
            # the ``None`` that means "this plane misses the solid". Drop those
            # and the serial path below cuts them itself.
            if not isinstance(polys, str):
                found[request] = polys
        # The pool ticked the planes it cut; the probes and the memo hits are
        # this batch's too, and the caller is about to stop ticking.
        _tick(len(probed) + known)
        with _caching(found):
            yield True

    return _run()


@contextlib.contextmanager
def _memoized(body_shape):
    """Keep every plane cut for *body_shape* until the block ends.

    The conformal sampler cuts each band layer's z-node plane twice -- once in
    its node-lattice pass, once more in its fine pass -- at the same height,
    chord tolerance and nudge, so the second cut is the first one over again.
    Inside this block :func:`_section_polygons` answers a repeat from here, and
    :func:`_prefetched` leaves it out of the pool's batch. Scoped to one body's
    run so the polygons are dropped as soon as they can no longer be asked for.
    """
    global _BODY_MEMO

    previous = _BODY_MEMO
    _BODY_MEMO = _SectionCache(body_shape)
    try:
        yield
    finally:
        _BODY_MEMO = previous


# --------------------------------------------------------------------------- #
# Exact section curves
#
# A section wire is only a *polygon* because ``Wire.discretize`` makes it one, and
# that costs twice over: it inscribes (every round conductor undersized by the
# deflection) and it walks from the wire's seam (so the polygon is not mirror-
# symmetric, which is the whole reason the three chord fractions above are
# tightened to 0.0025). Where OCC's cut curve is a primitive, neither is
# necessary -- a circle is a centre and a radius, and its own equation answers a
# sample exactly. :mod:`wavesim_workbench.scanline` then samples it with no chord and no
# seam, which is what lets the conformal span reach a body's high-side surface at
# all (see :func:`_conformal_span`).
#
# Scope, deliberately: straight lines and **circular** arcs. Those are what a
# plane cut of the geometry this workbench meets actually produces -- a coax pin,
# a bore, a via, a rectangular trace, and any cylinder cut along or across its own
# axis. An ellipse (a tilted cylinder), a torus section and every spline fall back
# to the chord polygon, i.e. to exactly what ships today. A wire is carried
# exactly only when *every* edge is one of the two kinds, since a mixed
# representation would have to reconcile two boundary conventions along one loop.
# --------------------------------------------------------------------------- #

_FULL_TURN = 2.0 * math.pi


def _snapped_ends(edge, curve):
    """The edge's two endpoints, taken from its **vertices** where possible.

    ``curve.value(FirstParameter)`` and the shared ``TopoDS`` vertex of the
    neighbouring edge can differ by an ULP, and an endpoint y is exactly what the
    crossing rule compares a sample row against -- so two edges meeting at a
    junction must report bit-identical coordinates there, or a row landing on that
    junction is counted by one of them and not the other, and the whole row's
    parity flips. Returns ``(p_first, p_last)`` in parameter order.
    """
    p0 = curve.value(edge.FirstParameter)
    p1 = curve.value(edge.LastParameter)
    try:
        pts = [v.Point for v in edge.Vertexes]
    except Exception:
        return p0, p1
    if len(pts) != 2:
        return p0, p1
    a, b = pts
    straight = p0.distanceToPoint(a) + p1.distanceToPoint(b)
    swapped = p0.distanceToPoint(b) + p1.distanceToPoint(a)
    return (a, b) if straight <= swapped else (b, a)


def _circle_arcs(edge, circle):
    """*edge* on *circle* as y-monotone ``(y0, y1, cx, cy, r, side)`` arcs.

    ``None`` when the curve is not usable exactly: not lying in the cutting plane
    (its axis must be z), or degenerate.

    The split points are the circle's own y extrema, ``(cx, cy +- r)`` -- exact,
    and independent of OCC's parametrisation, which is why they can be written
    down rather than evaluated. A full circle needs no parametrisation at all: it
    is the two semicircles between those two points.
    """
    axis = circle.Axis
    if (abs(axis.x) > 1.0e-9 or abs(axis.y) > 1.0e-9
            or abs(abs(axis.z) - 1.0) > 1.0e-9):
        return None
    centre = circle.Center
    cx, cy, r = float(centre.x), float(centre.y), float(circle.Radius)
    if not (r > 0.0):
        return None

    t0, t1 = float(edge.FirstParameter), float(edge.LastParameter)
    if t1 < t0:
        t0, t1 = t1, t0
    if t1 - t0 >= _FULL_TURN - 1.0e-9:
        return [(cy - r, cy + r, cx, cy, r, +1.0),
                (cy - r, cy + r, cx, cy, r, -1.0)]

    # y(t) = cy + r*cos(t - psi): the circle's y extrema sit at t = psi + k*pi,
    # whichever way OCC happened to orient its X axis and normal.
    xd = circle.XAxis
    sign = 1.0 if axis.z > 0.0 else -1.0
    psi = math.atan2(sign * float(xd.x), float(xd.y))
    k_lo = int(math.floor((t0 - psi) / math.pi)) + 1
    k_hi = int(math.ceil((t1 - psi) / math.pi)) - 1

    p_first, p_last = _snapped_ends(edge, circle)
    knots = [(t0, float(p_first.y))]
    for k in range(k_lo, k_hi + 1):
        knots.append((psi + k * math.pi, cy + r if k % 2 == 0 else cy - r))
    knots.append((t1, float(p_last.y)))

    arcs = []
    for (ta, ya), (tb, yb) in zip(knots[:-1], knots[1:]):
        if not tb > ta:
            continue
        # Which half of the circle this piece lies in. Its endpoints cannot
        # answer that (a semicircle has both of them at x == cx), so ask the
        # curve once, midway.
        mid_x = float(circle.value(0.5 * (ta + tb)).x)
        if mid_x == cx:
            return None
        arcs.append((ya, yb, cx, cy, r, 1.0 if mid_x > cx else -1.0))
    return arcs or None


def _analytic_wire(wire):
    """*wire* as an exact :class:`~wavesim_workbench.scanline.AnalyticWire`, or ``None``.

    ``None`` -- fall back to the chord polygon -- for any wire carrying an edge
    that is neither a straight line nor a circular arc, and for one carrying no
    arc at all: a wire of straight lines is *already* exact (``discretize``
    returns its own vertices), and leaving it on the polygon path keeps the
    coarse and subpixel sweeps bit-identical there, along with matplotlib's fill
    convention and the exact axis-aligned-edge tie-break the conformal sampler
    settles a grid-aligned face with.
    """
    import numpy as np

    from wavesim_workbench import scanline

    lines, arcs = [], []
    try:
        edges = wire.Edges
    except Exception:
        return None
    for edge in edges:
        try:
            curve = edge.Curve
            kind = type(curve).__name__
            if kind in ("Line", "LineSegment"):
                p0, p1 = _snapped_ends(edge, curve)
                lines.append((float(p0.x), float(p0.y),
                              float(p1.x), float(p1.y)))
                continue
            if kind in ("Circle", "ArcOfCircle"):
                pieces = _circle_arcs(edge, getattr(curve, "Circle", curve))
                if pieces is None:
                    return None
                arcs.extend(pieces)
                continue
        except Exception:
            return None
        return None
    if not arcs or len(lines) + len(arcs) < 2:
        return None
    return scanline.AnalyticWire(
        np.array(lines, dtype=np.float64).reshape(-1, 4),
        np.array(arcs, dtype=np.float64).reshape(-1, 6))


def _section_polygons(body_shape, z_axis, z, deflection, nudge=0.0):
    """Cross-section of *body_shape* at height *z* as a list of XY wires.

    Cuts the body with the horizontal plane at *z* -- one OCC section per layer
    instead of one ``isInside`` per cell -- and turns each resulting wire into
    either an exact :class:`~wavesim_workbench.scanline.AnalyticWire` (when OCC's cut
    curves are primitives; see :func:`_analytic_wire`) or a polygon with its
    curved edges discretised to chord tolerance *deflection*. Both kinds answer
    the same even-odd question and the samplers below take either. Returns
    ``None`` when the plane misses the solid (no section wires, or none that
    close), so the caller can leave that whole layer empty.

    *nudge* > 0 asks for one retry just off a plane whose section was
    **degenerate** -- nothing at all, or a wire that does not close -- which is
    how a face-coincident or curve-tangent plane is told apart from a genuine
    miss (see :data:`_SLICE_DEAD_BAND`). ``+nudge`` is tried first, so a solid
    resting *on* the plane reports the material it carries; ``-nudge`` then
    catches a top face, where ``+`` is a real miss. An internal horizontal face
    gets the material above it, which is the same tie-break the tangency cases
    already take: a surface counts as covered. Defaults to 0 -- **only the
    conformal sampler passes it**, so the coarse binary sweep and the dielectric
    smoother stay on the plane they were asked for and take its closed wires
    alone. Dropping the open one is not free for them either -- it moves a cell
    whose centre the phantom polygon covered -- but it moves it off an answer
    that was never the body's shape, and their planes are cell *centres*, where
    a surface has no reason to land.
    """
    key = (float(z), float(deflection), float(nudge))
    memo = _BODY_MEMO
    if memo is None or memo.shape is not body_shape or not _is_z_axis(z_axis):
        memo = None
    elif key in memo.planes:
        return memo.planes[key]

    polys = _MISSING
    cache = _ACTIVE_CACHE
    if cache is not None and cache.shape is body_shape and _is_z_axis(z_axis):
        polys = cache.planes.get(key, _MISSING)
    if polys is _MISSING:
        timer = _SECTION_TIMER
        started = time.perf_counter()
        polys = _cut_section(body_shape, z_axis, z, deflection, nudge)
        if timer is not None:
            timer[0] += time.perf_counter() - started
            timer[1] += 1
    if memo is not None:
        memo.planes[key] = polys
    return polys


def _cut_section(body_shape, z_axis, z, deflection, nudge=0.0):
    """:func:`_section_polygons` without the cache: always cuts the plane."""
    import numpy as np

    def _at(zz):
        """``(wires, clean)`` at *zz*: the closed wires, and whether all were.

        An open wire is dropped rather than filled, because a polygon closed by
        the drawing rule instead of by the geometry is the whole-footprint fill
        :data:`_SLICE_DEAD_BAND` describes. ``clean`` is False when one was seen,
        so the caller can prefer another plane over these wires even though
        they are not empty.
        """
        try:
            wires = body_shape.slice(z_axis, zz)
        except Exception:
            return None, False
        if not wires:
            return None, False
        out, clean = [], True
        for w in wires:
            try:
                if not w.isClosed():
                    clean = False
                    continue
            except Exception:
                continue
            exact = _analytic_wire(w)
            if exact is not None:
                out.append(exact)
                continue
            try:
                verts = w.discretize(Deflection=deflection)
            except Exception:
                continue
            if len(verts) < 3:
                continue
            out.append(np.array([(v.x, v.y) for v in verts]))
        return (out or None), clean

    polys, clean = _at(z)
    if (polys is not None and clean) or not nudge:
        return polys
    for zz in (z + nudge, z - nudge):
        retry, retry_clean = _at(zz)
        if retry is not None and retry_clean:
            return retry
    # Neither neighbour is any better: the closed wires of the requested plane
    # are still the best answer available, and are what this returned before the
    # retry existed.
    return polys


# Why the conformal sampler asks for ``on_surface_open`` and nothing else does.
#
# matplotlib's crossing rule -- which this voxeliser reproduces exactly for a
# chord polygon, and promises to keep reproducing -- is half-open in the row
# direction: a sample sitting exactly on a polygon's upper horizontal edge reads
# inside, one on the lower edge reads outside (and likewise across a pair of
# vertical edges, in the column direction). Mirror the geometry and those two
# answers swap, so a body that is its own mirror image does not sample as one.
#
# That bites the conformal fractions specifically, because they are the only
# arrays sampled *on node lines* -- and the grid snapper puts nodes on feature
# extents, so a round conductor's tangent planes land exactly there. Cell
# centres (the staircase and subpixel paths) hit a surface only by coincidence,
# which is why ``pec_mask`` mirrors cleanly on the same geometry that splits
# ``pec_edge_open_x`` 1-against-0.
#
# So the tie-break is opt-in: the conformal sampler resolves an on-surface sample
# to *open*, and every other caller keeps the old answer bit for bit.
#
# Open, not metal, because that is already the contract downstream. A grid-
# aligned conductor surface has always read fully open by these fractions'
# own measure -- ``mode_solver`` says so where it refuses to derive its node mask
# from them ("an edge lying in a grid-aligned surface is fully open by its own
# measure, the run holds it at zero all the same"), and shorting such an edge is
# :func:`wavesim_solver.parts.pec_node_mask`'s job, not this sampler's. So the bug here
# was never the *value*; it was that two mirror-image surfaces got different
# ones. Resolving to open settles the tie on the side everything already
# assumes, and leaves a body's covered fractions exactly where they were
# wherever no sample lands on a surface at all.
#
# An **exact** wire settles its own boundary samples, in every mode: it has no
# seam, so "on this curve" is a mirror-symmetric statement about the geometry
# rather than about which chord a sample fell under, and there is no older answer
# for the coarse sweep to stay bit-compatible with -- the curve itself is new.
# Hence the two loops below take the analytic border unconditionally and the
# polygon one only when asked.
def _layer_inside(body_shape, z_axis, z, pts, deflection, nudge=0.0,
                  on_surface_open=False):
    """Boolean mask of which *pts* (XY, mm) lie inside *body_shape* at height *z*.

    Tests every point at once. XOR-ing the wires applies the even-odd rule, which
    carves holes and handles solids nested inside holes. Returns ``None`` when the
    plane misses the solid. *nudge* is :func:`_section_polygons`'s
    degenerate-plane retry.

    *on_surface_open* drops the samples lying exactly *on* a polygon's
    axis-aligned edge, after the XOR rather than inside it: a point on a hole's
    rim is on that conductor's surface just as much as one on the outer rim, and
    the two must not cancel. An exact wire's on-curve samples are dropped either
    way.

    For the (usual) case of points forming an axis-aligned lattice, prefer
    :func:`_layer_inside_lattice` -- same answer, without sorting the points
    into rows first.
    """
    import numpy as np

    from wavesim_workbench.scanline import (analytic_inside_points,
                                            on_axis_edge_points, points_inside)

    wires = _section_polygons(body_shape, z_axis, z, deflection, nudge)
    if wires is None:
        return None
    inside = np.zeros(len(pts), dtype=bool)
    border = np.zeros(len(pts), dtype=bool)
    for wire in wires:
        if isinstance(wire, np.ndarray):
            inside ^= points_inside(wire, pts)
            if on_surface_open:
                border |= on_axis_edge_points(wire, pts)
            continue
        ins, on_curve = analytic_inside_points(wire, pts)
        inside ^= ins
        border |= on_curve
    return inside & ~border


def _layer_inside_lattice(body_shape, z_axis, z, xs, ys, deflection, nudge=0.0,
                          on_surface_open=False):
    """:func:`_layer_inside` for a lattice of sample points ``xs`` x ``ys``.

    Returns a ``(len(xs), len(ys))`` mask (or ``None``) rather than a flat one --
    the same values a flat call would give for
    ``meshgrid(xs, ys, indexing="ij")``, since
    :func:`wavesim_workbench.scanline.lattice_inside` reproduces matplotlib's crossing
    rule exactly (``tools/check_scanline.py``) and
    :func:`~wavesim_workbench.scanline.analytic_inside` shares its layout. ``xs`` must
    be ascending. *nudge* is :func:`_section_polygons`'s degenerate-plane retry.
    """
    wires = _section_polygons(body_shape, z_axis, z, deflection, nudge)
    if wires is None:
        return None
    return _wires_inside_lattice(wires, xs, ys, on_surface_open)


def _wires_inside_lattice(wires, xs, ys, on_surface_open=False):
    """:func:`_layer_inside_lattice` once the section *wires* are in hand.

    Pure numpy over its arguments -- no OCC and no module state -- which is what
    lets :func:`_lattice_layers` run it on worker threads.
    """
    import numpy as np

    from wavesim_workbench.scanline import analytic_inside, lattice_inside, on_axis_edge

    inside = np.zeros((len(xs), len(ys)), dtype=bool)
    border = np.zeros((len(xs), len(ys)), dtype=bool)
    for wire in wires:
        if isinstance(wire, np.ndarray):
            inside ^= lattice_inside(wire, xs, ys)
            if on_surface_open:
                border |= on_axis_edge(wire, xs, ys)
            continue
        ins, on_curve = analytic_inside(wire, xs, ys)
        inside ^= ins
        border |= on_curve
    return inside & ~border


# Threads answering a prefetched sweep's planes (see :func:`_lattice_layers`).
# The scanline is numpy that mostly releases the GIL, but not all of it, so the
# gain flattens early: measured 2.0x at 4 threads, 2.2x at 8, no better at 15.
_LAYER_THREADS = 8


def _lattice_layers(body_shape, jobs, deflection, nudge=0.0,
                    on_surface_open=False, threaded=False):
    """Yield :func:`_layer_inside_lattice` for each ``(z, xs, ys)`` in *jobs*.

    Results come back in *jobs* order, so a caller's loop consumes them exactly
    where it used to make the call. Serially (the default) each plane is
    answered only when the loop asks for it, so the loop's own progress ticks
    and cancellation interleave with the OCC cuts exactly as before.

    *threaded* is for a sweep whose sections are already prefetched. The
    sections are still looked up here, on the calling thread -- OCC, the plane
    caches and the timers stay single-threaded, and a plane the pool could not
    answer is cut in-process exactly as the serial loop would cut it -- and only
    the pure scanline (:func:`_wires_inside_lattice`) runs on threads, a bounded
    window ahead of the consumer. The same functions on the same inputs, so the
    masks are bit-identical either way.
    """
    z_axis = FreeCAD.Vector(0.0, 0.0, 1.0)
    jobs = list(jobs)
    workers = min(_LAYER_THREADS, os.cpu_count() or 1)
    if not threaded or workers < 2 or len(jobs) < 2:
        for z, xs, ys in jobs:
            yield _layer_inside_lattice(body_shape, z_axis, z, xs, ys,
                                        deflection, nudge, on_surface_open)
        return

    import collections
    from concurrent.futures import ThreadPoolExecutor

    def _answer(wires, xs, ys):
        if wires is None:
            return None
        return _wires_inside_lattice(wires, xs, ys, on_surface_open)

    pending = collections.deque()
    remaining = iter(jobs)

    def _submit(executor):
        for z, xs, ys in remaining:
            wires = _section_polygons(body_shape, z_axis, z, deflection, nudge)
            pending.append(executor.submit(_answer, wires, xs, ys))
            return

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for _ in range(2 * workers):
            _submit(executor)
        while pending:
            result = pending.popleft().result()
            _submit(executor)
            yield result


# --------------------------------------------------------------------------- #
# Subpixel smoothing of dielectric interfaces (see wavesim_workbench.subpixel)
#
# The plain sweep above snaps a material boundary to whole cells (staircasing),
# which drops the FDTD to first-order accuracy off-grid and makes derived
# quantities jump as geometry is nudged by sub-cell amounts. When enabled, a
# dielectric body is instead *fine-sampled* over its bounding-box sub-block and
# reduced to an anisotropic effective permittivity (the diagonal Kottke tensor),
# anti-staircasing the boundary cells. PEC stays binary -- a perfect conductor is
# a hard field constraint, not a material average.
# --------------------------------------------------------------------------- #

def _cell_span(nodes_mm, lo, hi, margin=1):
    """Half-open coarse cell range ``[a, b)`` whose cells overlap ``[lo, hi]``.

    ``nodes_mm`` are the ``N+1`` cell edges (world mm). Grown by *margin* cells on
    each side (so boundary cells keep valid fine-gradient neighbours for the
    normal estimate) and clamped to ``[0, N]``. Works on a non-uniform grid.
    """
    import numpy as np

    ncell = len(nodes_mm) - 1
    left = nodes_mm[:-1]
    right = nodes_mm[1:]
    overlap = np.nonzero((right > lo) & (left < hi))[0]
    if overlap.size == 0:
        # Shape falls between cell edges -- still touch the nearest cell.
        c = int(np.clip(np.searchsorted(nodes_mm, 0.5 * (lo + hi)) - 1,
                        0, ncell - 1))
        return max(0, c - margin), min(ncell, c + 1 + margin)
    a = max(0, int(overlap[0]) - margin)
    b = min(ncell, int(overlap[-1]) + 1 + margin)
    return a, b


def _conformal_span(nodes_mm, lo, hi):
    """:func:`_cell_span` for the conformal sampler: **one cell more** at the top.

    The six fraction arrays are indexed by their cell's *low* node --
    ``pec_edge_open_x[i,j,k]`` is the Ex edge leaving node ``(i,j,k)``, and
    ``pec_face_open_x[i,j,k]`` the Hx face standing on x-node ``i``. So a quantity
    lying in a body's **high-side** surface belongs to the cell just *beyond* that
    surface -- one the body's own bounding box does not overlap. Its low-side twin
    is its own cell's low node and always got written, which made this a mirror
    error of a whole unit rather than a small one: measured 1.0 on
    ``pec_edge_open_x`` at a pin's z tangent planes, one face written and its
    mirror left at the untouched 0.
    A cell past the box costs one node plane and one cell layer per axis and
    writes nothing where the body is absent -- the merge below is a ``maximum``.

    This can only be *landed* on exact section curves. Reaching the high-side
    surface means sampling exactly on it, and a chord polygon answers such a
    sample by which chord it fell under: with the extension on discretised
    circles the axial reference coax went from a clean 0 to a 1.0 mirror error of
    its own (see :func:`_analytic_wire`).
    """
    a, b = _cell_span(nodes_mm, lo, hi, margin=0)
    return a, min(len(nodes_mm) - 1, b + 1)


# Chord tolerance for the subpixel smoother's fine section polygons, as a
# fraction of the finest sub-cell width. Same story as
# :data:`COARSE_CHORD_FRACTION` one level down: the smoother's samples are
# sub-cell centres, and a polygon that is not mirror-symmetric hands mirror
# partners different ``inside`` answers, which Kottke then bakes into an
# asymmetric ``eps_*``. Measured on ``tools/check_mask_symmetry.py``'s graded
# coax, worst mirror mismatch in ``eps_x`` against the fraction:
#
#     0.25 -> 0.0945      0.05 -> 4.4e-16      0.01 -> 4.4e-16     0.0025 -> 4.4e-16
#
# i.e. it collapses to round-off (2 ULP of the Kottke reduction, the floor for a
# float array) by 0.05. 0.0025 keeps 20x margin for a body whose surface happens
# to sit closer to the sub-cell ruler than this coax's does; it costs ~12% of a
# smoothed run's voxelisation time (10.7 -> 12.0 s on the 0.6M-cell coax).
_SUBPIXEL_CHORD_FRACTION = 0.0025


def _cells_to_yee(arrays, pec_mask, nodes_mm, lossy):
    """Turn snapped per-cell materials into per-component Yee values, in place.

    The sweep writes each dielectric body per cell, ``eps_x == eps_y == eps_z``.
    But ``eps_x[i,j,k]`` belongs to the edge at ``(xc[i], y[j], z[k])``, not to
    the cell centre, so a per-cell write puts every component's boundary half a
    cell off along its transverse axes. Here each E-edge component becomes the
    width-weighted mean of the four cells around its edge (eps and sigma) and
    each H-face component the harmonic mean of the two cells across its face
    (mu), **leaving metal cells out** -- what they hold is not a material
    property. An element with only metal around it keeps the value of the cell
    it is indexed by, which is where ``_fill_pec_materials`` puts the
    neighbouring medium on a conformal run. Same rule as the solver's snapped
    placement (``wavesim_solver.materials``).
    """
    import numpy as np

    from wavesim_workbench import subpixel as sp

    widths = [np.diff(np.asarray(n, dtype=np.float64)) for n in nodes_mm]
    free = (~np.asarray(pec_mask, dtype=bool)).astype(np.float64)
    w_E, w_H = sp.yee_fill_fractions_cells(free, widths)

    def edge_mean(vals):
        num, _ = sp.yee_fill_fractions_cells(vals * free, widths)
        return [np.where(w > 0, n_ / np.where(w > 0, w, 1.0), vals)
                for n_, w in zip(num, w_E)]

    for key, val in zip(("eps_x", "eps_y", "eps_z"),
                        edge_mean(np.array(arrays["eps_x"], dtype=np.float64))):
        arrays[key] = val
    if lossy:
        for key, val in zip(SIGMA_KEYS,
                            edge_mean(np.array(arrays[SIGMA_KEYS[0]], dtype=np.float64))):
            arrays[key] = val
    inv_mu = 1.0 / np.array(arrays["mu_x"], dtype=np.float64)
    _, num = sp.yee_fill_fractions_cells(free * inv_mu, widths)
    for d, key in enumerate(("mu_x", "mu_y", "mu_z")):
        arrays[key] = 1.0 / np.where(w_H[d] > 0, num[d] / np.where(w_H[d] > 0, w_H[d], 1.0),
                                     inv_mu)


def _smooth_dielectric_body(arrays, body_shape, eps_r, mu_r,
                            nodes_mm, span, oversample, on_layer=None,
                            sigma_r=0.0, pool=None):
    """Subpixel-smooth one dielectric body into ``eps_x/y/z`` (+ mu, sigma).

    *span* is ``((ia, ib), (ja, jb), (ka, kb))`` -- the half-open coarse sub-block
    covering the body's bbox (plus margin) from :func:`_cell_span`. The body is
    fine-sampled at *oversample* ``(ox, oy, oz)`` sub-cells per coarse cell per
    axis (one OCC section per fine Z sub-layer, matplotlib point-in-polygon over
    the fine XY sub-centres), then reduced with
    :func:`wavesim_workbench.subpixel.reduce_fine_eps` to a diagonal effective tensor.

    The **background** inside the block is the current ``eps_x`` there, so bodies
    compose in placement order (mirrors the solver's repeated
    ``smooth_shape_region`` calls). ``mu_r`` is smoothed like eps, over each H
    component's own box (harmonic for flux crossing the boundary, arithmetic
    along it), and replaces the permeability underneath. ``sigma_r`` is applied
    by volume-fraction averaging -- Kottke's reduction has no conductivity
    analogue that is not frequency-dependent (see :func:`voxelize_materials`); a
    dielectric that majority-covers a cell clears a PEC background. ``on_layer()``
    is called once per fine Z sub-layer (progress + cancellation); a truthy
    return raises :class:`VoxelizationCancelled`.
    """
    import numpy as np

    from wavesim_workbench import subpixel as sp

    nx_mm, ny_mm, nz_mm = nodes_mm
    (ia, ib), (ja, jb), (ka, kb) = span
    os = sp.even_triplet(oversample)
    ox, oy, oz = os

    # One fine lattice of sub-cell centres over cells ia-1 .. ib-1 (one extra
    # cell below the block): every component's Yee box -- primary or dual along
    # each axis, see wavesim_workbench.subpixel -- is read out of it.
    xf = sp.lattice_axis(nx_mm, ox, ia, ib)
    yf = sp.lattice_axis(ny_mm, oy, ja, jb)
    zf = sp.lattice_axis(nz_mm, oz, ka, kb)
    widths = [np.diff(sp.lattice_nodes(n, a_, b_))
              for n, (a_, b_) in zip(nodes_mm, span)]

    # Chord tolerance for the fine section polygons, as a fraction of the
    # smallest fine sub-cell width (:data:`_SUBPIXEL_CHORD_FRACTION`).
    df = min(float(widths[0].min()) / ox, float(widths[1].min()) / oy)
    deflection = max(_SUBPIXEL_CHORD_FRACTION * df, df * 1.0e-6)

    inside_fine = np.zeros((xf.size, yf.size, zf.size), dtype=bool)
    # *pool* cuts the whole fine Z sweep in parallel up front (see _prefetched);
    # it ticks on_layer for those planes itself, so the loop stops ticking.
    with _prefetched(pool, body_shape, [float(z) for z in zf], deflection,
                     0.0, on_layer) as prefetched:
        layers = _lattice_layers(body_shape,
                                 [(float(z), xf, yf) for z in zf],
                                 deflection, threaded=prefetched)
        for kz, layer in enumerate(layers):
            if layer is not None and layer.any():
                inside_fine[:, :, kz] = layer
            if not prefetched and on_layer is not None and on_layer():
                raise VoxelizationCancelled()

    block = (slice(ia, ib), slice(ja, jb), slice(ka, kb))
    # Each eps component: Kottke blend of the body against that component's
    # own current value, over its own Yee box.
    for axis, key in enumerate(("eps_x", "eps_y", "eps_z")):
        f, n2 = sp.component_fill(inside_fine, os, widths, sp.E_DUAL[axis], axis)
        sub = arrays[key][block]
        hit = f > 0
        sub[hit] = sp.kottke_blend(f[hit], n2[hit], float(eps_r), sub[hit])
    for axis, key in enumerate(("mu_x", "mu_y", "mu_z")):
        f, n2 = sp.component_fill(inside_fine, os, widths, sp.H_DUAL[axis], axis)
        sub = arrays[key][block]
        hit = f > 0
        sub[hit] = sp.kottke_blend(f[hit], n2[hit], float(mu_r), sub[hit])
    # Conductivity, when this run carries any. Unconditional once the arrays
    # exist, like mu: a lossless body must blend the background's conductivity
    # *down* over its own boxes, and skipping the write would leave a lossy
    # background standing inside it.
    if SIGMA_KEYS[0] in arrays:
        for axis, key in enumerate(SIGMA_KEYS):
            f, _ = sp.component_fill(inside_fine, os, widths, sp.E_DUAL[axis])
            sub = arrays[key][block]
            sub[...] = f * float(sigma_r) + (1.0 - f) * sub

    frac, _ = sp.component_fill(inside_fine, os, widths, (False, False, False))
    # A dielectric body clears a PEC background where it majority-covers a cell
    # (matching the coarse centre-inside rule to within half a cell).
    covered = frac >= 0.5
    if covered.any():
        sub = arrays["pec_mask"][ia:ib, ja:jb, ka:kb]
        sub[covered] = False
        # ...and the part label with it. A name identifies a conductor, it does
        # not create one, so a label left standing on a cell that is no longer
        # metal describes something the field solver cannot see -- which the
        # solver refuses outright. Found by a coax, where the dielectric annulus
        # majority-covers the conductors' own boundary cells.
        part = arrays.get("pec_id")
        if part is not None:
            part[ia:ib, ja:jb, ka:kb][covered] = 0


# --------------------------------------------------------------------------- #
# Conformal (Dey-Mittra / PBA) PEC open fractions
#
# A staircased conductor is only first-order accurate and, on the reference
# coax's waveguide port, reads Z0 14% high and leaves a parasitic TE11 mode rattling
# between the ports forever. The cure is to let the solver's Faraday
# contour integrate the *cut* geometry, which needs six dimensionless arrays: the
# fraction of each Yee E edge, and of each Yee H face, that is NOT inside metal.
#
# The geometric conventions are the solver's (``wavesim_solver.grid.FDTDGrid``), and
# there is exactly one definition of them across the process boundary:
#
#   pec_edge_open_x[i,j,k]  the Ex edge, node (i,j,k) -> (i+1,j,k)
#   pec_face_open_z[i,j,k]  the Hz face, nodes (i..i+1, j..j+1) at z-node k
#
# Fractions, not metres: the solver multiplies by its own spacing arrays, so the
# contract survives a graded grid.
# --------------------------------------------------------------------------- #

# The six ``materials.npz`` keys, in the order ``set_material_arrays`` takes them.
CONFORMAL_KEYS = (
    "pec_edge_open_x", "pec_edge_open_y", "pec_edge_open_z",
    "pec_face_open_x", "pec_face_open_y", "pec_face_open_z",
)

# Sub-samples per coarse cell per axis when measuring the open fractions. Higher
# than the subpixel smoother's 4 because an *edge* fraction is a mean of exactly
# this many samples, so it is quantised to 1/oversample -- the quantity the whole
# effort exists to resolve. The cost is not the cube of it (see
# :func:`_conformal_pec_body`: only the node planes carry a full 2D sub-block).
CONFORMAL_OVERSAMPLE = 8

# Chord tolerance for the conformal sampler's section polygons, as a fraction of
# the finest **sub-cell** width -- so with :data:`CONFORMAL_OVERSAMPLE` = 8 it is
# ~0.6% of a coarse cell. It exists because a polygon's radius error would
# otherwise sit straight on top of the fractions and cap the accuracy conformal
# PEC buys.
#
# Tightened from 0.05 for the same mirror-symmetry reason as
# :data:`COARSE_CHORD_FRACTION` -- averaging over ``oversample`` samples softens
# a polygon slip but does not cancel it, and a fraction array with a dipole
# moment feeds the mode solver and the H update directly. Measured on
# ``tools/check_mask_symmetry.py``'s graded coax, worst mirror mismatch across
# the six arrays:
#
#     0.05 -> 0.125 (one whole sample in 8, on pec_edge_open_x)
#     0.01 -> 0      0.0025 -> 0      0.0005 -> 0
#
# A uniform grid can hide this completely: on the 1 mm coax of the port
# investigation all six arrays were symmetric at 0.05, and only the graded case
# exposed it. Costs ~9% of a conformal run's voxelisation time (46.8 -> 51.0 s on
# the 0.6M-cell coax) and slightly *improves* the fractions against the closed
# form (``tools/check_conformal_fractions.py``: max edge error 0.0666 -> 0.0613,
# all-six rms 0.0181 -> 0.0180 at oversample 8).
_CONFORMAL_CHORD_FRACTION = 0.0025


def _interleaved_block(nodes_mm, os_, a, b):
    """Sample coordinates for cells ``[a, b)``: ``(n, os_+1)``, node first.

    Column 0 of row ``c`` is the coordinate of node ``a + c`` (the cell's low
    edge); columns ``1..os_`` are the centres of its ``os_`` equal sub-intervals.

    The two kinds of point are carried on one lattice because the six reductions
    need both and need them *consistent*: an edge fraction is sub-centres along
    the edge's own axis but exactly **on** nodes across it. That is why
    :func:`wavesim_workbench.subpixel.fine_axis` cannot serve here -- it places every
    sample at a sub-centre, and no sub-centre is ever a node.
    """
    import numpy as np

    nodes = np.asarray(nodes_mm, dtype=np.float64)
    left = nodes[a:b]
    width = nodes[a + 1:b + 1] - left
    frac = np.concatenate([[0.0], (np.arange(os_) + 0.5) / os_])
    return left[:, None] + frac[None, :] * width[:, None]


def _dilate_band(mask):
    """*mask* OR-ed with itself shifted +-1 cell along each axis (clamped)."""

    out = mask.copy()
    for ax in range(3):
        if mask.shape[ax] < 2:
            continue
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[ax] = slice(0, -1)
        hi[ax] = slice(1, None)
        out[tuple(lo)] |= mask[tuple(hi)]
        out[tuple(hi)] |= mask[tuple(lo)]
    return out


# The band's sample points are a *subset* of a lattice, not a lattice: only the
# cells straddling the surface are sampled. Testing them on the smallest lattice
# containing them (the band's occupied rows x its occupied columns) and gathering
# the wanted cells back is far cheaper anyway, because the scanline's cost barely
# depends on how many points it answers -- but only while the containing lattice
# stays comparable to the band. It does for a compact cross-section; for a long
# diagonal conductor the enclosing lattice is quadratic in the band, and past this
# ratio the flat point-list path (:func:`wavesim_workbench.scanline.points_inside`)
# is the better of the two.
_BAND_LATTICE_MAX_WASTE = 12.0


def _band_lattice(ii, jj, xb, yb):
    """Smallest sample lattice containing band cells ``(ii, jj)``, or ``None``.

    Returns ``(xs, ys, mi, mj)``: the ascending sample coordinates of the
    occupied cell columns/rows (each cell contributing its node + sub-centres),
    and the index of each band cell within them, so a
    ``(len(ui), os_+1, len(uj), os_+1)`` view of the lattice result gathers back
    to one ``(n, os_+1, os_+1)`` sub-block per band cell. ``None`` asks the caller
    to use the flat path -- see :data:`_BAND_LATTICE_MAX_WASTE`.
    """
    import numpy as np

    ui = np.unique(ii)
    uj = np.unique(jj)
    if ui.size * uj.size > _BAND_LATTICE_MAX_WASTE * ii.size:
        return None
    return (xb[ui].ravel(), yb[uj].ravel(),
            np.searchsorted(ui, ii), np.searchsorted(uj, jj))


def _band_view(grid, lat, os_):
    """Per-band-cell ``(n, os_+1, os_+1)`` occupancy from a band-lattice mask.

    *grid* is the plane's :func:`_layer_inside_lattice` answer over *lat*
    (:func:`_band_lattice`'s tuple), or ``None`` when the plane misses the solid.
    """
    if grid is None:
        return None
    xs, ys, mi, mj = lat
    view = grid.reshape(xs.size // (os_ + 1), os_ + 1,
                        ys.size // (os_ + 1), os_ + 1)
    return view[mi, :, mj, :]


def _band_blocks_flat(body_shape, z_axis, z, xs, ys, os_, deflection, nudge=0.0):
    """The flat fallback for a band lattice :func:`_band_lattice` declined.

    *xs*/*ys* are the ``(n, os_+1)`` per-cell sample coordinates.
    """
    import numpy as np

    px = np.repeat(xs, os_ + 1, axis=1)
    py = np.tile(ys, (1, os_ + 1))
    flat = _layer_inside(body_shape, z_axis, z,
                         np.column_stack([px.ravel(), py.ravel()]), deflection,
                         nudge, on_surface_open=True)
    if flat is None:
        return None
    return flat.reshape(xs.shape[0], os_ + 1, os_ + 1)


def _conformal_pec_body(covered, body_shape, nodes_mm, span, os_, on_layer=None,
                        pool=None):
    """Accumulate one PEC body's **covered** fractions into the six arrays.

    *covered* holds the six ``(Nx, Ny, Nz)`` float arrays of covered (not open)
    fraction; this body is merged in with a per-element ``maximum``. That is
    exact for conductors that do not overlap -- the normal case, and the only one
    with a well-posed answer -- and under-covers an edge shared by two
    *overlapping* PEC solids, since a maximum is not a union. Fusing the solids
    first would be exact and is a BREP boolean of unbounded cost, so it is not
    done; a model that needs it should fuse in CAD.

    *span* is ``((ia, ib), (ja, jb), (ka, kb))`` from :func:`_conformal_span` --
    the half-open coarse block covering the body's bounding box, plus the one cell
    per axis that carries the body's high-side surface.

    Two passes:

    1. **Node lattice** (``nk+1`` sections). A coarse cell whose eight corner
       nodes agree is settled with no further work: all-inside contributes 1 to
       all six fractions, all-outside contributes 0. Only *mixed* cells --
       dilated one cell, so a surface passing between two corner samples is still
       caught -- reach the fine pass. This is what keeps a PEC-heavy model
       affordable; without it every conductor cell would be fine-sampled.
       A feature thinner than a cell can slip the band entirely, which is the
       sub-cell conductor the formulation cannot represent anyway.

    2. **Fine lattice**, band cells only. Deliberately *not* the full
       ``(os+1)^3`` block: which samples a plane needs depends on whether its z
       coordinate is a node or a sub-centre.

       - a **z-node** plane carries the three quantities with no z sub-sampling
         (``edge_x``, ``edge_y``, ``face_z``) and needs the whole ``(os+1)^2``
         xy block;
       - a **z-sub** plane carries the other three (``edge_z``, ``face_x``,
         ``face_y``), every one of which is at a node in x or in y, so it needs
         only the ``2*os+1`` point *cross* through the cell's low corner.

       That is ``~3*os^2`` samples per cell rather than ``os^3``.

       Band cells are scattered, so their samples are a subset of a lattice
       rather than one. :func:`_band_lattice` supplies the smallest lattice
       containing them, which :func:`_layer_inside_lattice` answers in one
       scanline pass and the caller gathers back per cell -- cheap enough that a
       z-sub plane takes the whole sub-block and slices its cross out of it.
       When that enclosing lattice would be much larger than the band itself the
       helper declines and the original per-cell flat sampling runs instead; both
       produce the same arrays.

    ``on_layer()`` is called once per OCC section (progress + cancellation); a
    truthy return raises :class:`VoxelizationCancelled`.

    *pool* is an optional :class:`wavesim_workbench.sectionpool.SectionPool`. Both
    passes know their whole plane list before they start looping -- pass 2's as
    soon as the band exists -- so each is prefetched in one parallel batch and
    the loops below then read cut polygons instead of cutting them. The pool
    ticks *on_layer* itself for the planes it cuts, which is why the loops stop
    ticking while it is in use.
    """
    import numpy as np

    nx_mm, ny_mm, nz_mm = nodes_mm
    (ia, ib), (ja, jb), (ka, kb) = span
    ni, nj, nk = ib - ia, jb - ja, kb - ka
    if ni <= 0 or nj <= 0 or nk <= 0:
        return

    xb = _interleaved_block(nx_mm, os_, ia, ib)          # (ni, os_+1)
    yb = _interleaved_block(ny_mm, os_, ja, jb)
    zb = _interleaved_block(nz_mm, os_, ka, kb)

    # Chord tolerance from the finest in-plane sub-cell in this block (see
    # _CONFORMAL_CHORD_FRACTION).
    def _min_sub(nodes, a, b):
        w = np.diff(nodes[a:b + 1])
        return (float(w.min()) / os_) if w.size else 1.0

    df = min(_min_sub(nx_mm, ia, ib), _min_sub(ny_mm, ja, jb))
    deflection = max(_CONFORMAL_CHORD_FRACTION * df, df * 1.0e-6)

    # Retry distance for a section plane that lands on a planar face of the body.
    # A conductor spanning the domain puts its end faces on node planes, and this
    # sampler is the only one that sections *on* node planes at all.
    nudge = _section_nudge(body_shape, _min_sub(nz_mm, ka, kb))

    Z_AXIS = FreeCAD.Vector(0.0, 0.0, 1.0)

    # False while a prefetch has already counted this pass's planes against the
    # progress total -- ticking again would double-count every section.
    counted = [True]

    def _tick():
        if not counted[0]:
            return
        if on_layer is not None and on_layer():
            raise VoxelizationCancelled()

    # ---------------- pass 1: node lattice -> the surface band -------------- #
    xn, yn, zn = nx_mm[ia:ib + 1], ny_mm[ja:jb + 1], nz_mm[ka:kb + 1]
    node_in = np.zeros((ni + 1, nj + 1, nk + 1), dtype=bool)
    with _prefetched(pool, body_shape, [float(z) for z in zn],
                     deflection, nudge, on_layer) as prefetched:
        counted[0] = not prefetched
        # Same on-surface tie-break as the fine pass below -- this lattice is
        # the node lattice, the one the snapper lands on conductor surfaces,
        # and the two passes have to agree or the band boundary would be
        # decided one way and its fractions the other.
        layers = _lattice_layers(body_shape,
                                 [(float(z), xn, yn) for z in zn],
                                 deflection, nudge, on_surface_open=True,
                                 threaded=prefetched)
        for kk, layer in enumerate(layers):
            if layer is not None and layer.any():
                node_in[:, :, kk] = layer
            _tick()
    counted[0] = True

    c = node_in
    corners = (c[:-1, :-1, :-1], c[1:, :-1, :-1], c[:-1, 1:, :-1], c[1:, 1:, :-1],
               c[:-1, :-1, 1:], c[1:, :-1, 1:], c[:-1, 1:, 1:], c[1:, 1:, 1:])
    all_in = corners[0].copy()
    any_in = corners[0].copy()
    for arr in corners[1:]:
        all_in &= arr
        any_in |= arr
    band = _dilate_band(any_in & ~all_in)

    # A settled cell is fully covered exactly when all eight corners are inside;
    # band cells are overwritten below.
    local = {key: all_in.astype(np.float64) for key in CONFORMAL_KEYS}

    # ---------------- pass 2: fine lattice over the band ------------------- #
    bi, bj, bk = np.nonzero(band)
    if bi.size:
        layers = np.unique(bk)
        # Every plane this pass will cut, known now that the band exists: one
        # z-node plane plus os_ z-sub planes per occupied cell layer.
        planes = []
        for k in layers:
            planes.append(float(zb[k, 0]))
            planes.extend(float(zb[k, m + 1]) for m in range(os_))
        with _prefetched(pool, body_shape, planes, deflection, nudge,
                         on_layer) as prefetched:
            counted[0] = not prefetched
            # Each layer's band lattice is known now, so every lattice-path
            # plane can be queued in the order the loop below consumes it.
            per_layer, jobs = [], []
            for k in layers:
                sel = bk == k
                ii, jj = bi[sel], bj[sel]
                lat = _band_lattice(ii, jj, xb, yb)
                per_layer.append((k, ii, jj, lat))
                if lat is not None:
                    jobs.extend((float(zb[k, m]), lat[0], lat[1])
                                for m in range(os_ + 1))
            grids = _lattice_layers(body_shape, jobs, deflection, nudge,
                                    on_surface_open=True, threaded=prefetched)
            for k, ii, jj, lat in per_layer:
                xs, ys = xb[ii], yb[jj]                  # (n, os_+1) each
                n = ii.size

                # z-node plane: the full (os_+1)^2 xy sub-block per cell.
                layer = (_band_view(next(grids), lat, os_)
                         if lat is not None else
                         _band_blocks_flat(body_shape, Z_AXIS, float(zb[k, 0]),
                                           xs, ys, os_, deflection, nudge))
                _tick()
                blk = (np.zeros((n, os_ + 1, os_ + 1), dtype=bool)
                       if layer is None else layer)
                local["pec_edge_open_x"][ii, jj, k] = blk[:, 1:, 0].mean(axis=1)
                local["pec_edge_open_y"][ii, jj, k] = blk[:, 0, 1:].mean(axis=1)
                local["pec_face_open_z"][ii, jj, k] = (
                    blk[:, 1:, 1:].mean(axis=(1, 2)))

                # z-sub planes: only the 2*os_+1 point cross through the low
                # corner is needed -- [0] node/node, [1:1+os_] x-node/y-sub,
                # [1+os_:] x-sub/y-node. The flat path samples exactly that; the
                # lattice path answers the whole sub-block for the same work and
                # slices it.
                if lat is None:
                    px = np.concatenate([xs[:, :1],
                                         np.repeat(xs[:, :1], os_, axis=1),
                                         xs[:, 1:]], axis=1)
                    py = np.concatenate([ys[:, :1], ys[:, 1:],
                                         np.repeat(ys[:, :1], os_, axis=1)],
                                        axis=1)
                    cross_pts = np.column_stack([px.ravel(), py.ravel()])
                cross = np.zeros((n, os_, 1 + 2 * os_), dtype=bool)
                for m in range(os_):
                    z = float(zb[k, m + 1])
                    if lat is None:
                        layer = _layer_inside(body_shape, Z_AXIS, z,
                                              cross_pts, deflection, nudge,
                                              on_surface_open=True)
                        _tick()
                        if layer is not None and layer.any():
                            cross[:, m, :] = layer.reshape(n, 1 + 2 * os_)
                        continue
                    sub = _band_view(next(grids), lat, os_)
                    _tick()
                    if sub is not None and sub.any():
                        cross[:, m, 0] = sub[:, 0, 0]
                        cross[:, m, 1:1 + os_] = sub[:, 0, 1:]
                        cross[:, m, 1 + os_:] = sub[:, 1:, 0]
                local["pec_edge_open_z"][ii, jj, k] = cross[:, :, 0].mean(axis=1)
                local["pec_face_open_x"][ii, jj, k] = (
                    cross[:, :, 1:1 + os_].mean(axis=(1, 2)))
                local["pec_face_open_y"][ii, jj, k] = (
                    cross[:, :, 1 + os_:].mean(axis=(1, 2)))
        counted[0] = True

    for key in CONFORMAL_KEYS:
        target = covered[key][ia:ib, ja:jb, ka:kb]
        np.maximum(target, local[key], out=target)


def conformal_layer_estimate(nk, os_):
    """Upper bound on the OCC sections :func:`_conformal_pec_body` will cut.

    ``nk + 1`` node planes always, plus ``1 + os_`` per cell layer that turns out
    to hold a band cell. The band is unknown until the first pass has run, so
    this over-counts for a body whose surface does not reach every layer -- a
    progress bar that finishes early rather than one that overruns.
    """
    return (nk + 1) + nk * (1 + os_)


# Face-neighbour directions, in the fixed order :func:`_fill_pec_materials`
# consults them: ``(axis, step)``.
_FILL_DIRS = ((0, -1), (0, +1), (1, -1), (1, +1), (2, -1), (2, +1))


def _fill_pec_materials(arrays, pec_mask, keys):
    """Give each conductor cell the material of the open medium beside it.

    A PEC cell carries no meaningful eps/mu/sigma -- nothing propagates inside
    metal -- so the sweep above simply leaves the *background* value there. On
    the **staircase** path that is invisible: ``build_pec_edge_masks`` dilates,
    holding every edge that touches a metal cell at zero, so no live edge ever
    reads it.

    Conformal PEC removes that dilation on purpose (plan S3): an edge is zeroed
    by its **own** open length, so the edges running just outside a conductor
    stay alive and carry the field. Each of them reads its material from the cell
    it is *indexed* by -- and for an edge on the low-index side of a surface that
    is the cell whose centre sits in the metal. The error is therefore one-sided:
    on the reference coax the live edges hugging one side of each conductor read
    eps_r = 1 while their mirror partners read the fill's 2.3.

    That is enough to break the waveguide port. With eps non-uniform over the live
    edge set the mode's e-hat stops being a null vector of the FDTD's own
    transverse curl at the conductor-adjacent **free** nodes (measured: residual
    0.46 of scale at 18 nodes, against 5e-15 when eps is uniform there), so the
    port's impedance sheet deposits a static field on its own plane every step
    with nothing to restore it. Measured end to end on
    ``results/coaxial_line`` (19x19x101, eps_r = 2.3, Gaussian drive):

    ======================================  ==============  ==============
    conductor cells carry                   port residual   line DC current
    ======================================  ==============  ==============
    the background eps (before)              -8.6 dB         -26 dB
    the surrounding medium (this function)  -104 dB         -158 dB
    ======================================  ==============  ==============

    Z0 and eps_eff do not move: the mode solver already applies this rule for
    itself (the solver gives a face straddling the surface the eps of the face
    *outward*), which is exactly why the port's Z0 was right while the run it
    presented was not. Filling here makes the FDTD read the same material the
    mode solve assumed, in the one place they disagreed.

    The fill walks outward from the open medium one cell per pass and stops as
    soon as every cell a live element can read from has been reached -- a PEC
    cell that still owns an open Yee edge or face. Metal deeper than that keeps
    the background value, because every one of its edges and faces is fully
    covered and nothing reads it. On the reference coax that is 6 passes over
    36k cells; the frontier shrinks every pass, so a thick conductor costs
    roughly its own volume once, not its volume per pass.
    Ties are broken by the fixed direction order of :data:`_FILL_DIRS` so the
    result is deterministic; where two media meet on a conductor surface the
    cell can only carry one of them, and either is a defensible answer for a
    cell that is metal in the first place.

    Returns the number of cells filled.
    """
    import numpy as np

    open_any = np.zeros(pec_mask.shape, dtype=bool)
    for key in CONFORMAL_KEYS:
        open_any |= arrays[key] > 0.0
    needed = pec_mask & open_any
    if not needed.any():
        return 0

    unknown = pec_mask.copy()
    filled = 0
    while True:
        known = ~unknown
        took = np.zeros_like(unknown)
        for axis, step in _FILL_DIRS:
            dst = [slice(None)] * 3
            src = [slice(None)] * 3
            if step > 0:
                dst[axis], src[axis] = slice(0, -1), slice(1, None)
            else:
                dst[axis], src[axis] = slice(1, None), slice(0, -1)
            dst, src = tuple(dst), tuple(src)
            # ``known`` is sampled once per pass, so a cell filled earlier in
            # this same pass cannot donate -- which keeps the fill a proper
            # breadth-first walk outward from the open medium.
            take = unknown[dst] & known[src] & ~took[dst]
            if not take.any():
                continue
            for key in keys:
                a = arrays[key]
                a[dst][take] = a[src][take]
            took[dst] |= take
        if not took.any():
            break               # metal with no open medium anywhere beside it
        unknown &= ~took
        filled += int(np.count_nonzero(took))
        if not (unknown & needed).any():
            break
    return filled


def voxelize_materials(materials, cell_size_m,
                       spacing_lo_m=(0.0, 0.0, 0.0), spacing_hi_m=(0.0, 0.0, 0.0),
                       pad_lo=(8, 8, 8), pad_hi=(8, 8, 8),
                       extra_points_mm=(), extra_axis_offsets=(),
                       bg_eps=1.0, bg_mu=1.0, bg_pec=False, bg_sigma=0.0,
                       nodes_m=None, subpixel=False, oversample=4,
                       conformal=False, conformal_oversample=None,
                       conductor_names=None, ms_conductor_bodies=None,
                       max_total_cells=10_000_000, progress=None):
    """Voxelise *materials* onto a regular grid bounding all their bodies.

    Parameters
    ----------
    materials : list
        Material document objects (see :mod:`wavesim_workbench.materials`).
    cell_size_m : tuple
        ``(dx, dy, dz)`` cell sizes in metres, taken from the Grid object. There
        is intentionally no auto-chosen default: the cell size is a deliberate
        user decision, so the caller must supply one (see
        :func:`build_job_from_document`, which refuses to run without a Grid).
    spacing_lo_m, spacing_hi_m : tuple of float
        Background gap (metres) added outside the material bounds on the low/high
        side of x, y, z. From the Domain object's per-face ``Spacing*``
        properties (all zero with no domain). This is the whole extent: the
        absorber is taken out of the inside of it, so the gap is also what buys
        clearance between the geometry and the PML -- and a zero gap deliberately
        hands the geometry to the absorber, which is how a body is carried out to
        infinity.
    pad_lo, pad_hi : tuple of int
        Per-axis PML depth in cells at the low/high face of x, y, z, taken from
        **inside** the box (they add no extent, only a floor of
        ``pad_lo + pad_hi + 1`` cells per axis). From the Domain's per-face
        boundary settings; 8 cells all round without a Domain.
    extra_points_mm : iterable of (x, y, z)
        Extra world-mm points the grid must contain (the source positions). The
        bounding box is grown to include them so a source outside the material
        bounds still lands inside the grid, matching the auto-enlarged domain.
    extra_axis_offsets : iterable of (axis, value_mm)
        Single-axis constraints the grid must contain (snapshot slice offsets,
        which only bound their normal axis). Grows the box on that axis only.
    nodes_m : tuple of array, optional
        Explicit per-axis node coordinates ``(x, y, z)`` in **world metres**
        (strictly increasing, absorber cells included) from the Domain's graded
        grid. When given, the grid extent/cell centres come from these directly
        and *cell_size_m*/*spacing_**/*pad_lo*/*pad_hi*/*extra_** are ignored (the
        node arrays already bake them in). When ``None`` (the uniform default),
        a regular grid is derived from *cell_size_m* + the bounds, exactly as
        before. Cell centres are always ``0.5*(nodes[:-1]+nodes[1:])``, so the
        two paths coincide bit-for-bit on a uniform grid.
    subpixel : bool
        When True, each **dielectric** body is placed with subpixel smoothing:
        its boundary cells receive the anisotropic effective permittivity from
        :func:`wavesim_workbench.subpixel.reduce_fine_eps` instead of being snapped to
        whole cells (anti-staircasing; ~2nd-order accuracy; smooth variation with
        geometry). PEC bodies are unaffected (a hard field constraint, not a
        material average). When False (default) every body is snapped to whole
        cells, and each Yee component then takes the mean of the cells around its
        own position (see :func:`_cells_to_yee`).

        A **lossy** body's conductivity is smoothed by plain volume fraction
        (``frac*sigma + (1-frac)*background``), the same rule ``mu_r`` already
        takes, not by Kottke's tensor -- that reduction is derived for a real
        permittivity, and conductivity is the imaginary part of
        ``eps~ = eps - j*sigma/(w*eps0)``, so its correct smoothing is
        frequency-dependent and a real (eps, sigma) pair cannot carry it. The
        volume fraction is the standard approximation and keeps the boundary
        cell consistent with its own smoothed eps; the exact treatment would be
        a dispersive material model.
    oversample : int or (int, int, int)
        Sub-samples per cell per axis used when ``subpixel=True`` (default 4).
        Higher is more accurate but costs ``O(oversample^3)`` setup memory/time
        per body's bounding box.
    conformal : bool
        When True, each **PEC** body additionally contributes to the six
        conformal open-fraction arrays (:data:`CONFORMAL_KEYS`), which let the
        solver's Faraday contour integrate the cut geometry instead of a
        staircase. The arrays are returned only if some face is genuinely *cut*
        (a fraction strictly between 0 and 1); an axis-aligned model that lands
        on cell edges emits nothing and runs the untouched staircase path. A PEC
        **background** material disables it outright -- a solid-metal domain has
        no cut geometry, and the "a dielectric clears a PEC background where it
        majority-covers a cell" rule has no conformal analogue. ``pec_mask`` is
        produced exactly as before either way.
    conformal_oversample : int, optional
        Sub-samples per coarse cell per axis for the conformal fractions
        (default :data:`CONFORMAL_OVERSAMPLE`). An edge fraction is the mean of
        this many samples, so it is quantised to ``1/conformal_oversample``.
    ms_conductor_bodies : list of str, optional
        Magnetostatic mode only: the ``Name`` of every body whose material
        carries a DC Current Port's DC current (see
        :func:`wavesim_workbench.materials.ms_carries_current`). When given, the
        arrays gain an ``ms_conductor`` cell mask, true where one of these
        bodies is the last to write its cells, and those bodies are
        staircased rather than subpixel-smoothed, so the mask and their sigma
        describe the same cells. ``None`` (every other mode) adds nothing.
    conductor_names : dict, optional
        ``{body.Name: "part label"}`` for the PEC bodies an **electrostatic** run
        must be able to address individually. Passing it adds a ``pec_id``
        integer array to the returned arrays (the part owning each conductor
        cell, 0 = unnamed metal) and a ``pec_names`` map to the result. Omitting
        it (the default) allocates neither, so a full-wave ``materials.npz`` is
        exactly what it always was -- the FDTD path has no use for a conductor's
        identity, a perfect conductor being a boundary condition rather than a
        thing with a name.
    bg_eps, bg_mu, bg_pec, bg_sigma : float / float / bool / float
        The background medium filling every "empty" voxel -- the
        eps/mu/PEC/conductivity of the Domain's chosen background Material
        (vacuum: ``1.0, 1.0, False, 0.0``). The arrays start filled with these;
        bodies overwrite the cells they cover.
    max_total_cells : int
        Guard against an accidentally huge grid; raises ``ValueError`` above it.
    progress : callable, optional
        ``progress(done, total)`` called after each Z-layer of the section sweep,
        where the units are body cross-section planes processed. Return truthy to
        abort, which raises :class:`VoxelizationCancelled`.

    Returns
    -------
    dict
        ``arrays``  : the six ``eps``/``mu`` arrays + ``pec_mask`` (numpy), plus
                      the six :data:`CONFORMAL_KEYS` arrays when *conformal* is
                      on and the geometry actually cuts a face, plus the three
                      :data:`SIGMA_KEYS` arrays when any material (or the
                      background) is lossy. All three or none: the solver takes
                      them together, and a partial set would leave one field
                      component undamped. A model with no conductivity anywhere
                      emits none, and runs the untouched one-coefficient E
                      update.
        ``grid``    : ``{Nx, Ny, Nz, dx, dy, dz}`` with spacings in metres.
        ``origin_m``: domain min corner in FreeCAD world metres.
        ``counts``  : ``{dielectric_cells, pec_cells, pec_material_cells}`` for
                      a quick sanity check, plus ``{lossy_cells, max_sigma}``
                      when anything is lossy, ``{unnamed_pec_cells,
                      named_conductors}`` when ``conductor_names`` was given,
                      and ``{cut_faces, min_open_face}`` for a conformal run.
                      ``min_open_face`` is worth watching: the solver's
                      small-cut stability threshold clamps every face below it,
                      and a run whose smallest open face is far under the
                      threshold is the case that has been measured to diverge.
    """
    import numpy as np

    entries = _gather(materials)
    if not entries:
        raise ValueError("No solid bodies are assigned to any material.")

    # Per-axis node coordinates (world mm) spanning the whole grid, absorber
    # cells included. Either
    # supplied explicitly (the Domain's graded grid) or derived as a uniform grid
    # bounding the geometry + extras. Both then share one centre-based sweep.
    if nodes_m is not None:
        nodes_mm = tuple(
            np.ascontiguousarray(a, dtype=np.float64) * _MM_PER_M for a in nodes_m
        )
    else:
        bbox = _expand_bbox_points(_combined_bbox(entries), extra_points_mm)
        bbox = _expand_bbox_axis(bbox, extra_axis_offsets)
        dx_mm, dy_mm, dz_mm = (c * _MM_PER_M for c in cell_size_m)
        (Nx, Ny, Nz), (ox, oy, oz) = _grid_extent(
            bbox, (dx_mm, dy_mm, dz_mm),
            tuple(s * _MM_PER_M for s in spacing_lo_m),
            tuple(s * _MM_PER_M for s in spacing_hi_m),
            pad_lo, pad_hi,
        )
        nodes_mm = (
            ox + np.arange(Nx + 1) * dx_mm,
            oy + np.arange(Ny + 1) * dy_mm,
            oz + np.arange(Nz + 1) * dz_mm,
        )

    nx_mm, ny_mm, nz_mm = nodes_mm
    Nx, Ny, Nz = nx_mm.size - 1, ny_mm.size - 1, nz_mm.size - 1
    ox, oy, oz = float(nx_mm[0]), float(ny_mm[0]), float(nz_mm[0])
    # Representative scalar spacings: the constant cell size on a uniform grid,
    # the minimum width on a graded one (matching the solver's scalar grid.dx).
    dx_mm = float(np.diff(nx_mm).min())
    dy_mm = float(np.diff(ny_mm).min())
    dz_mm = float(np.diff(nz_mm).min())

    total = Nx * Ny * Nz
    if total > max_total_cells:
        raise ValueError(
            "Voxel grid too large: {}x{}x{} = {:,} cells (limit {:,}). "
            "Use a coarser grid or smaller geometry.".format(
                Nx, Ny, Nz, total, max_total_cells
            )
        )

    shape = (Nx, Ny, Nz)
    # Start every voxel as the background medium; bodies overwrite their cells.
    # eps/mu are per-axis (diagonal) from the outset so subpixel smoothing can
    # make boundary cells anisotropic; with smoothing off the three stay equal
    # (bit-for-bit the old single-array behaviour).
    eps_x = np.full(shape, float(bg_eps), dtype=np.float64)
    eps_y = np.full(shape, float(bg_eps), dtype=np.float64)
    eps_z = np.full(shape, float(bg_eps), dtype=np.float64)
    mu_x = np.full(shape, float(bg_mu), dtype=np.float64)
    mu_y = np.full(shape, float(bg_mu), dtype=np.float64)
    mu_z = np.full(shape, float(bg_mu), dtype=np.float64)
    pec_mask = np.full(shape, bool(bg_pec), dtype=bool)
    arrays = {
        "eps_x": eps_x, "eps_y": eps_y, "eps_z": eps_z,
        "mu_x": mu_x, "mu_y": mu_y, "mu_z": mu_z,
        "pec_mask": pec_mask,
    }

    # Conductivity, allocated only when something in the model is actually
    # lossy. Absent arrays are not the same as all-zero ones: they select the
    # solver's one-coefficient E update, which cannot differ from a lossless run
    # because it is the same code (all-zero arrays are bit-identical too, but
    # cost three array reads per E component per step for nothing).
    bg_sigma = max(0.0, float(bg_sigma))
    lossy = bg_sigma > 0.0 or any(entry[4] > 0.0 for entry in entries)
    if lossy:
        for key in SIGMA_KEYS:
            arrays[key] = np.full(shape, bg_sigma, dtype=np.float64)
    sigma_arrays = [arrays[key] for key in SIGMA_KEYS] if lossy else []

    # Named PEC parts: an integer label per conductor cell (0 = unnamed metal),
    # so the electrostatic solver can hold *this* solid at a potential. The FDTD
    # path reads neither the array nor the names, and the array is only allocated
    # when names were asked for, so a full-wave materials.npz is unchanged.
    # Labels are 1-based and assigned in the order the caller listed them, not in
    # raster order: a refinement must not renumber a saved potential onto
    # different metal.
    pec_id = None
    part_ids = {}
    pec_names = {}
    if conductor_names:
        pec_id = np.zeros(shape, dtype=np.int32)
        arrays["pec_id"] = pec_id
        for body_name, label in conductor_names.items():
            part_ids[str(body_name)] = len(pec_names) + 1
            pec_names[str(label)] = part_ids[str(body_name)]

    # The magnetostatic conductor mask (see ms_conductor_bodies).
    ms_set = None
    ms_conductor = None
    if ms_conductor_bodies is not None:
        ms_set = {str(n) for n in ms_conductor_bodies}
        ms_conductor = np.zeros(shape, dtype=bool)
        arrays["ms_conductor"] = ms_conductor

    # Subpixel oversampling factors (only used for dielectric bodies when on).
    if subpixel:
        from wavesim_workbench import subpixel as _sp

        ovr = _sp.as_triplet(oversample)
    else:
        ovr = (1, 1, 1)

    # Conformal PEC: a solid-metal background has no cut geometry to measure, and
    # the dielectric-clears-PEC composition rule the coarse sweep uses has no
    # conformal counterpart -- so fall back to the staircase path rather than
    # emit fractions that disagree with the mask.
    conformal = bool(conformal) and not bool(bg_pec)
    c_ovr = int(conformal_oversample or CONFORMAL_OVERSAMPLE)
    covered = None
    if conformal:
        covered = {key: np.zeros(shape, dtype=np.float64)
                   for key in CONFORMAL_KEYS}

    tol = min(dx_mm, dy_mm, dz_mm) * 1.0e-6
    # Chord tolerance for turning curved section edges into polygons
    # (:data:`COARSE_CHORD_FRACTION` of the smallest in-plane cell, never below
    # the geometric tolerance).
    deflection = max(min(dx_mm, dy_mm) * COARSE_CHORD_FRACTION, tol)

    # Cell-centre world coordinates (mm) along each axis, from the node arrays.
    # On a uniform grid this is exactly ``ox + (arange(N) + 0.5) * d``.
    xs = 0.5 * (nx_mm[:-1] + nx_mm[1:])
    ys = 0.5 * (ny_mm[:-1] + ny_mm[1:])
    zs = 0.5 * (nz_mm[:-1] + nz_mm[1:])

    def cell_range(lo, hi, axis_coords):
        """Indices of cell centres falling within [lo, hi] (a shape's bbox)."""
        return np.nonzero((axis_coords >= lo) & (axis_coords <= hi))[0]

    # Pre-plan each body's cell-index ranges so the total work (section planes to
    # sweep) is known up front -- lets a caller show a determinate progress bar
    # over the otherwise opaque, GUI-blocking sweep.
    plans = []
    total_layers = 0
    for body_shape, eps, mu, pec, sigma, body in entries:
        bb = body_shape.BoundBox
        # Only test cells whose centre lies inside this body's bounding box.
        i_idx = cell_range(bb.XMin, bb.XMax, xs)
        j_idx = cell_range(bb.YMin, bb.YMax, ys)
        k_idx = cell_range(bb.ZMin, bb.ZMax, zs)
        # Dielectric bodies are subpixel-smoothed when the option is on; PEC is
        # always snapped (a hard field constraint, not a material average), and
        # so is a magnetostatic conductor, whose mask is a whole-cell answer.
        msc = ms_set is not None and str(getattr(body, "Name", "")) in ms_set
        smooth = bool(subpixel) and not pec and not msc
        span = None
        if smooth:
            span = (
                _cell_span(nx_mm, bb.XMin, bb.XMax),
                _cell_span(ny_mm, bb.YMin, bb.YMax),
                _cell_span(nz_mm, bb.ZMin, bb.ZMax),
            )
            # Fine Z sub-layers swept over the (margin-grown) sub-block.
            (ka, kb) = span[2]
            n_layers = ovr[2] * (kb - ka)
        else:
            n_layers = len(k_idx)
        # A conformal PEC body pays for its binary sweep *and* the open-fraction
        # sampler, which is a second, finer pass over its own (margin-free) span.
        c_span = None
        if conformal and pec:
            c_span = (
                _conformal_span(nx_mm, bb.XMin, bb.XMax),
                _conformal_span(ny_mm, bb.YMin, bb.YMax),
                _conformal_span(nz_mm, bb.ZMin, bb.ZMax),
            )
            n_layers += conformal_layer_estimate(c_span[2][1] - c_span[2][0],
                                                 c_ovr)
        # The part label this body's cells are stamped with, or 0 for metal the
        # electrostatic solver will treat as unnamed (and ground). Resolved here
        # so the sweep below has nothing to look up.
        part = 0
        if pec and conductor_names:
            part = part_ids.get(str(getattr(body, "Name", "")), 0)
        plans.append((body_shape, eps, mu, pec, sigma, i_idx, j_idx, k_idx,
                      smooth, span, c_span, part, msc))
        total_layers += n_layers

    done_layers = 0
    if progress is not None:
        progress(0, total_layers)
    def _on_layer():
        nonlocal done_layers
        done_layers += 1
        return bool(progress is not None
                    and progress(done_layers, total_layers))

    # One pool of section workers for the whole sweep, so the (real, one-off)
    # cost of starting them is paid once across every body and pass rather than
    # per body. It starts lazily on the first batch big enough to be worth
    # dispatching, so a small model never spawns a process at all, and it is
    # closed unconditionally -- including on a cancel, which raises through here.
    pool = sectionpool.SectionPool(
        sectionpool.resolve_workers(_worker_setting()))
    pool.plan(total_layers)
    try:
        for (body_shape, eps, mu, pec, sigma, i_idx, j_idx, k_idx, smooth,
             span, c_span, part, msc) in plans:
            # Conformal open fractions for a PEC body, alongside (not instead
            # of) the binary mask below: pec_mask stays in the contract as the
            # fully-covered test and as the staircase path's own geometry.
            if c_span is not None:
                # Its two passes share their z-node planes (see _memoized).
                with _memoized(body_shape):
                    _conformal_pec_body(covered, body_shape, nodes_mm, c_span,
                                        c_ovr, on_layer=_on_layer, pool=pool)
            if smooth:
                # Subpixel dielectric: fine-sample the body over its bbox
                # sub-block and reduce to an anisotropic effective permittivity
                # (in place).
                _smooth_dielectric_body(
                    arrays, body_shape, eps, mu, nodes_mm, span, ovr,
                    on_layer=_on_layer, sigma_r=sigma, pool=pool,
                )
                continue
            if len(i_idx) == 0 or len(j_idx) == 0 or len(k_idx) == 0:
                continue
            # XY cell centres for this body's bbox -- a lattice, tested in a
            # single vectorised call per Z-layer cross-section.
            bx, by = xs[i_idx], ys[j_idx]
            # *pool* cuts this body's whole Z sweep in parallel up front and
            # ticks the progress for those planes itself (see _prefetched), so
            # the loop's own tick below stands down while it is in use.
            with _prefetched(pool, body_shape, [float(zs[k]) for k in k_idx],
                             deflection, 0.0, _on_layer) as prefetched:
                layers = _lattice_layers(
                    body_shape, [(float(zs[k]), bx, by) for k in k_idx],
                    deflection, threaded=prefetched)
                for k, inside in zip(k_idx, layers):
                    if inside is not None and inside.any():
                        ii, jj = np.nonzero(inside)
                        gi, gj = i_idx[ii], j_idx[jj]
                        if ms_conductor is not None:
                            # Later bodies win, as for every other array.
                            ms_conductor[gi, gj, k] = msc
                        if pec:
                            pec_mask[gi, gj, k] = True
                            if pec_id is not None:
                                # Later bodies win the overlap, exactly as
                                # pec_mask composes: the label has to describe
                                # the metal the mask ends up carrying, or the
                                # solver would pin a potential on cells the
                                # field solver does not see as that part.
                                pec_id[gi, gj, k] = part
                        else:
                            eps_x[gi, gj, k] = eps
                            eps_y[gi, gj, k] = eps
                            eps_z[gi, gj, k] = eps
                            mu_x[gi, gj, k] = mu
                            mu_y[gi, gj, k] = mu
                            mu_z[gi, gj, k] = mu
                            # Written even when this body is lossless, so a
                            # lossless body placed over a lossy background
                            # actually clears the conductivity there instead of
                            # inheriting it.
                            for arr in sigma_arrays:
                                arr[gi, gj, k] = sigma
                            # A dielectric body overrides a PEC background at
                            # its cells.
                            pec_mask[gi, gj, k] = False
                            if pec_id is not None:
                                # ...and takes the part label with it. A label
                                # outside the mask would describe metal that is
                                # no longer there.
                                pec_id[gi, gj, k] = 0
                    if prefetched:
                        continue
                    done_layers += 1
                    if progress is not None and progress(done_layers,
                                                         total_layers):
                        raise VoxelizationCancelled()
    finally:
        pool.close()

    # Covered -> open, and only if the geometry genuinely cuts something. A model
    # whose conductors land on cell edges produces 0/1 fractions everywhere: the
    # conformal path would then reduce to the staircase one anyway, so emitting
    # nothing keeps that run on the untouched (and faster) kernel.
    counts = {
        "dielectric_cells": int(np.count_nonzero(eps_x != float(bg_eps))),
        "pec_cells": int(np.count_nonzero(pec_mask)),
    }
    if lossy:
        counts["lossy_cells"] = int(np.count_nonzero(arrays["sigma_x"] > 0.0))
        counts["max_sigma"] = float(arrays["sigma_x"].max())
    if pec_id is not None:
        # Metal the electrostatic solve will ground for want of a name. Usually
        # zero -- every PEC body is named -- and worth reporting when it is not,
        # because a body whose cells were all overwritten by a later one looks
        # exactly like this.
        counts["unnamed_pec_cells"] = int(
            np.count_nonzero(pec_mask & (pec_id == 0)))
        counts["named_conductors"] = len(pec_names)
    if covered is not None:
        faces = [np.clip(1.0 - covered[key], 0.0, 1.0)
                 for key in CONFORMAL_KEYS[3:]]
        cut = sum(int(np.count_nonzero((f > 0.0) & (f < 1.0))) for f in faces)
        if cut:
            for key in CONFORMAL_KEYS:
                arrays[key] = np.clip(1.0 - covered[key], 0.0, 1.0)
            # Only now that the run is genuinely conformal do the conductor
            # cells' eps/mu/sigma become readable -- see _fill_pec_materials for
            # what goes wrong when they still carry the background. Gated on the
            # same condition as the fractions themselves, so a staircase
            # materials.npz stays bit-identical (V2).
            mat_keys = ["eps_x", "eps_y", "eps_z", "mu_x", "mu_y", "mu_z"]
            if lossy:
                mat_keys.extend(SIGMA_KEYS)
            counts["pec_material_cells"] = _fill_pec_materials(
                arrays, pec_mask, mat_keys)
            open_faces = [f[f > 0.0] for f in faces]
            open_faces = [f for f in open_faces if f.size]
            counts["cut_faces"] = cut
            counts["min_open_face"] = (
                float(min(f.min() for f in open_faces)) if open_faces else 1.0
            )

    if not subpixel:
        _cells_to_yee(arrays, pec_mask, nodes_mm, lossy)

    grid_dict = {
        "Nx": Nx, "Ny": Ny, "Nz": Nz,
        "dx": dx_mm / _MM_PER_M,
        "dy": dy_mm / _MM_PER_M,
        "dz": dz_mm / _MM_PER_M,
    }
    # Solver-frame node coordinates (metres, origin at 0): the runner calls
    # create_grid_rectilinear with these. Only emitted for a genuinely
    # non-uniform grid -- a uniform run stays on create_grid, which sets exact
    # constant spacing arrays (create_grid_rectilinear derives them via
    # ``diff(coords)``, which rounds ~1 ULP off a uniform tick and would perturb
    # dt / the field evolution). The origin is baked into the voxel arrays, so
    # subtract it. The runner still writes plot coordinate arrays for both paths
    # from ``grid.x``/``grid.xc``, which exist on a uniform grid too.
    if nodes_m is not None:
        grid_dict["x"] = [(float(v) - ox) / _MM_PER_M for v in nx_mm]
        grid_dict["y"] = [(float(v) - oy) / _MM_PER_M for v in ny_mm]
        grid_dict["z"] = [(float(v) - oz) / _MM_PER_M for v in nz_mm]
    return {
        "arrays": arrays,
        "grid": grid_dict,
        "origin_m": (ox / _MM_PER_M, oy / _MM_PER_M, oz / _MM_PER_M),
        "counts": counts,
        # ``{part label: pec_id value}``; empty unless conductor_names was given.
        # Metadata, not bulk, so it travels in job.json rather than the npz.
        "pec_names": pec_names,
    }


# Material arrays checked for invariance through a PML shell, and the relative
# difference above which a cell counts as varying. The tolerance is not there to
# be lenient about geometry: it is there because subpixel smoothing writes
# slightly different epsilon into the outermost cell of the grid (its stencil
# has no neighbour on the far side), and that is a boundary artefact rather than
# a body that ends inside the absorber. A body that really does stop, bend or
# change section in the shell moves whole cells between materials, which is
# orders of magnitude past 1%.
_SHELL_CHECK_KEYS = ("eps_x", "eps_y", "eps_z", "mu_x", "mu_y", "mu_z",
                     "sigma_x", "sigma_y", "sigma_z", "pec_mask")
_SHELL_RTOL = 1.0e-2


def pml_shell_warnings(arrays, pad_lo, pad_hi, pml_faces):
    """Messages for absorbing faces whose geometry is not invariant through them.

    A CPML terminates a *cross-section*, not a volume: it absorbs cleanly only
    what runs straight out through it unchanged. Since the absorber now lies
    inside the domain box, geometry can reach it -- which is the point, a trace
    or a substrate carried out through the shell is how a structure is taken to
    infinity instead of ending at a wall -- but a body that stops, bends or
    changes section *inside* the shell reflects off its own discontinuity, and
    the reflection looks exactly like a mediocre absorber rather than like a
    modelling mistake.

    Producing invariant geometry there is the user's job; this only says when it
    has not happened, before the run rather than after. Each absorbing face is
    compared against the layer at its own inner edge -- the section the shell
    should be extruding -- and reported with the count of cells that differ, so
    a stray fillet reads differently from a body that ends halfway in.
    """
    import numpy as np

    keys = [k for k in _SHELL_CHECK_KEYS if k in arrays]
    faces = set(pml_faces or ())
    for axis_i, axis in enumerate(("x", "y", "z")):
        for high, depth in ((False, int(pad_lo[axis_i])),
                            (True, int(pad_hi[axis_i]))):
            face = axis + ("1" if high else "0")
            if depth <= 0 or face not in faces:
                continue
            worst_key, worst_cells, total = None, 0, 0
            for key in keys:
                arr = np.asarray(arrays[key])
                n = arr.shape[axis_i]
                if n <= depth:
                    continue
                cut = [slice(None)] * 3
                ref = [slice(None)] * 3
                if high:
                    cut[axis_i] = slice(n - depth, n)
                    ref[axis_i] = slice(n - depth, n - depth + 1)
                else:
                    cut[axis_i] = slice(0, depth)
                    ref[axis_i] = slice(depth - 1, depth)
                slab = arr[tuple(cut)]
                layer = arr[tuple(ref)]
                if slab.dtype == bool:
                    bad = slab != layer
                else:
                    scale = np.maximum(np.abs(layer.astype(np.float64)), 1.0e-30)
                    bad = np.abs(slab.astype(np.float64) - layer) > _SHELL_RTOL * scale
                cells = int(np.count_nonzero(bad))
                total = slab.size
                if cells > worst_cells:
                    worst_key, worst_cells = key, cells
            if worst_cells:
                yield (
                    "the {} absorber is not invariant along {}: {:,} of {:,} "
                    "cells in its {}-cell shell differ from the section at its "
                    "inner edge ({}). A PML terminates what runs straight out "
                    "through it; a body that ends, bends or changes "
                    "cross-section inside the shell reflects off its own "
                    "discontinuity. Carry it out to the {} face, or raise that "
                    "face's background spacing until the geometry clears the "
                    "shell.".format(face, axis, worst_cells, total, depth,
                                    worst_key, face)
                )


def _report_conformal(active, counts, threshold):
    """Console report after a voxelisation that asked for conformal PEC.

    Says whether it took effect and, when it did, how well the mesh resolves the
    conductor surfaces.

    ``min_open_face`` is a **geometry** diagnostic, not a stability one, and this
    used to claim otherwise. It cannot predict a divergence, because every face
    below *threshold* is clamped to exactly ``threshold * A_full`` -- so its own
    value never reaches the H update, and the measured record bears that out
    (0.0044 stable, 0.0015 diverging, 0.0073 stable again on the same geometry
    at three cell sizes). Stability is measured by the solver instead: it probes
    the assembled scheme when the ``Simulation`` is built, shortens the time
    step if it has to (raising the threshold only as a last resort), and records
    what actually ran in ``summary.json`` (``dt_requested`` and
    ``conformal_area_threshold_requested`` when they differ from what ran; the
    runner echoes either change to the report view).

    What the number *does* say is how much clamping the run will carry, which is
    an accuracy cost concentrated in H near the conductor -- so that is what the
    warning is about now.
    """
    if not active:
        FreeCAD.Console.PrintWarning(
            "Wavesim: conformal PEC was requested but is not in effect "
            "(no conductor cuts a cell, or the background material is PEC). "
            "Running staircased.\n"
        )
        return
    cut = counts.get("cut_faces", 0)
    smallest = counts.get("min_open_face", 1.0)
    FreeCAD.Console.PrintMessage(
        "Wavesim: conformal PEC on -- {:,} cut faces, smallest open fraction "
        "{:.4f} (clamp threshold {:.2f}).\n".format(cut, smallest, threshold)
    )
    if smallest < 0.1 * threshold:
        FreeCAD.Console.PrintWarning(
            "Wavesim: the mesh barely resolves the smallest cut ({:.4f} against "
            "a clamp threshold of {:.2f}), so those faces are clamped by more "
            "than 10x and the H field near the conductor there is "
            "correspondingly weak. Moving cell boundaries onto the conductor's "
            "tangents is what removes the slivers; the run's stability is "
            "measured by the solver at setup, and the threshold it actually "
            "used is in the run summary.\n".format(smallest, threshold)
        )


def write_materials(workdir, arrays):
    """Save the voxelised material *arrays* to ``<workdir>/materials.npz``.

    Compressed: the arrays are mostly background with a few distinct values, so
    deflate takes them ~100x down (239 MB -> 2 MB measured on a 2.4M-cell
    conformal model) for about a second of extra write time. ``np.load`` reads
    either kind, so the runner is none the wiser.
    """
    import os
    import shutil

    import numpy as np

    path = os.path.join(workdir, "materials.npz")
    # Arrays from the voxelisation cache are already on disk, compressed, to
    # the bit; copying that file is faster than deflating them again.
    cached = getattr(arrays, "npz_path", None)
    if cached and os.path.isfile(cached):
        shutil.copyfile(cached, path)
        return
    np.savez_compressed(path, **arrays)


def build_job_from_document(doc, steps=None, fmax=30.0e9, progress=None,
                            reuse=True):
    """Build a solver job from the active simulation's materials.

    Returns ``(spec, arrays)`` where *spec* is the ``job.json`` dict and *arrays*
    is the voxelised material dict to write as ``materials.npz`` -- or ``(None, None)``
    if there is no simulation or no material-assigned geometry, so the caller can
    fall back to the demo box.

    Raises :class:`GridRequiredError` if materials are assigned but no Domain
    object exists (it should always exist, created with the simulation).

    With *reuse* (the default) the voxelisation goes through
    :mod:`wavesim_workbench.voxcache`, which hands back the document's last one when
    nothing it depends on has changed. Gates that time or compare voxelisations
    pass ``reuse=False``, or every pass after their first would be a cache hit.
    """
    from wavesim_workbench.commands import active_simulation
    from wavesim_workbench import materials as materials_mod
    from wavesim_workbench import domain as domain_mod

    sim = active_simulation(doc)
    if sim is None:
        return None, None
    materials = materials_mod.find_materials(sim)
    if not materials:
        return None, None
    # Materials may exist (every new simulation seeds Vacuum + PEC) without any
    # bodies assigned yet. With nothing to voxelise, behave like an empty
    # document so the caller falls back to the demo box rather than erroring.
    if not _gather(materials):
        return None, None

    # The domain (cell sizes + boundaries) is created with the simulation; its
    # absence means a malformed document rather than something to guess around.
    dom = domain_mod.find_domain(sim)
    if dom is None:
        raise GridRequiredError(
            "Materials are assigned but the simulation has no Domain object. "
            "Re-create the simulation (Wavesim -> New Simulation)."
        )
    cell_size_m = domain_mod.cell_sizes_m(dom)

    # Number of time steps: derived from the simulation's maximum time and the
    # CFL step, unless an explicit count was passed; a fixed count when MaxTime
    # is unset.
    if steps is None:
        max_time_s = float(getattr(sim, "MaxTime", 0.0))
        steps = domain_mod.time_steps_for(dom, max_time_s) or 800

    from wavesim_workbench import waveguide_port as waveguide_mod

    # The geometry is left to stop where the CAD stops -- nothing is extruded to
    # meet a port. A **waveguide port** face carries no PML shell and no background gap
    # (below), so the domain face lands exactly on the material bound and the port
    # plane cuts the real cross-section, which is what the mode solve needs; the
    # port then terminates the line there, and a conductor carried *past* it would
    # hang a second Z0 in parallel with the port instead (Z0||Z0, a measured
    # reflection of about -1/3 that rings for many round trips).

    # Faces launching a beam are forced to PML (it drives an interior plane and
    # needs the absorber behind it); faces carrying a waveguide port lose their
    # PML shell, PEC wall and background gap entirely. Both go through
    # the single source of truth, so the grid padding *and* the emitted boundary
    # (below) agree with the drawn box and node arrays, which are built from the
    # same two face lists.
    # Needed here, before the grid params: a static run (either kind) has no
    # absorber, and the shell of uniform coarse cells a PML thickness reserves
    # at each face would otherwise discard the feature snaps there (see
    # domain_grid_params).
    from wavesim_workbench.commands import (is_electrostatic, is_static,
                                      solver_mode)

    static = is_static(sim)
    electrostatic = is_electrostatic(sim)
    grid_params = domain_mod.domain_grid_params(
        dom,
        force_pml_faces=domain_mod.beam_faces(sim),
        waveguide_faces=domain_mod.waveguide_port_faces(sim),
        static=static,
    )
    spacing_lo = grid_params["spacing_lo"]
    spacing_hi = grid_params["spacing_hi"]
    pad_lo, pad_hi = grid_params["pad_lo"], grid_params["pad_hi"]
    # Background (empty-voxel) medium: the Domain's chosen background Material,
    # defaulting to vacuum when unset.
    bg_mat = domain_mod.background_material(dom)
    bg_eps = float(getattr(bg_mat, "Eps", 1.0)) if bg_mat is not None else 1.0
    bg_mu = float(getattr(bg_mat, "Mu", 1.0)) if bg_mat is not None else 1.0
    bg_pec = bool(getattr(bg_mat, "Pec", False)) if bg_mat is not None else False
    bg_sigma = (materials_mod.material_sigma(bg_mat)
                if bg_mat is not None else 0.0)
    # Lossy dielectrics: warn now, before the (slow) voxelisation, about any
    # material whose conductivity has outrun the timestep. The solver warns too,
    # but by then the run is already going -- and its symptom is a plausible
    # decaying-looking field rather than a failure.
    # Not in magnetostatics: there is no timestep, and a copper conductor there
    # is the point rather than a mistake.
    if not (static and not electrostatic):
        for message in materials_mod.loss_warnings(
                sim, dt=domain_mod.cfl_dt(dom)):
            FreeCAD.Console.PrintWarning("Wavesim: " + message + "\n")
    # Non-uniform grid: when the Domain's snapper is enabled, hand its explicit
    # node arrays to the voxeliser (which then ignores cell size / spacing / PML
    # depth -- the snapper already baked them in). Off (the default) leaves
    # nodes_m None so the voxeliser derives the usual uniform grid.
    nodes_m = None
    if getattr(dom, "UseNonuniformGrid", False):
        candidate = domain_mod.node_coords_m(dom)
        if all(len(a) >= 2 for a in candidate):
            nodes_m = candidate
    # Subpixel smoothing of dielectric interfaces: whatever the Simulation
    # container's checkbox says (on for a new simulation).
    subpixel = bool(getattr(sim, "SubpixelSmoothing", True))
    # Conformal (Dey-Mittra) PEC: whatever the Simulation says (on for a new one).
    from wavesim_workbench.commands import conformal_pec

    want_conformal, area_threshold = conformal_pec(sim)
    # Static modes address conductors by name -- electrostatics to hold each at
    # a potential, magnetostatics to name the bodies in its return-path (KCL)
    # messages and to split surface current by part -- so every PEC body is
    # labelled. Only there: a full-wave materials.npz gains nothing from an
    # identity the FDTD update cannot read.
    conductor_names = None
    if static:
        conductor_names = {
            str(body.Name): name
            for body, name, _volts in materials_mod.conductors(sim)
        }
    # Magnetostatics: which bodies carry a port's DC current. Only passed in
    # that mode, so every other mode's voxelisation (and its cache key) is
    # untouched. Sorted, so the cache key does not depend on tree order.
    ms_kwargs = {}
    if static and not electrostatic:
        ms_kwargs["ms_conductor_bodies"] = sorted(
            str(b.Name) for b in materials_mod.ms_conductor_bodies(sim))
    # Grow the grid to include every source position and snapshot slice, so an
    # input outside the material bounds still lands inside it.
    if reuse:
        from wavesim_workbench import voxcache

        # One cache slot per solver mode: the job token, so the two static
        # modes do not evict each other's voxelisation.
        mode = solver_mode(sim)
        sweep = (lambda *args, **kwargs:
                 voxcache.voxelize(doc, mode, *args, **kwargs))
    else:
        sweep = voxelize_materials
    vox = sweep(
        materials, cell_size_m,
        spacing_lo_m=spacing_lo, spacing_hi_m=spacing_hi,
        pad_lo=pad_lo, pad_hi=pad_hi,
        extra_points_mm=source_points_mm(sim),
        extra_axis_offsets=snapshot_axis_offsets(sim),
        bg_eps=bg_eps, bg_mu=bg_mu, bg_pec=bg_pec, bg_sigma=bg_sigma,
        nodes_m=nodes_m, subpixel=subpixel, conformal=want_conformal,
        conductor_names=conductor_names,
        progress=progress,
        **ms_kwargs
    )
    # What actually ran, not what was asked for: the fractions are absent when
    # the geometry cuts nothing (an axis-aligned model), when the background is
    # itself PEC, or when there are no conductors at all -- and in every one of
    # those cases the run is the ordinary staircase one. The runner echoes this
    # into summary.json and keys its backend choice off it, so it has to be the
    # truth rather than the request.
    # Geometry carried into the absorber has to run *through* it unchanged;
    # nothing enforces that but the user, so say so here rather than let the
    # reflection be read as a weak PML.
    for message in pml_shell_warnings(vox["arrays"], pad_lo, pad_hi,
                                      grid_params["pml_faces"]):
        FreeCAD.Console.PrintWarning("Wavesim: " + message + "\n")
    conformal = all(key in vox["arrays"] for key in CONFORMAL_KEYS)
    if want_conformal:
        _report_conformal(conformal, vox["counts"], area_threshold)
    # Same rule as ``conformal``: what the arrays actually say, not what was
    # asked for. The runner reads this *before* it opens materials.npz, because
    # the backend choice (lossy is CPU-only) has to be made first.
    lossy = all(key in vox["arrays"] for key in SIGMA_KEYS)
    grid = vox["grid"]
    Nx, Ny, Nz = grid["Nx"], grid["Ny"], grid["Nz"]
    dx, dy, dz = grid["dx"], grid["dy"], grid["dz"]
    origin_m = vox["origin_m"]

    # Sources: the user-defined point source and the waveguide ports,
    # converted to the solver frame (the domain origin is baked into the voxel
    # arrays). With no point source and no port, fall back to a centre Gaussian
    # pulse so a bare run still works; a port is excitation enough, so the
    # fallback is skipped when one is present.
    from wavesim_workbench import source as source_mod
    from wavesim_workbench import lumped_port as lumped_mod
    from wavesim_workbench import gaussian_beam as beam_mod

    # Waveguide ports, whichever their drive: the runner builds a ``ws.WaveguidePort``
    # boundary from each entry (a SPICE-driven one with its circuit). One entry
    # per *drive row*, not per port object: a multi-conductor port energizes
    # several modes on one face and the solver superposes the sheets (see
    # ``waveguide_port.waveguide_port_specs``). A port with no conductor table
    # yields exactly one entry.
    waveguide_ports = [spec for p in waveguide_mod.find_waveguide_ports(sim)
                       for spec in waveguide_mod.waveguide_port_specs(p, origin_m)]

    # Boundary Gaussian beams: launched from a (forced-PML) domain face; the
    # runner places the sheet from the face + the boundary's PML depth, so no
    # per-source geometry is needed here beyond the face/angle/waist/directional
    # flag. An auto waist is resolved against the domain by the spec.
    gaussian_beams = [beam_mod.gaussian_beam_spec(b, origin_m)
                      for b in beam_mod.find_gaussian_beams(sim)]

    # Lumped ports (R/L/C network, analytic source or SPICE netlist). Ports that
    # could not serialise (no terminals, or neither a load nor a drive) are
    # dropped with a warning by the spec builder.
    lumped_ports = [s for s in (lumped_mod.lumped_port_spec(p, origin_m)
                                for p in lumped_mod.find_lumped_ports(sim)) if s]
    # Two elements on one line inject sequentially rather than as one solved
    # circuit -- said here, where the whole document is in view.
    for message in lumped_mod.colocation_warnings(sim):
        FreeCAD.Console.PrintWarning("Wavesim: " + message + "\n")

    # A lumped port only counts as excitation when it actually drives; a passive
    # termination is a load, and a run with nothing else needs the fallback.
    driven_lumped = [s for s in lumped_ports if s.get("drive", "none") != "none"]

    sources = source_mod.find_sources(sim)
    if sources:
        source = source_mod.source_spec(sources[0], origin_m)
    elif waveguide_ports or gaussian_beams or driven_lumped:
        # A waveguide port, a Gaussian beam or a driven lumped port is
        # excitation enough; skip the centre-Gaussian fallback.
        source = None
    else:
        source = {
            "component": "Ez",
            "x": (Nx // 2) * dx, "y": (Ny // 2) * dy, "z": (Nz // 2) * dz,
            "excitation": {"type": "gaussian", "fmax": fmax, "amplitude": 1.0},
        }

    # Boundary: from the Domain's per-face settings (with beam faces already
    # forced to PML and waveguide-port faces already stripped of both lists in
    # ``grid_params`` above, so padding and boundary condition agree).
    pml_faces = grid_params["pml_faces"]
    pec_faces = grid_params["pec_faces"]
    d_pml = grid_params["d_pml"]

    # Monitors: the user-defined probes/snapshots/energy, converted to
    # the solver frame. With none defined the job records nothing -- add an Energy
    # monitor explicitly to get the whole-domain energy diagnostic.
    from wavesim_workbench import monitors as monitors_mod

    monitors = monitors_mod.monitors_spec(sim, origin_m)

    spec = {
        # backend is stamped by job.write_job from settings (default 'auto',
        # which the runner resolves to the CUDA GPU when one is available).
        "steps": int(steps),
        "grid": grid,
        # World position (metres) of the grid's first node. The solver works in
        # its own frame and ignores it; it is provenance for tools that map
        # results back onto the model (exporter, voxel preview).
        "origin_m": [float(v) for v in origin_m],
        # Run provenance, echoed into summary.json by the runner alongside
        # backend/pml_faces: whether this run's dielectric boundaries were
        # smoothed, and whether its conductors were cut cells. Records what
        # actually ran, which the Simulation container cannot answer later once
        # the user flips a checkbox.
        "subpixel": subpixel,
        "conformal_pec": conformal,
        "conformal_area_threshold": area_threshold,
        # Whether materials.npz carries conductivity. Read by the runner before
        # the arrays are loaded, because a lossy grid is CPU-only (the CUDA E
        # update has no Ca/Cb pair) and the backend decides the grid dtype.
        "lossy": lossy,
        "boundary": {
            "d_pml": int(d_pml),
            "faces": pml_faces,
            "pec_faces": pec_faces,
        },
        "source": source,
        "waveguide_ports": waveguide_ports,
        "gaussian_beams": gaussian_beams,
        "lumped_ports": lumped_ports,
        "monitors": monitors,
    }
    if electrostatic:
        spec.update(_electrostatic_spec(sim, dom, vox, monitors))
        from wavesim_workbench.commands import is_particle_tracking
        if is_particle_tracking(sim):
            from wavesim_workbench import particles as particles_mod
            # The same field, then a beam through it: the capacitance matrix
            # is not what this run is for.
            spec["electrostatic"]["capacitance"] = False
            cell_mm = min(float(dx), float(dy), float(dz)) * _MM_PER_M
            spec.update(particles_mod.job_spec(sim, vox, cell_mm))
    elif static:
        spec.update(_magnetostatic_spec(sim, dom, vox, monitors))
    return spec, vox["arrays"]


def _magnetostatic_spec(sim, dom, vox, monitors):
    """The job.json keys that turn a run into a magnetostatic solve.

    Layered on the ordinary spec exactly as :func:`_electrostatic_spec` is: the
    grid, the materials (mu_r on the H faces, sigma on the E edges), the
    conformal fractions and the snapshot planes mean the same things, and only
    what is done with them changes. Full-wave inputs are left in the job, not
    stripped, so switching the mode back has discarded nothing.

    The sources -- Set Current loops and DC Current Ports -- are the ``loops`` and
    ``ports`` lists; the runner hands them to ``wavesim_solver.Magnetostatics``. The
    Current Monitors' closed paths are read from ``monitors.currents``, where the
    full-wave job already puts them: in this mode each one is evaluated as the
    loop integral of the static H, a check against the current it encloses.
    """
    from wavesim_workbench import domain as domain_mod
    from wavesim_workbench import current_loop as loop_mod
    from wavesim_workbench import current_port as port_mod
    from wavesim_workbench import monitors as monitors_mod
    from wavesim_workbench.commands import MODE_MAGNETOSTATIC, extract_inductance

    boundary = domain_mod.magnetostatic_boundary(dom)
    origin_m = vox["origin_m"]
    # The same chordal tolerance the Current Monitor paths are discretised to
    # (a quarter of the smallest cell), so a probe drawn on a loop's own
    # sketch walks the same polygon the source current does.
    deflection = monitors_mod._path_deflection_mm(sim)
    loops = [s for s in (loop_mod.loop_spec(o, origin_m, deflection)
                         for o in loop_mod.find_current_loops(sim)) if s]
    ports = [s for s in (_current_port_spec(o, vox)
                         for o in port_mod.find_current_ports(sim)) if s]
    for message in port_mod.return_path_warnings(sim):
        FreeCAD.Console.PrintWarning("Wavesim: " + message + "\n")
    # Unlike capacitance, one source is already a matrix worth having: a lone
    # port's 1x1 entry *is* its inductance. Only a model with no source at all
    # has nothing to extract (and nothing to solve -- the runner refuses it).
    inductance = bool(extract_inductance(sim)) and bool(loops or ports)
    shape = None
    eps_x = (vox.get("arrays") or {}).get("eps_x")
    if eps_x is not None:
        shape = tuple(int(n) for n in eps_x.shape)
    for message in _magnetostatic_warnings(sim, boundary, loops, ports, shape):
        FreeCAD.Console.PrintWarning("Wavesim: " + message + "\n")

    # A snapshot set up in another mode keeps its stored field (the property
    # carries every mode's values, so switching modes never rewrites a
    # monitor). One that names a field this solve cannot produce -- phi, E, D,
    # S -- is drawn as B instead, and said so rather than silently relabelled.
    from wavesim_workbench.monitors import _MS_FIELDS
    slices = []
    for s in monitors.get("snapshots", []):
        field = str(s["field"])
        if field not in _MS_FIELDS:
            FreeCAD.Console.PrintWarning(
                "Wavesim: snapshot '{}' records {}, which a magnetostatic run "
                "does not produce; it shows B instead. Pick B, H, A or J on "
                "the monitor.\n".format(s["name"], field))
            field = "B"
        slices.append(monitors_mod.slice_spec(s, field))

    return {
        "mode": MODE_MAGNETOSTATIC,
        # No time loop: the run dialog runs indeterminate, driven by the
        # runner's STATUS lines and residual-based PROGRESS.
        "steps": 0,
        "magnetostatic": {
            "boundary": boundary,
            "inductance": inductance,
            "loops": loops,
            "ports": ports,
            "slices": slices,
        },
        # The part labels behind ``pec_id``: the solver names bodies in its
        # return-path (KCL) refusals and splits surface current by part.
        "pec_names": dict(vox.get("pec_names") or {}),
    }


def _node_axes_mm(vox):
    """World-mm node coordinates (``N + 1`` per axis) of the voxelised grid."""
    import numpy as np

    grid = vox["grid"]
    out = []
    for axis, o in zip("xyz", vox["origin_m"]):
        if axis in grid:
            out.append((np.asarray(grid[axis], dtype=np.float64) + o)
                       * _MM_PER_M)
        else:
            n = int(grid["N" + axis])
            d = float(grid["d" + axis])
            out.append((o + np.arange(n + 1, dtype=np.float64) * d)
                       * _MM_PER_M)
    return out


def _port_channel(solid, vox):
    """``(lo, mask)``: the cells of *solid* (a port's gap), PEC cells removed.

    A cell belongs to the channel when its centre is inside the solid -- the
    rule the coarse sweep uses for every body, so the channel and the
    conductors either side of it tile the grid without overlap or a sliver of
    air between them. Tested one z-layer at a time through the voxeliser's own
    section test over the solid's bounding block only, which is all a gap
    occupies. *lo* is the block's first cell index and *mask* a boolean block;
    ``None`` when no cell centre falls inside (a gap thinner than a cell).
    """
    import numpy as np

    nodes = _node_axes_mm(vox)
    centres = [0.5 * (n[:-1] + n[1:]) for n in nodes]
    bb = solid.BoundBox
    spans = []
    for c, lo, hi in zip(centres, (bb.XMin, bb.YMin, bb.ZMin),
                         (bb.XMax, bb.YMax, bb.ZMax)):
        idx = np.nonzero((c >= lo) & (c <= hi))[0]
        if idx.size == 0:
            return None
        spans.append((int(idx[0]), int(idx[-1]) + 1))
    (i0, i1), (j0, j1), (k0, k1) = spans
    xs, ys = centres[0][i0:i1], centres[1][j0:j1]
    dmin = min(float(np.min(np.diff(nodes[0]))),
               float(np.min(np.diff(nodes[1]))))
    deflection = max(dmin * COARSE_CHORD_FRACTION, dmin * 1.0e-6)
    z_axis = FreeCAD.Vector(0.0, 0.0, 1.0)
    mask = np.zeros((i1 - i0, j1 - j0, k1 - k0), dtype=bool)
    for kk, k in enumerate(range(k0, k1)):
        inside = _layer_inside_lattice(solid, z_axis, float(centres[2][k]),
                                       xs, ys, deflection)
        if inside is not None:
            mask[:, :, kk] = inside
    pec = (vox.get("arrays") or {}).get("pec_mask")
    if pec is not None:
        mask &= ~np.asarray(pec[i0:i1, j0:j1, k0:k1], dtype=bool)
    if not mask.any():
        return None
    return (i0, j0, k0), mask


def _pack_mask(lo, mask):
    """A cell-mask block as JSON: first index, shape, and base64 packed bits.

    The channel travels in job.json rather than materials.npz because a voxel
    cache hit copies the cached materials.npz verbatim: an extra array there
    would mean recompressing every array on every run that has a port.
    """
    import base64

    import numpy as np

    return {
        "lo": [int(v) for v in lo],
        "shape": [int(v) for v in mask.shape],
        "bits": base64.b64encode(
            np.packbits(mask.ravel(order="C")).tobytes()).decode("ascii"),
        "cells": int(np.count_nonzero(mask)),
    }


def _current_port_spec(obj, vox):
    """The job.json port dict for one DC Current Port, or ``None`` (warned)."""
    import numpy as np

    from wavesim_workbench import current_port as port_mod

    problem = port_mod.port_problem(obj)
    if problem is not None:
        FreeCAD.Console.PrintWarning(
            "Wavesim: {} is skipped: {}.\n".format(obj.Label, problem))
        return None
    solid = port_mod.channel_solid(obj)
    channel = _port_channel(solid, vox)
    gap = port_mod.gap_mm(obj) or 0.0
    # The finest cell the gap's normal can cross: on a graded grid the gap is
    # usually where the snapper put fine cells, so the smallest one is fair.
    fa, _fb, _p = port_mod.terminal_faces(obj)
    normal = port_mod.lumped_mod._face_plane(fa)[1]
    axis = max(range(3), key=lambda a: abs((normal.x, normal.y, normal.z)[a]))
    cell = float(np.min(np.diff(_node_axes_mm(vox)[axis])))
    if channel is None:
        FreeCAD.Console.PrintWarning(
            "Wavesim: {} is skipped: its {:.4g} mm gap holds no whole cell "
            "(the finest cell along {} is {:.4g} mm). Widen the gap or refine "
            "the mesh there.\n".format(obj.Label, gap, "xyz"[axis], cell))
        return None
    if gap < cell * (1.0 - 1.0e-6):
        FreeCAD.Console.PrintWarning(
            "Wavesim: {}: its {:.4g} mm gap is thinner than a cell ({:.4g} mm "
            "along {}), so the gap is rounded to one cell layer.\n".format(
                obj.Label, gap, cell, "xyz"[axis]))
    lo, mask = channel
    return {
        "name": str(obj.Label or obj.Name),
        "current": float(obj.Current),
        "drive": port_mod.drive_mode(obj),
        "voltage": float(getattr(obj, "Voltage", 0.0)),
        "terminals": port_mod.terminal_planes_m(obj, vox["origin_m"]),
        "channel": _pack_mask(lo, mask),
        "gap_m": gap / _MM_PER_M,
    }


def _magnetostatic_warnings(sim, boundary, loops, ports, shape):
    """Console warnings worth giving before a magnetostatic run starts.

    Cheap checks the user can act on now. The solver makes the authoritative
    ones once it has the voxelised geometry: a port with no return path, a
    filament through metal, a channel touching another conductor.
    """
    from wavesim_workbench import source as source_mod
    from wavesim_workbench import waveguide_port as waveguide_mod
    from wavesim_workbench import monitors as monitors_mod
    from wavesim_workbench import lumped_port as lumped_mod

    from wavesim_workbench import materials as materials_mod

    out = []
    if not loops and not ports:
        out.append(
            "magnetostatic run with no current source: nothing drives the "
            "field. Add a Set Current loop or a DC Current Port.")
    for mat in materials_mod.find_materials(sim):
        problem = materials_mod.ms_conductor_problem(mat)
        if problem is not None and getattr(mat, "Bodies", None):
            out.append("material '{}': {}; its bodies carry no current."
                       .format(mat.Label, problem))
    voltage = [p["name"] for p in ports if p.get("drive") == "voltage"]
    if voltage and len(loops) + len(ports) > 1:
        out.append(
            "{} driven by voltage with other sources in the model: the run "
            "needs one extra solve to find {} resistance before it can set "
            "I = V/R (none when the inductance matrix is extracted, which "
            "finds it anyway).".format(
                ", ".join("'{}' is".format(n) for n in voltage)
                if len(voltage) == 1 else
                ", ".join("'{}'".format(n) for n in voltage) + " are",
                "its" if len(voltage) == 1 else "their"))
    # A flux wall pins every edge lying in it. On an axis one cell thick (a
    # quasi-2D model) that is every edge of the layer, and the solver refuses
    # the problem as "every edge is pinned" -- say why before the voxeliser
    # has spent its time.
    if shape is not None:
        for axis, n in zip("xyz", shape):
            walls = [f for f in (axis + "min", axis + "max")
                     if (boundary or {}).get(f) == "flux_wall"]
            if n <= 1 and walls:
                out.append(
                    "the grid is one cell thick along {} and {} {} a flux "
                    "wall, which pins every edge of the layer. Set that face "
                    "to Symmetry for a quasi-2D model.".format(
                        axis, " and ".join(walls),
                        "is" if len(walls) == 1 else "are"))
    ignored = []
    if source_mod.find_sources(sim):
        ignored.append("point sources")
    if waveguide_mod.find_waveguide_ports(sim):
        ignored.append("waveguide ports")
    if lumped_mod.find_lumped_ports(sim):
        ignored.append("lumped ports")
    if monitors_mod.find_probes(sim):
        ignored.append("probes")
    if monitors_mod.find_voltage_monitors(sim):
        ignored.append("voltage monitors")
    if ignored:
        out.append(
            "magnetostatic mode ignores {} -- there is no time axis for them "
            "to act on.".format(", ".join(ignored)))
    return out


def _electrostatic_spec(sim, dom, vox, monitors):
    """The job.json keys that turn a run into an electrostatic solve.

    Layered on top of the ordinary spec rather than replacing it: the grid,
    materials, conformal geometry and snapshot planes are the same objects
    meaning the same things, and only what is *done* with them changes. The
    runner ignores ``source``/``waveguide_ports`` and the time-series
    monitors in this mode, so they are left in the job rather than stripped --
    switching the mode back must not have quietly discarded them.
    """
    from wavesim_workbench import materials as materials_mod
    from wavesim_workbench import domain as domain_mod
    from wavesim_workbench import monitors as monitors_mod
    from wavesim_workbench.commands import MODE_ELECTROSTATIC, extract_capacitance

    potentials = materials_mod.conductor_potentials(sim)
    floating = _floating_spec(sim)
    names = list(vox.get("pec_names") or {})
    # Extraction energises one conductor at a time, so it needs at least two:
    # a lone conductor in a box has a capacitance only to the box, which is a
    # legitimate answer but not a matrix, and the solver refuses an all-zero one.
    capacitance = bool(extract_capacitance(sim)) and len(names) >= 2

    boundary = domain_mod.electrostatic_boundary(dom)
    for message in _electrostatic_warnings(sim, dom, potentials, floating,
                                           boundary, capacitance):
        FreeCAD.Console.PrintWarning("Wavesim: " + message + "\n")

    return {
        "mode": MODE_ELECTROSTATIC,
        # No time loop, so no step count for a progress bar to divide: the run
        # dialog runs indeterminate and is driven by the runner's STATUS lines.
        "steps": 0,
        "electrostatic": {
            "potentials": potentials,
            # {name: coulombs} for every conductor whose potential the solve is
            # to find rather than be told. Disjoint from ``potentials`` by
            # construction -- the solver refuses a part in both.
            "floating": floating,
            "boundary": boundary,
            "capacitance": capacitance,
            # Which planes to save, taken from the snapshot monitors: same
            # plane/offset the full-wave path uses, minus the cadence.
            "slices": [monitors_mod.slice_spec(s)
                       for s in monitors.get("snapshots", [])],
            # Curves to sample the solution along, already discretised by the
            # field-along-curve monitors (points, tangents, arc length). Moved
            # rather than copied: thousands of samples each, and the
            # ``monitors`` copy would only be dead weight in job.json.
            "lines": monitors.pop("field_lines", []),
        },
        # The part labels behind ``pec_id`` in materials.npz. Metadata, so it
        # rides in the job rather than the array file.
        "pec_names": dict(vox.get("pec_names") or {}),
    }


def _floating_spec(sim):
    """``{name: coulombs}`` for every conductor the run must let float.

    Two sources, and the second is the whole reason this is not just
    ``materials.conductor_charges``. A body the user set to Floating is named
    here, as a driven one is named in ``potentials``. But a *document default*
    of Floating also has to be stated body by body, because the solver's own
    default for a conductor nobody names is **ground** -- so a lump nobody asked
    anything of would silently be grounded instead. Only lumps with no request
    on them at all are added that way; one that touches a driven or a floating
    body inherits on the grid and must stay unnamed, exactly as before.
    """
    from wavesim_workbench import materials as materials_mod
    from wavesim_workbench import potentials as potentials_mod

    entries, groups = potentials_mod.resolve(sim)
    out = dict(materials_mod.conductor_charges(sim))
    for entry in entries:
        group = groups[entry["group"]]
        if (entry["origin"] == potentials_mod.ORIGIN_DEFAULT
                and group["condition"] == potentials_mod.COND_FLOATING):
            out[entry["name"]] = float(group["charge"])
    return out


def _electrostatic_warnings(sim, dom, potentials, floating, boundary,
                            capacitance):
    """Console warnings worth giving before an electrostatic run starts.

    Cheap checks the user can act on now; the solver makes the authoritative
    ones (two named parts that turn out to be one conductor, a singular problem)
    once it has the voxelised geometry in front of it.
    """
    from wavesim_workbench import source as source_mod
    from wavesim_workbench import waveguide_port as waveguide_mod
    from wavesim_workbench import monitors as monitors_mod
    from wavesim_workbench import materials as materials_mod
    from wavesim_workbench import lumped_port as lumped_mod
    from wavesim_workbench import potentials as potentials_mod

    out = []
    # A conductor sitting on a Ground face is shorted to it. Harmless while that
    # conductor is itself at 0 V -- which is why the potential solve can succeed
    # and the extraction then fail, one solve later, when the same conductor is
    # driven to 1 V. Said here rather than left to surface halfway through.
    if capacitance:
        out.extend(_grounded_face_shorts(dom, sim, boundary))
    # Two bodies that touch are one conductor and cannot hold two potentials.
    # The solver refuses that pairing outright, so say it here, before the
    # voxeliser spends minutes on the geometry that would be thrown away.
    for conflict in potentials_mod.conflicts(sim):
        out.append(potentials_mod.describe_conflict(conflict))

    # A floating body touching a Dirichlet wall is not floating -- the wall
    # holds it -- and the solver refuses it outright rather than pretending.
    # Unlike the ground-short check above this is not a capacitance-only
    # problem: it fails the very first solve.
    out.extend(_floating_face_shorts(dom, sim, boundary, floating))

    if not materials_mod.conductors(sim):
        out.append(
            "electrostatic run with no PEC bodies: nothing holds a potential, "
            "so the field has no source. Assign bodies to a PEC material.")
    elif not potentials:
        out.append(
            "no conductor is held at a potential: every one of them is either "
            "floating or grounded, so nothing drives the field. Press Set "
            "Potential and give at least one of them a voltage.")
    elif len(set(potentials.values())) == 1 and _all_conductors_driven(sim):
        out.append(
            "every conductor is at {:g} V, so the field is uniformly that "
            "potential and every charge is zero. Set at least two different "
            "potentials (a driven conductor and a ground).".format(
                next(iter(potentials.values()))))
    ignored = []
    if source_mod.find_sources(sim):
        ignored.append("point sources")
    if waveguide_mod.find_waveguide_ports(sim):
        ignored.append("waveguide ports")
    if lumped_mod.find_lumped_ports(sim):
        ignored.append("lumped ports")
    if monitors_mod.find_probes(sim):
        ignored.append("probes")
    if ignored:
        out.append(
            "electrostatic mode ignores {} — there is no time axis for them to "
            "act on.".format(", ".join(ignored)))
    return out


def _all_conductors_driven(sim):
    """True when every PEC body carries an explicit potential.

    The "everything is at one potential" warning only holds if there is nothing
    else in the model: one driven conductor plus a body that defaults to ground
    (or floats, and so is not at that potential at all) is a perfectly ordinary
    problem, and warning about it would be wrong.
    """
    from wavesim_workbench import materials as materials_mod

    return all(materials_mod.body_potential_is_set(body)
               for body, _name, _volts in materials_mod.conductors(sim))


def _floating_face_shorts(dom, sim, boundary, floating):
    """Warn about each floating conductor that reaches a Dirichlet domain face.

    Same geometry test as :func:`_grounded_face_shorts` -- the grid bounds, not
    the drawn box, because that is where the condition is applied -- but a
    harder consequence: a shorted *driven* conductor is only a problem once
    extraction drives it, while a shorted *floating* one has no solution at all
    and the solver raises on the first solve.
    """
    if not floating:
        return []
    dirichlet = {face for face, value in (boundary or {}).items()
                 if value != "neumann"}
    if not dirichlet:
        return []

    out = []
    contacts = _conductor_face_contacts(dom, sim)
    for name in sorted(floating):
        hit = sorted(contacts.get(name, set()) & dirichlet)
        if hit:
            out.append(
                "floating conductor {!r} reaches the domain face(s) {}, which "
                "are held at a potential. A conductor shorted to a driven wall "
                "is not floating — it is at that wall's potential — and the "
                "solver refuses it on the first solve. Move it off the face, "
                "set those faces to Symmetry, or give the body a potential "
                "instead.".format(name, ", ".join(hit)))
    return out


def _conductor_face_contacts(dom, sim):
    """``{name: {face key, ...}}`` for every conductor reaching a domain wall.

    The check is against the **grid** bounds (the node arrays), which is where a
    boundary condition is actually applied. Those now coincide with the drawn
    domain box -- the absorber lies inside it -- so the two readings agree.
    Shared by the two warnings below, which ask the same geometric question of
    different boundary conditions.
    """
    from wavesim_workbench import materials as materials_mod
    from wavesim_workbench import domain as domain_mod

    try:
        nodes = domain_mod.node_coords_m(dom)
    except Exception:
        return {}
    if not all(len(a) >= 2 for a in nodes):
        return {}
    lo = [float(a[0]) * _MM_PER_M for a in nodes]
    hi = [float(a[-1]) * _MM_PER_M for a in nodes]
    # Half the smallest cell: a body reaching within that of the wall lands on
    # the boundary node once voxelised.
    tol = 0.5 * min(min(float(a[i + 1] - a[i]) for i in range(len(a) - 1))
                    for a in nodes) * _MM_PER_M

    faces = (("xmin", 0, "XMin", lo), ("xmax", 0, "XMax", hi),
             ("ymin", 1, "YMin", lo), ("ymax", 1, "YMax", hi),
             ("zmin", 2, "ZMin", lo), ("zmax", 2, "ZMax", hi))
    out = {}
    for body, name, _volts in materials_mod.conductors(sim):
        shape = getattr(body, "Shape", None)
        if shape is None:
            continue
        bb = shape.BoundBox
        touching = {key for key, axis, attr, bound in faces
                    if abs(getattr(bb, attr) - bound[axis]) <= tol}
        if touching:
            out[name] = touching
    return out


def _grounded_face_shorts(dom, sim, boundary):
    """Warn about each conductor that reaches a Ground domain face.

    Extraction drives every conductor to 1 V in turn, so a conductor touching a
    face held at 0 V has no solution then even though the potential solve before
    it was fine.
    """
    grounded = {face for face, value in (boundary or {}).items()
                if value == "ground"}
    out = []
    for name, touching in sorted(_conductor_face_contacts(dom, sim).items()):
        hit = sorted(touching & grounded)
        if hit:
            out.append(
                "conductor {!r} reaches the grounded domain face(s) {}, so "
                "extracting its capacitance shorts it to the wall and the run "
                "will fail there. Set those faces to Symmetry (right for a "
                "shielded structure — the mutual capacitances stay exact), add "
                "background spacing, or clear Extract capacitance."
                .format(name, ", ".join(hit)))
    return out

