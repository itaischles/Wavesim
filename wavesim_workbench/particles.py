# -*- coding: utf-8 -*-
"""Particle tracking: sources on faces, monitor planes, and the run settings.

A *Particle tracking* simulation (``Simulation.SolverMode``) solves the
electrostatic field of the PEC bodies held at their potentials (Set Potential),
adds the magnetic field of any Set Current loops, and tracks a steady beam
through them, iterated to self-consistency with its own space charge. This
module holds what that mode adds to the document:

* **Particle Source** -- one or more faces of the model that emit a species
  (electrons, protons or ions; sources of different species share a run),
  with an emission model: a fixed current, the space-charge limit
  (Child-Langmuir), thermionic emission or field emission. A face of a PEC
  body emits along its outward normal; ``Reverse`` turns it round.
* **Particle Monitor** -- a plane, or a disc of it, recording every particle
  that crosses it (where, with what energy, carrying what current).
* The **settings** on the Simulation (group *Particle tracking*): whether
  space charge and the beam's own magnetic field are included, and how
  the self-consistent iteration converges. The Simulation panel edits them.

Importing this module registers ``Wavesim_AddParticleSource`` and
``Wavesim_AddParticleMonitor`` when a GUI is available.
"""

import math
import os

import FreeCAD

from wavesim_workbench.paths import ICONS_DIR

try:
    import FreeCADGui as Gui
    _GUI_AVAILABLE = True
except ImportError:                                   # headless (freecadcmd)
    Gui = None
    _GUI_AVAILABLE = False


SOURCE_ICON = os.path.join(ICONS_DIR, "particle_source.svg")
MONITOR_ICON = os.path.join(ICONS_DIR, "particle_monitor.svg")

_TYPE_PROP = "WavesimType"
SOURCE_TYPE = "ParticleSource"
MONITOR_TYPE = "ParticleMonitor"
_MM_PER_M = 1000.0

# Physical constants (CODATA 2018), as the solver's.
_Q_E = 1.602176634e-19
_M_E = 9.1093837015e-31
_M_P = 1.67262192369e-27
_AMU = 1.66053906660e-27

# Colours: the source amber of the sources group (its start points darker so
# they show on a grey face), the monitor teal.
_SOURCE_COLOR = (0.878, 0.569, 0.184)
_START_POINT_COLOR = (0.55, 0.25, 0.02)
_MONITOR_COLOR = (0.310, 0.725, 0.647)


# --------------------------------------------------------------------------- #
# Run settings on the Simulation
# --------------------------------------------------------------------------- #

_SETTINGS_GROUP = "Particle tracking"

# name: (type, default, doc)
_SETTINGS = (
    ("SpaceCharge", "App::PropertyBool", True,
     "Include the beam's own space charge: the beam and the field are "
     "iterated until they agree (Gun iteration). Off, the beam is tracked "
     "once through the electrodes' field."),
    ("BeamMagneticField", "App::PropertyBool", True,
     "With space charge: include the magnetic field of the beam's own "
     "current. Its force is beta^2 times the space-charge force, so it only "
     "matters for fast beams."),
    ("Relaxation", "App::PropertyFloat", 0.3,
     "Fraction of each iteration's change in space charge and emitted "
     "current taken, between 0 and 1. Lower converges more slowly but more "
     "surely."),
    ("ConvergenceTolerance", "App::PropertyFloat", 1.0e-3,
     "The iteration stops when the beam's charge and the emitted current "
     "change by less than this fraction from one pass to the next."),
    ("MaxIterations", "App::PropertyInteger", 30,
     "Upper limit on the number of space-charge iterations."),
    ("StepCellFraction", "App::PropertyFloat", 0.25,
     "Largest step of a trajectory, as a fraction of the cell it is in."),
    ("RecordedTrajectories", "App::PropertyInteger", 500,
     "How many trajectories to keep for display. All of them are tracked; "
     "this only limits what is drawn."),
)


def ensure_settings(sim):
    """Add the particle-tracking settings to *sim* if it lacks them (idempotent)."""
    for name, kind, default, doc in _SETTINGS:
        if hasattr(sim, name):
            continue
        sim.addProperty(kind, name, _SETTINGS_GROUP, doc)
        if kind == "App::PropertyEnumeration":
            setattr(sim, name, list(default))
            setattr(sim, name, default[0])
        else:
            setattr(sim, name, default)


def write_settings(sim, **values):
    """Write particle-tracking settings by property name; ``None`` is skipped.

    The single write path of the Simulation panel and the scripting API. The
    caller owns the transaction.
    """
    ensure_settings(sim)
    known = {name for name, *_rest in _SETTINGS}
    for name, value in values.items():
        if name not in known:
            raise KeyError("unknown particle setting {!r}".format(name))
        if value is not None:
            setattr(sim, name, value)


def settings_spec(sim):
    """The run settings of the ``particles`` block of job.json."""
    ensure_settings(sim)
    return {
        "space_charge": bool(sim.SpaceCharge),
        "self_magnetic": bool(sim.BeamMagneticField),
        "relaxation": min(max(float(sim.Relaxation), 1.0e-3), 1.0),
        "tolerance": float(sim.ConvergenceTolerance),
        "max_iterations": max(int(sim.MaxIterations), 1),
        "cell_fraction": min(max(float(sim.StepCellFraction), 1.0e-3), 1.0),
        "max_tracks": max(int(sim.RecordedTrajectories), 0),
    }


# --------------------------------------------------------------------------- #
# Particle Source
# --------------------------------------------------------------------------- #

SPECIES_LABELS = ["Electron", "Proton", "Ion"]
_ION_PROPS = ("IonChargeState", "IonMassAmu")

MODEL_LABELS = ["Fixed current", "Space-charge limited", "Thermionic",
                "Field emission (Fowler-Nordheim)"]
MODEL_TOKENS = dict(zip(MODEL_LABELS, ("fixed", "space_charge_limited",
                                       "thermionic", "fowler_nordheim")))
# Which properties each model reads (the rest are hidden in the editor).
_MODEL_PROPS = {
    "fixed": ("Current",),
    "space_charge_limited": (),
    "thermionic": ("Temperature", "WorkFunction"),
    "fowler_nordheim": ("WorkFunction", "FieldEnhancement"),
}
_MODEL_ONLY = ("Current", "Temperature", "WorkFunction", "FieldEnhancement")


class ParticleSourceObject:
    """``Proxy`` of a Particle Source: faces that emit, and how much.

    Properties (group *Particle Source*):
        ``Faces``            -- the emitting faces (links to body sub-elements).
        ``Species``          -- one of :data:`SPECIES_LABELS`; an ``Ion`` has
                                ``IonChargeState`` (e) and ``IonMassAmu``.
        ``EmissionModel``    -- one of :data:`MODEL_LABELS`.
        ``Current``          -- A, the fixed-current model's total.
        ``Temperature``      -- K, thermionic.
        ``WorkFunction``     -- eV, thermionic and field emission.
        ``FieldEnhancement`` -- the field emitter's beta.
        ``StartEnergy``      -- eV, the kinetic energy particles start with.
        ``StartPointsPerCell`` -- start points per square of the local grid
                                cell, spread evenly over the faces.
        ``ConeHalfAngle``    -- deg; with ``ConeRings`` > 0 every start
                                point emits over a cone of directions.
        ``ConeRings``        -- rings of directions in that cone (0: none).
        ``Reverse``          -- emit against the face's outward normal.
    """

    def __init__(self, obj):
        self.Type = SOURCE_TYPE
        obj.Proxy = self
        self._ensure(obj)

    def _ensure(self, obj):
        def add(kind, name, doc, value=None):
            if hasattr(obj, name):
                return False
            obj.addProperty(kind, name, "Particle Source", doc)
            if value is not None:
                setattr(obj, name, value)
            return True

        if not hasattr(obj, _TYPE_PROP):
            obj.addProperty("App::PropertyString", _TYPE_PROP, "Wavesim",
                            "Marks this object as a Wavesim particle source")
            setattr(obj, _TYPE_PROP, SOURCE_TYPE)
            obj.setEditorMode(_TYPE_PROP, 1)
        add("App::PropertyLinkSubList", "Faces",
            "The faces particles are emitted from")
        if add("App::PropertyEnumeration", "Species",
               "What the source emits. 'Ion' uses IonChargeState and "
               "IonMassAmu."):
            obj.Species = SPECIES_LABELS
            obj.Species = SPECIES_LABELS[0]
        add("App::PropertyInteger", "IonChargeState",
            "Ion only: the charge in elementary charges (negative for a "
            "negative ion)", 1)
        add("App::PropertyFloat", "IonMassAmu",
            "Ion only: the mass in atomic mass units", 1.0)
        if add("App::PropertyEnumeration", "EmissionModel",
               "How the emitted current is set"):
            obj.EmissionModel = MODEL_LABELS
            obj.EmissionModel = MODEL_LABELS[0]
        add("App::PropertyFloat", "Current",
            "Fixed current: the total emitted current in amperes, shared "
            "over the faces by area", 1.0e-3)
        add("App::PropertyFloat", "Temperature",
            "Thermionic: cathode temperature in kelvin", 1500.0)
        add("App::PropertyFloat", "WorkFunction",
            "Thermionic and field emission: work function in eV", 4.5)
        add("App::PropertyFloat", "FieldEnhancement",
            "Field emission: the factor beta by which the local field "
            "exceeds the macroscopic one (tips, roughness)", 1.0)
        add("App::PropertyFloat", "StartEnergy",
            "Kinetic energy particles start with, in eV", 0.1)
        add("App::PropertyFloat", "StartPointsPerCell",
            "How many trajectories start per square of the local grid cell "
            "(its smallest side) of emitting surface, spread evenly over it",
            1.0)
        add("App::PropertyFloat", "ConeHalfAngle",
            "Half-angle in degrees of a cone of emission directions around "
            "the normal (used when ConeRings > 0)", 0.0)
        add("App::PropertyInteger", "ConeRings",
            "Rings of directions spread over the cone (0: along the normal "
            "only)", 0)
        add("App::PropertyBool", "Reverse",
            "Emit against the face's outward normal", False)
        sync_model_editor_modes(obj)

    def onDocumentRestored(self, obj):
        obj.Proxy = self
        self._ensure(obj)

    def onChanged(self, obj, prop):
        if prop in ("EmissionModel", "Species"):
            sync_model_editor_modes(obj)

    def execute(self, obj):
        pass

    def dumps(self):
        return {"Type": SOURCE_TYPE}

    def loads(self, state):
        self.Type = SOURCE_TYPE
        return None

    __getstate__ = dumps
    __setstate__ = loads


def emission_model(obj):
    """The job token of *obj*'s emission model."""
    return MODEL_TOKENS.get(str(getattr(obj, "EmissionModel", "")), "fixed")


def sync_model_editor_modes(obj):
    """Hide the parameters the chosen emission model and species do not read."""
    used = _MODEL_PROPS.get(emission_model(obj), ())
    for name in _MODEL_ONLY:
        if hasattr(obj, name):
            obj.setEditorMode(name, 0 if name in used else 2)
    ion = str(getattr(obj, "Species", "")) == "Ion"
    for name in _ION_PROPS:
        if hasattr(obj, name):
            obj.setEditorMode(name, 0 if ion else 2)


def species_spec(obj):
    """``{"name", "charge", "mass"}`` (C, kg) of what source *obj* emits."""
    label = str(getattr(obj, "Species", "Electron"))
    if label == "Proton":
        return {"name": "proton", "charge": _Q_E, "mass": _M_P}
    if label == "Ion":
        z = int(obj.IonChargeState)
        if z == 0:
            raise ValueError("particle source '{}': an ion with charge state 0 "
                             "is not deflected by any field; set its "
                             "IonChargeState".format(obj.Label))
        return {"name": "ion {:+d} ({:g} u)".format(z, float(obj.IonMassAmu)),
                "charge": z * _Q_E, "mass": float(obj.IonMassAmu) * _AMU}
    return {"name": "electron", "charge": -_Q_E, "mass": _M_E}


def is_particle_source(obj):
    return getattr(obj, _TYPE_PROP, None) == SOURCE_TYPE


def is_particle_monitor(obj):
    return getattr(obj, _TYPE_PROP, None) == MONITOR_TYPE


def _child_group(sim, name):
    for child in getattr(sim, "Group", []):
        if child.Name == name or child.Label == name:
            return child
    return sim


def find_sources(sim):
    """Every Particle Source under *sim*."""
    return [o for o in getattr(_child_group(sim, "Sources"), "Group", [])
            if is_particle_source(o)]


def find_monitors(sim):
    """Every Particle Monitor under *sim*."""
    return [o for o in getattr(_child_group(sim, "Monitors"), "Group", [])
            if is_particle_monitor(o)]


def source_faces(obj):
    """``[(body, subname, face)]`` for every face *obj* emits from, in world
    coordinates. A link to a face that no longer exists is skipped."""
    import Part

    out = []
    for body, subs in getattr(obj, "Faces", []) or []:
        for sub in subs or ():
            if not str(sub).startswith("Face"):
                continue
            try:
                face = Part.getShape(body, sub, needSubElement=True)
            except Exception:                              # noqa: BLE001
                continue
            if face is not None and not face.isNull() and face.Area > 0.0:
                out.append((body, sub, face))
    return out


# Start points are a blue-noise sample of the faces: candidates covering a
# face densely are taken in a fixed shuffled order, each kept only if no kept
# point lies within the spacing r. That leaves about this many points per r²
# on flat and curved faces alike, which sets r from the density asked for.
_POINTS_PER_R2 = 0.62
# Candidates: a mesh with edges of _CANDIDATE_EDGE·r, each triangle split
# into _CANDIDATE_SPLIT² similar ones whose centres are the candidates.
_CANDIDATE_EDGE = 2.0
_CANDIDATE_SPLIT = 4
# Above this many start points per source, the export warns that tracking
# will be slow.
_MANY_START_POINTS = 20000
# The source panel redraws as values change only below this many start
# points; sampling takes about 0.15 s per 1000.
_LIVE_PREVIEW_POINTS = 10000


def start_points_per_cell(obj):
    return max(float(getattr(obj, "StartPointsPerCell", 1.0)), 1.0e-3)


def spacing_for_density(cell_mm, per_cell):
    """Spacing (mm) of start points that gives *per_cell* per *cell_mm*²."""
    return float(cell_mm) * math.sqrt(_POINTS_PER_R2
                                      / max(float(per_cell), 1.0e-6))


def local_cell_mm(nodes_mm, box):
    """The smallest grid spacing (mm) at a face with bounding box *box* (mm).

    *nodes_mm* is ``(x, y, z)``: the grid's node coordinates in world mm.
    Only the axes the face extends along count, and only the cells its box
    overlaps: a flat cathode in z is sampled by its cells' x and y sides, not
    by a z spacing refined to resolve the gap in front of it.
    """
    spans = ((box.XMin, box.XMax), (box.YMin, box.YMax), (box.ZMin, box.ZMax))
    along = [i for i, (lo, hi) in enumerate(spans) if hi - lo > 1.0e-6]
    best = None
    for i in along or range(3):
        lo, hi = spans[i]
        nodes = [float(v) for v in nodes_mm[i]]
        cells = list(zip(nodes, nodes[1:]))
        if not cells:
            continue
        widths = ([b - a for a, b in cells if b >= lo and a <= hi]
                  or [b - a for a, b in cells])
        width = min(widths)
        best = width if best is None else min(best, width)
    return best


def _mesh_face(face, edge_mm):
    """``(points, triangles)`` of *face* with edges of about *edge_mm*.

    Netgen meshes the face, curved or trimmed, with points inside it; Mefisto
    is the fallback, then the face's own tessellation.
    """
    edge = max(float(edge_mm), 1.0e-4)
    try:
        import MeshPart
    except ImportError:
        MeshPart = None
    if MeshPart is not None:
        netgen = {"Fineness": 2, "SecondOrder": 0, "Optimize": 1,
                  "AllowQuad": 0}
        for options in (netgen, {}):
            try:
                mesh = MeshPart.meshFromShape(Shape=face, MaxLength=edge,
                                              **options)
            except Exception:                              # noqa: BLE001
                continue
            if mesh.CountFacets:
                return mesh.Topology
    return face.tessellate(0.05 * edge)


def _candidates(face, spacing):
    """Points covering *face* densely: the centres of the sub-triangles of a
    mesh of it. They lie on the mesh's flat triangles; a kept point is moved
    onto the surface afterwards."""
    import numpy as np

    points, triangles = _mesh_face(face, _CANDIDATE_EDGE * spacing)
    if not triangles:
        return []
    v = np.array([(p.x, p.y, p.z) for p in points])[np.asarray(triangles)]
    m = _CANDIDATE_SPLIT
    bary = []
    for i in range(m):
        for j in range(m - i):
            bary.append(((i + 1 / 3) / m, (j + 1 / 3) / m))
            if i + j < m - 1:
                bary.append(((i + 2 / 3) / m, (j + 2 / 3) / m))
    s, w = np.array(bary).T
    a, b, c = v[:, 0, None, :], v[:, 1, None, :], v[:, 2, None, :]
    pts = (a * (1.0 - s - w)[None, :, None] + b * s[None, :, None]
           + c * w[None, :, None]).reshape(-1, 3)
    return [tuple(p) for p in pts.tolist()]


def _sample_face(face, spacing):
    """Points on *face* no two closer than *spacing* (mm), spread evenly.

    The candidates are taken in a fixed shuffled order: the same face gives
    the same points every time.
    """
    import random

    cands = _candidates(face, spacing)
    random.Random(0).shuffle(cands)
    r2 = spacing * spacing
    inv = 1.0 / spacing
    floor = math.floor
    cells = {}
    kept = []
    for p in cands:
        i, j, k = floor(p[0] * inv), floor(p[1] * inv), floor(p[2] * inv)
        near = False
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    for q in cells.get((i + di, j + dj, k + dk), ()):
                        dx, dy, dz = p[0] - q[0], p[1] - q[1], p[2] - q[2]
                        if dx * dx + dy * dy + dz * dz < r2:
                            near = True
                            break
                    if near:
                        break
                if near:
                    break
            if near:
                break
        if not near:
            cells.setdefault((i, j, k), []).append(p)
            kept.append(p)
    return kept


def sample_faces(obj, spacing_mm):
    """``(points_mm, normals, areas_mm2)``: where *obj*'s trajectories start.

    *spacing_mm* is the spacing, or a function of the face giving it. Each
    point lies on its face, with the face's outward normal there (inward with
    ``Reverse``), and stands for an equal share of its face's area.
    """
    sign = -1.0 if bool(getattr(obj, "Reverse", False)) else 1.0
    pts, nrm, areas = [], [], []
    for _body, _sub, face in source_faces(obj):
        spacing = spacing_mm(face) if callable(spacing_mm) else spacing_mm
        kept = _sample_face(face, max(float(spacing), 1.0e-4))
        if not kept:
            continue
        share = face.Area / len(kept)
        for x, y, z in kept:
            p = FreeCAD.Vector(x, y, z)
            try:
                u, v = face.Surface.parameter(p)
                n = face.normalAt(u, v)
                p = face.valueAt(u, v)
            except Exception:                              # noqa: BLE001
                continue
            pts.append((p.x, p.y, p.z))
            nrm.append((sign * n.x, sign * n.y, sign * n.z))
            areas.append(share)
    return pts, nrm, areas


def owner_simulation(obj):
    """The Simulation holding *obj* (in its Sources group), or ``None``."""
    from wavesim_workbench import domain as domain_mod

    level = [obj]
    for _depth in range(3):
        level = [p for o in level for p in getattr(o, "InList", [])]
        for parent in level:
            if (hasattr(parent, "Group")
                    and domain_mod.find_domain(parent) is not None):
                return parent
    return None


def grid_nodes_mm(obj, source=None):
    """World-mm grid nodes per axis of *obj*'s simulation, from its Domain.

    Before the Domain is sized (no body has a material yet) the nodes are a
    uniform lattice of the Domain's cell size over the faces of *source*
    (default *obj*), so the start points can be previewed anyway. ``None``
    without a Domain.
    """
    from wavesim_workbench import domain as domain_mod

    dom = domain_mod.find_domain(owner_simulation(obj))
    if dom is None:
        return None
    nodes = domain_mod.node_coords_mm(dom)
    if all(len(axis) >= 2 for axis in nodes):
        return nodes
    box = FreeCAD.BoundBox()
    for _body, _sub, face in source_faces(source if source is not None
                                          else obj):
        box.add(face.BoundBox)
    if not box.isValid():
        return None
    out = []
    for lo, hi, d in zip((box.XMin, box.YMin, box.ZMin),
                         (box.XMax, box.YMax, box.ZMax),
                         domain_mod.cell_sizes_m(dom)):
        d *= _MM_PER_M
        if d <= 0.0:
            return None
        n = int(math.ceil((hi - lo) / d)) + 1
        out.append([lo + i * d for i in range(n + 1)])
    return tuple(out)


def start_points(obj, nodes_mm):
    """``(points_mm, normals, areas_mm2)``: the start points of *obj*.

    ``StartPointsPerCell`` points per square of each face's local cell
    (*nodes_mm*: the grid's world-mm node coordinates per axis), spread
    evenly. The job and the 3D view use the same points.
    """
    per_cell = start_points_per_cell(obj)

    def spacing(face):
        cell = local_cell_mm(nodes_mm, face.BoundBox)
        if cell is None:
            cell = math.sqrt(face.Area)
        return spacing_for_density(cell, per_cell)

    return sample_faces(obj, spacing)


def estimated_start_points(obj, nodes_mm):
    """About how many start points :func:`start_points` gives, without
    sampling."""
    per_cell = start_points_per_cell(obj)
    total = 0.0
    for _body, _sub, face in source_faces(obj):
        cell = local_cell_mm(nodes_mm, face.BoundBox)
        if cell:
            total += per_cell * face.Area / cell ** 2
    return int(round(total))


def emitter_spec(obj, origin_m, nodes_mm):
    """The job.json ``particles.emitters`` entry for *obj*, or ``None``.

    *nodes_mm* are the job grid's node coordinates per axis, in world mm.
    """
    pts, nrm, areas = start_points(obj, nodes_mm)
    if not pts:
        return None
    model = emission_model(obj)
    spec = {
        "name": str(obj.Label),
        "model": model,
        "species": species_spec(obj),
        "points": [[x / _MM_PER_M - origin_m[0], y / _MM_PER_M - origin_m[1],
                    z / _MM_PER_M - origin_m[2]] for x, y, z in pts],
        "normals": [list(n) for n in nrm],
        "areas": [a / _MM_PER_M ** 2 for a in areas],
        "energy_eV": max(float(obj.StartEnergy), 0.0),
        "half_angle_deg": max(float(obj.ConeHalfAngle), 0.0),
        "n_cone": max(int(obj.ConeRings), 0),
    }
    if model == "fixed":
        spec["current"] = float(obj.Current)
    if model == "thermionic":
        spec["temperature"] = float(obj.Temperature)
    if model in ("thermionic", "fowler_nordheim"):
        spec["work_function"] = float(obj.WorkFunction)
    if model == "fowler_nordheim":
        spec["beta"] = float(obj.FieldEnhancement)
    return spec


def describe_source(obj):
    """Short text for the tree label: species, model and its main number."""
    species = str(getattr(obj, "Species", "Electron")).lower() + "s"
    model = emission_model(obj)
    if model == "fixed":
        what = "{:g} A".format(float(obj.Current))
    elif model == "thermionic":
        what = "thermionic, {:g} K".format(float(obj.Temperature))
    elif model == "fowler_nordheim":
        what = "field emission"
    else:
        what = "space-charge limited"
    return "{}, {}".format(species, what)


def auto_source_label(obj):
    return "Particle Source ({})".format(describe_source(obj))


def create_source(doc, sim, faces=None):
    """Add a Particle Source to *sim*'s Sources group; the caller owns the
    transaction. *faces* is a ``[(body, [subnames])]`` link list."""
    obj = doc.addObject("App::FeaturePython", "ParticleSource")
    ParticleSourceObject(obj)
    if faces:
        obj.Faces = faces
    obj.Label = auto_source_label(obj)
    if _GUI_AVAILABLE and obj.ViewObject is not None:
        ParticleSourceViewProvider(obj.ViewObject)
    _child_group(sim, "Sources").addObject(obj)
    return obj


# --------------------------------------------------------------------------- #
# Particle Monitor
# --------------------------------------------------------------------------- #

class ParticleMonitorObject:
    """``Proxy`` of a Particle Monitor: a plane that records crossings.

    ``Center`` (world mm) and ``Normal`` place the plane; crossings in the
    direction of ``Normal`` count positive (backward ones, negative). A
    ``Radius`` above zero limits it to a disc around ``Center``.
    """

    def __init__(self, obj):
        self.Type = MONITOR_TYPE
        obj.Proxy = self
        self._ensure(obj)

    def _ensure(self, obj):
        if not hasattr(obj, _TYPE_PROP):
            obj.addProperty("App::PropertyString", _TYPE_PROP, "Wavesim",
                            "Marks this object as a Wavesim particle monitor")
            setattr(obj, _TYPE_PROP, MONITOR_TYPE)
            obj.setEditorMode(_TYPE_PROP, 1)
        if not hasattr(obj, "Center"):
            obj.addProperty("App::PropertyVector", "Center", "Particle Monitor",
                            "A point of the plane, world coordinates (mm)")
        if not hasattr(obj, "Normal"):
            obj.addProperty("App::PropertyVector", "Normal", "Particle Monitor",
                            "The plane's normal: crossings along it count "
                            "positive")
            obj.Normal = FreeCAD.Vector(0, 0, 1)
        if not hasattr(obj, "Radius"):
            obj.addProperty("App::PropertyLength", "Radius", "Particle Monitor",
                            "Record only within this distance of Center "
                            "(0: the whole plane)")
        if not hasattr(obj, "DisplaySize"):
            obj.addProperty("App::PropertyLength", "DisplaySize",
                            "Particle Monitor",
                            "Size the plane is drawn at when Radius is 0")
            obj.DisplaySize = 10.0
            obj.setEditorMode("DisplaySize", 2)

    def onDocumentRestored(self, obj):
        obj.Proxy = self
        self._ensure(obj)

    def execute(self, obj):
        pass

    def dumps(self):
        return {"Type": MONITOR_TYPE}

    def loads(self, state):
        self.Type = MONITOR_TYPE
        return None

    __getstate__ = dumps
    __setstate__ = loads


def monitor_spec(obj, origin_m):
    """The job.json ``particles.monitors`` entry for *obj*."""
    n = FreeCAD.Vector(obj.Normal)
    if n.Length <= 0.0:
        n = FreeCAD.Vector(0, 0, 1)
    n.normalize()
    c = obj.Center
    radius = float(obj.Radius.Value) / _MM_PER_M
    return {
        "name": str(obj.Label),
        "origin": [c.x / _MM_PER_M - origin_m[0], c.y / _MM_PER_M - origin_m[1],
                   c.z / _MM_PER_M - origin_m[2]],
        "normal": [n.x, n.y, n.z],
        "radius": radius if radius > 0.0 else None,
    }


def _domain_box(sim):
    from wavesim_workbench import domain as domain_mod

    dom = domain_mod.find_domain(sim)
    mn = getattr(dom, "DomainMin", None) if dom is not None else None
    mx = getattr(dom, "DomainMax", None) if dom is not None else None
    if mn is None or mx is None or (mx - mn).Length <= 1.0e-9:
        return None
    return mn, mx


def create_monitor(doc, sim):
    """Add a Particle Monitor (domain centre, normal +z); the caller owns the
    transaction."""
    obj = doc.addObject("App::FeaturePython", "ParticleMonitor")
    ParticleMonitorObject(obj)
    box = _domain_box(sim)
    if box is not None:
        mn, mx = box
        obj.Center = (mn + mx) * 0.5
        obj.DisplaySize = max(mx.x - mn.x, mx.y - mn.y, mx.z - mn.z)
    obj.Label = "Particle Monitor"
    if _GUI_AVAILABLE and obj.ViewObject is not None:
        ParticleMonitorViewProvider(obj.ViewObject)
    _child_group(sim, "Monitors").addObject(obj)
    return obj


# --------------------------------------------------------------------------- #
# job.json
# --------------------------------------------------------------------------- #

def job_spec(sim, vox, nodes_mm):
    """The job.json keys that turn an electrostatic spec into particle tracking.

    Layered on top of the electrostatic keys (the field is the same field):
    ``mode``, the ``particles`` block and, when the document has Set Current
    loops, a ``magnetostatic`` block carrying them for the external magnetic
    field. *nodes_mm* are the grid's node coordinates per axis (world mm),
    which set the density of the emitting faces' start points.
    """
    from wavesim_workbench import current_loop as loop_mod
    from wavesim_workbench import current_port as port_mod
    from wavesim_workbench import domain as domain_mod
    from wavesim_workbench import monitors as monitors_mod
    from wavesim_workbench.commands import MODE_PARTICLES

    origin_m = vox["origin_m"]
    emitters = []
    for src in find_sources(sim):
        spec = emitter_spec(src, origin_m, nodes_mm)
        if spec is None:
            FreeCAD.Console.PrintWarning(
                "Wavesim: particle source '{}' has no face to emit from; it is "
                "skipped. Select faces in the 3D view and use Add Particle "
                "Source, or edit its Faces.\n".format(src.Label))
            continue
        n = len(spec["points"])
        FreeCAD.Console.PrintMessage(
            "Wavesim: particle source '{}' starts {} trajectories.\n".format(
                src.Label, n))
        if n > _MANY_START_POINTS:
            FreeCAD.Console.PrintWarning(
                "Wavesim: particle source '{}' has {} start points; tracking "
                "will be slow. Lower its StartPointsPerCell.\n".format(
                    src.Label, n))
        emitters.append(spec)
    if not emitters:
        FreeCAD.Console.PrintWarning(
            "Wavesim: no particle source with a face to emit from: the run "
            "has nothing to track.\n")
    particles = {
        "emitters": emitters,
        "monitors": [monitor_spec(m, origin_m) for m in find_monitors(sim)],
    }
    particles.update(settings_spec(sim))
    out = {"mode": MODE_PARTICLES, "particles": particles}

    deflection = monitors_mod._path_deflection_mm(sim)
    loops = [s for s in (loop_mod.loop_spec(o, origin_m, deflection)
                         for o in loop_mod.find_current_loops(sim)) if s]
    if loops:
        out["magnetostatic"] = {
            "boundary": domain_mod.magnetostatic_boundary(
                domain_mod.find_domain(sim)),
            "loops": loops,
        }
    if port_mod.find_current_ports(sim):
        FreeCAD.Console.PrintWarning(
            "Wavesim: DC Current Ports do not steer particles; only Set "
            "Current loops add a magnetic field to a particle tracking run.\n")
    return out


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #

if _GUI_AVAILABLE:

    from wavesim_workbench import labels as labels_mod
    from wavesim_workbench.commands import (active_simulation,
                                            is_particle_tracking)

    def _qt():
        try:
            from PySide import QtWidgets, QtCore
        except ImportError:
            from PySide import QtGui as QtWidgets, QtCore
        return QtWidgets, QtCore

    def _ok_cancel():
        QtWidgets, _QtCore = _qt()
        buttons = QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        return int(getattr(buttons, "value", buttons))

    def _float_edit(value, tooltip=""):
        """A line edit for numbers that may need an exponent (1e-3)."""
        QtWidgets, _QtCore = _qt()
        edit = QtWidgets.QLineEdit("{:g}".format(float(value)))
        validator = QtWidgets.QDoubleValidator() if hasattr(
            QtWidgets, "QDoubleValidator") else None
        if validator is None:
            from PySide import QtGui
            validator = QtGui.QDoubleValidator()
        edit.setValidator(validator)
        if tooltip:
            edit.setToolTip(tooltip)
        return edit

    def _read_float(edit, fallback):
        try:
            return float(edit.text())
        except ValueError:
            return float(fallback)

    def selected_faces():
        """``[(body, [subnames])]`` of the faces selected in the 3D view."""
        out = []
        for sel in Gui.Selection.getSelectionEx():
            subs = [s for s in sel.SubElementNames if str(s).startswith("Face")]
            if subs:
                out.append((sel.Object, subs))
        return out

    class SettingsBox:
        """The *Particle tracking* group of the Simulation panel.

        ``widget`` is the group box to add to the panel; :meth:`values` returns
        the settings as typed, for :func:`write_settings`.
        """

        def __init__(self, sim):
            QtWidgets, _QtCore = _qt()
            ensure_settings(sim)
            box = QtWidgets.QGroupBox("Particle tracking")
            form = QtWidgets.QFormLayout(box)

            self._space_charge = QtWidgets.QCheckBox(
                "Space charge (iterate beam and field to agreement)")
            self._space_charge.setChecked(bool(sim.SpaceCharge))
            self._space_charge.setToolTip(
                "The beam's own charge changes the field that steers it, and "
                "sets how much a space-charge-limited cathode emits. The beam "
                "and the field are iterated until they agree (Gun iteration). "
                "Off: one pass through the electrodes' field.")
            form.addRow(self._space_charge)
            self._self_b = QtWidgets.QCheckBox("Beam's own magnetic field")
            self._self_b.setChecked(bool(sim.BeamMagneticField))
            self._self_b.setToolTip(
                "The magnetic field of the beam current. Its force is beta^2 "
                "times the space-charge force: negligible for slow beams, "
                "nearly cancelling it for relativistic ones.")
            form.addRow(self._self_b)
            self._relax = QtWidgets.QDoubleSpinBox()
            self._relax.setRange(0.01, 1.0)
            self._relax.setSingleStep(0.05)
            self._relax.setValue(float(sim.Relaxation))
            self._relax.setToolTip("Fraction of each iteration's change taken. "
                                   "Lower is slower but steadier.")
            form.addRow("Relaxation:", self._relax)
            self._tol = _float_edit(sim.ConvergenceTolerance,
                                    "Stop when charge and current change by "
                                    "less than this fraction per iteration")
            form.addRow("Tolerance:", self._tol)
            self._iters = QtWidgets.QSpinBox()
            self._iters.setRange(1, 500)
            self._iters.setValue(int(sim.MaxIterations))
            form.addRow("Max iterations:", self._iters)
            self._cell = QtWidgets.QDoubleSpinBox()
            self._cell.setRange(0.01, 1.0)
            self._cell.setSingleStep(0.05)
            self._cell.setValue(float(sim.StepCellFraction))
            self._cell.setToolTip("Largest trajectory step, as a fraction of "
                                  "the local cell")
            form.addRow("Step (cell fraction):", self._cell)
            self._tracks = QtWidgets.QSpinBox()
            self._tracks.setRange(0, 1000000)
            self._tracks.setValue(int(sim.RecordedTrajectories))
            self._tracks.setToolTip("How many trajectories are kept for "
                                    "display (all are tracked)")
            form.addRow("Trajectories shown:", self._tracks)

            self._form = form
            self._space_charge.toggled.connect(self._on_space_charge)
            self._on_space_charge(self._space_charge.isChecked())
            self.widget = box

        def _on_space_charge(self, on):
            for w in (self._self_b, self._relax, self._tol, self._iters):
                w.setEnabled(bool(on))

        def values(self):
            return {
                "SpaceCharge": self._space_charge.isChecked(),
                "BeamMagneticField": self._self_b.isChecked(),
                "Relaxation": self._relax.value(),
                "ConvergenceTolerance": _read_float(self._tol, 1.0e-3),
                "MaxIterations": self._iters.value(),
                "StepCellFraction": self._cell.value(),
                "RecordedTrajectories": self._tracks.value(),
            }

    # ----------------------------------------------------------------- #
    # View providers
    # ----------------------------------------------------------------- #

    class ParticleSourceViewProvider:
        """Draws what a Particle Source emits.

        Arrows show the initial direction of motion at a sample of the start
        points (about 60): along the emission normal, and, with a cone
        (``ConeRings`` > 0), the cone's edge as a fan of rays. Their length is
        only a drawing scale. Display mode *Start points* adds a dot at every
        point a trajectory starts from.
        """

        #: Arrows drawn, at most.
        ARROWS = 60
        #: Rays drawing a cone's edge.
        CONE_RAYS = 8

        def __init__(self, vobj):
            vobj.Proxy = self

        def attach(self, vobj):
            from pivy import coin

            self.Object = vobj.Object
            self._preview = None

            arrows = coin.SoSeparator()
            color = coin.SoBaseColor()
            color.rgb.setValue(*_SOURCE_COLOR)
            arrows.addChild(color)
            style = coin.SoDrawStyle()
            style.lineWidth = 2
            arrows.addChild(style)
            self._coords = coin.SoCoordinate3()
            arrows.addChild(self._coords)
            self._lines = coin.SoIndexedLineSet()
            arrows.addChild(self._lines)

            dots = coin.SoSeparator()
            dot_color = coin.SoBaseColor()
            dot_color.rgb.setValue(*_START_POINT_COLOR)
            dots.addChild(dot_color)
            dot_style = coin.SoDrawStyle()
            dot_style.pointSize = 4
            dots.addChild(dot_style)
            self._start_coords = coin.SoCoordinate3()
            dots.addChild(self._start_coords)
            dots.addChild(coin.SoPointSet())

            with_dots = coin.SoSeparator()
            with_dots.addChild(dots)
            with_dots.addChild(arrows)
            vobj.addDisplayMode(arrows, "Arrows")
            vobj.addDisplayMode(with_dots, "Start points")
            self._rebuild()

        def _source(self):
            """What is drawn: the panel's unapplied values while it previews
            them, else the object."""
            preview = getattr(self, "_preview", None)
            return preview if preview is not None else self.Object

        def preview(self, source, redraw=True):
            """Draw *source* (the panel's values: ``Faces``, ``Reverse``,
            ``StartPointsPerCell``, ``ConeHalfAngle``, ``ConeRings``) instead
            of the object; ``None`` goes back to the object."""
            self._preview = source
            if redraw:
                self._rebuild()

        def _points(self, source):
            """``(points, normals, exact)``: the start points the job will
            use when the grid is known (``exact``), else an even sample of
            about :attr:`ARROWS` points for the arrows alone."""
            nodes = grid_nodes_mm(self.Object, source)
            if nodes is not None:
                pts, nrm, _a = start_points(source, nodes)
                return pts, nrm, True
            area = sum(f.Area for _b, _s, f in source_faces(source))
            if area <= 0.0:
                return [], [], False
            spacing = math.sqrt(_POINTS_PER_R2 * area / self.ARROWS)
            pts, nrm, _a = sample_faces(source, spacing)
            return pts, nrm, False

        def _rebuild(self):
            if getattr(self, "Object", None) is None:
                return
            source = self._source()
            try:
                pts, nrm, exact = self._points(source)
            except Exception as exc:                        # noqa: BLE001
                FreeCAD.Console.PrintWarning(
                    "Wavesim: could not place the start points of '{}': "
                    "{}\n".format(self.Object.Label, exc))
                pts, nrm, exact = [], [], False
            self._draw_arrows(source, pts, nrm)
            self._start_coords.point.setNum(0)
            if exact and pts:
                self._start_coords.point.setValues(0, len(pts), pts)

        def _draw_arrows(self, source, pts, nrm):
            out, idx = [], []
            if pts:
                box = FreeCAD.BoundBox()
                for p in pts:
                    box.add(FreeCAD.Vector(*p))
                length = max(0.15 * box.DiagonalLength, 0.5)
                head = 0.25 * length
                half = math.radians(float(getattr(source, "ConeHalfAngle",
                                                  0.0)))
                cone = int(getattr(source, "ConeRings", 0)) > 0 and half > 0.0
                step = max(1, -(-len(pts) // self.ARROWS))
                for p, n in list(zip(pts, nrm))[::step]:
                    c = FreeCAD.Vector(*p)
                    n = FreeCAD.Vector(*n)
                    if n.Length <= 0.0:
                        continue
                    n.normalize()
                    side = n.cross(FreeCAD.Vector(1, 0, 0))
                    if side.Length < 1e-6:
                        side = n.cross(FreeCAD.Vector(0, 1, 0))
                    side.normalize()
                    other = n.cross(side)
                    tip = c + n * length
                    base = len(out)
                    out.extend([c, tip, tip - n * head + side * head * 0.5,
                                tip - n * head - side * head * 0.5])
                    idx.extend([base, base + 1, -1, base + 2, base + 1,
                                base + 3, -1])
                    if not cone:
                        continue
                    ring = []
                    for k in range(self.CONE_RAYS):
                        phi = 2.0 * math.pi * k / self.CONE_RAYS
                        d = (n * math.cos(half)
                             + (side * math.cos(phi) + other * math.sin(phi))
                             * math.sin(half))
                        out.append(c + d * (0.8 * length))
                        ring.append(len(out) - 1)
                        idx.extend([base, ring[-1], -1])
                    idx.extend(ring + [ring[0], -1])
            self._coords.point.setNum(0)
            self._lines.coordIndex.setNum(0)
            if out:
                self._coords.point.setValues(0, len(out),
                                             [(p.x, p.y, p.z) for p in out])
                self._lines.coordIndex.setValues(0, len(idx), idx)

        def updateData(self, obj, prop):
            if prop in ("Faces", "Reverse", "StartPointsPerCell",
                        "ConeHalfAngle", "ConeRings"):
                self._rebuild()

        def getDisplayModes(self, vobj):
            return ["Arrows", "Start points"]

        def getDefaultDisplayMode(self):
            return "Arrows"

        def setDisplayMode(self, mode):
            return mode

        def getIcon(self):
            return SOURCE_ICON

        def claimChildren(self):
            return []

        def setEdit(self, vobj, mode=0):
            open_source_panel(vobj.Object)
            return True

        def doubleClicked(self, vobj):
            open_source_panel(vobj.Object)
            return True

        def dumps(self):
            return None

        def loads(self, state):
            return None

        __getstate__ = dumps
        __setstate__ = loads

    class ParticleMonitorViewProvider:
        """Draws a Particle Monitor as a translucent teal square or disc."""

        def __init__(self, vobj):
            vobj.Proxy = self

        def attach(self, vobj):
            from pivy import coin

            self.Object = vobj.Object
            root = coin.SoSeparator()
            hints = coin.SoShapeHints()
            hints.vertexOrdering = coin.SoShapeHints.COUNTERCLOCKWISE
            hints.shapeType = coin.SoShapeHints.UNKNOWN_SHAPE_TYPE
            root.addChild(hints)
            material = coin.SoMaterial()
            material.diffuseColor.setValue(*_MONITOR_COLOR)
            material.transparency.setValue(0.65)
            root.addChild(material)
            self._coords = coin.SoCoordinate3()
            root.addChild(self._coords)
            self._face = coin.SoFaceSet()
            root.addChild(self._face)
            border = coin.SoSeparator()
            bcolor = coin.SoBaseColor()
            bcolor.rgb.setValue(*_MONITOR_COLOR)
            border.addChild(bcolor)
            bstyle = coin.SoDrawStyle()
            bstyle.lineWidth = 2
            border.addChild(bstyle)
            self._bcoords = coin.SoCoordinate3()
            border.addChild(self._bcoords)
            self._blines = coin.SoLineSet()
            border.addChild(self._blines)
            root.addChild(border)
            vobj.addDisplayMode(root, "Plane")
            self._rebuild()

        def _outline(self, obj):
            preview = getattr(self, "_preview", None)
            if preview is not None:
                center, normal, radius = preview
            else:
                center, normal = obj.Center, obj.Normal
                radius = float(obj.Radius.Value)
            n = FreeCAD.Vector(normal)
            if n.Length <= 0.0:
                n = FreeCAD.Vector(0, 0, 1)
            n.normalize()
            u = n.cross(FreeCAD.Vector(1, 0, 0))
            if u.Length < 1e-6:
                u = n.cross(FreeCAD.Vector(0, 1, 0))
            u.normalize()
            v = n.cross(u)
            c = FreeCAD.Vector(center)
            if radius > 0.0:
                return [c + (u * math.cos(t) + v * math.sin(t)) * radius
                        for t in (2 * math.pi * k / 48 for k in range(48))]
            h = 0.5 * float(obj.DisplaySize.Value)
            return [c + u * a * h + v * b * h
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

        def preview(self, values):
            """Draw ``(center, normal, radius)`` -- the panel's values --
            instead of the object's; ``None`` goes back to the object."""
            self._preview = values
            self._rebuild()

        def _rebuild(self):
            obj = getattr(self, "Object", None)
            if obj is None:
                return
            pts = [(p.x, p.y, p.z) for p in self._outline(obj)]
            self._coords.point.setNum(0)
            self._coords.point.setValues(0, len(pts), pts)
            self._face.numVertices.setValue(len(pts))
            ring = pts + [pts[0]]
            self._bcoords.point.setNum(0)
            self._bcoords.point.setValues(0, len(ring), ring)
            self._blines.numVertices.setValue(len(ring))

        def updateData(self, obj, prop):
            if prop in ("Center", "Normal", "Radius", "DisplaySize"):
                self._rebuild()

        def getDisplayModes(self, vobj):
            return ["Plane"]

        def getDefaultDisplayMode(self):
            return "Plane"

        def setDisplayMode(self, mode):
            return mode

        def getIcon(self):
            return MONITOR_ICON

        def setEdit(self, vobj, mode=0):
            open_monitor_panel(vobj.Object)
            return True

        def doubleClicked(self, vobj):
            open_monitor_panel(vobj.Object)
            return True

        def dumps(self):
            return None

        def loads(self, state):
            return None

        __getstate__ = dumps
        __setstate__ = loads

    # ----------------------------------------------------------------- #
    # Task panels
    # ----------------------------------------------------------------- #

    def _view_proxy(obj):
        """*obj*'s view provider, if it can draw previews."""
        vobj = getattr(obj, "ViewObject", None)
        proxy = getattr(vobj, "Proxy", None) if vobj is not None else None
        return proxy if hasattr(proxy, "preview") else None

    class TaskParticleSourcePanel:
        """Edit a Particle Source: its faces and its emission model."""

        def __init__(self, obj, created=False):
            QtWidgets, _QtCore = _qt()
            self.obj = obj
            self.created = created
            self._faces = list(obj.Faces or [])

            form = QtWidgets.QWidget()
            form.setWindowTitle("Particle Source")
            layout = QtWidgets.QFormLayout(form)

            self._face_label = QtWidgets.QLabel()
            self._face_label.setWordWrap(True)
            use = QtWidgets.QPushButton("Use selected faces")
            use.setToolTip("Take the faces selected in the 3D view as the "
                           "emitting surface")
            use.clicked.connect(self._use_selection)
            row = QtWidgets.QHBoxLayout()
            row.addWidget(self._face_label, 1)
            row.addWidget(use)
            layout.addRow("Faces:", row)

            self._species = QtWidgets.QComboBox()
            self._species.addItems(SPECIES_LABELS)
            self._species.setCurrentText(str(obj.Species))
            self._species.setToolTip("What this source emits; sources of "
                                     "different species can share a run")
            layout.addRow("Species:", self._species)
            self._charge = QtWidgets.QSpinBox()
            self._charge.setRange(-100, 100)
            self._charge.setValue(int(obj.IonChargeState))
            self._charge.setToolTip("Ion charge in elementary charges "
                                    "(negative for a negative ion)")
            layout.addRow("Ion charge state:", self._charge)
            self._mass = QtWidgets.QDoubleSpinBox()
            self._mass.setRange(1.0e-3, 1.0e6)
            self._mass.setDecimals(4)
            self._mass.setSuffix(" u")
            self._mass.setValue(float(obj.IonMassAmu))
            layout.addRow("Ion mass:", self._mass)

            self._model = QtWidgets.QComboBox()
            self._model.addItems(MODEL_LABELS)
            self._model.setCurrentText(str(obj.EmissionModel))
            self._model.setToolTip(
                "Fixed current: the current you set, shared by area.\n"
                "Space-charge limited: as much as the field in front of the "
                "surface allows (Child-Langmuir), found by iteration.\n"
                "Thermionic: Richardson-Dushman with Schottky lowering, "
                "capped at the space-charge limit.\n"
                "Field emission: Fowler-Nordheim at the surface field times "
                "the enhancement factor.")
            layout.addRow("Emission:", self._model)

            self._current = _float_edit(obj.Current, "Total current, A")
            layout.addRow("Current (A):", self._current)
            self._temperature = _float_edit(obj.Temperature,
                                            "Cathode temperature, K")
            layout.addRow("Temperature (K):", self._temperature)
            self._work = _float_edit(obj.WorkFunction, "Work function, eV")
            layout.addRow("Work function (eV):", self._work)
            self._beta = _float_edit(obj.FieldEnhancement,
                                     "Field enhancement factor beta")
            layout.addRow("Field enhancement:", self._beta)
            self._energy = _float_edit(obj.StartEnergy,
                                       "Kinetic energy at emission, eV")
            layout.addRow("Start energy (eV):", self._energy)

            self._per_cell = QtWidgets.QDoubleSpinBox()
            self._per_cell.setRange(0.01, 100.0)
            self._per_cell.setDecimals(2)
            self._per_cell.setSingleStep(0.25)
            self._per_cell.setValue(start_points_per_cell(obj))
            self._per_cell.setToolTip(
                "Trajectories that start per square of the local grid cell "
                "(its smallest side) of emitting surface, spread evenly "
                "over the faces")
            layout.addRow("Start points per cell:", self._per_cell)
            self._estimate = QtWidgets.QLabel()
            layout.addRow("", self._estimate)
            self._show_points = QtWidgets.QCheckBox("Show start points")
            self._show_points.setToolTip(
                "Draw a dot at every point a trajectory starts from")
            vobj = getattr(obj, "ViewObject", None)
            self._show_points.setChecked(
                vobj is not None and vobj.DisplayMode == "Start points")
            layout.addRow(self._show_points)
            self._cone = QtWidgets.QDoubleSpinBox()
            self._cone.setRange(0.0, 89.0)
            self._cone.setSuffix(" deg")
            self._cone.setValue(float(obj.ConeHalfAngle))
            layout.addRow("Cone half-angle:", self._cone)
            self._rings = QtWidgets.QSpinBox()
            self._rings.setRange(0, 10)
            self._rings.setValue(int(obj.ConeRings))
            self._rings.setToolTip("Rings of directions in the cone; 0 emits "
                                   "along the normal only")
            layout.addRow("Cone rings:", self._rings)
            self._reverse = QtWidgets.QCheckBox(
                "Emit against the outward normal")
            self._reverse.setChecked(bool(obj.Reverse))
            layout.addRow(self._reverse)

            self._layout = layout
            self._model.currentTextChanged.connect(self._on_model)
            self._on_model(self._model.currentText())
            self._species.currentTextChanged.connect(self._on_species)
            self._on_species(self._species.currentText())
            vobj = getattr(obj, "ViewObject", None)
            self._initial_mode = vobj.DisplayMode if vobj is not None else None
            # Placing the start points waits for a pause in typing.
            self._timer = _QtCore.QTimer()
            self._timer.setSingleShot(True)
            self._timer.setInterval(250)
            self._timer.timeout.connect(self._update_preview)
            for signal in (self._per_cell.valueChanged,
                           self._cone.valueChanged, self._rings.valueChanged,
                           self._reverse.toggled, self._show_points.toggled):
                signal.connect(self._schedule_preview)
            self._show_faces()
            self.form = form

        def _probe(self):
            """The panel's values, in the shape the sampling and drawing
            functions read."""
            from types import SimpleNamespace

            return SimpleNamespace(Faces=self._faces,
                                   Reverse=self._reverse.isChecked(),
                                   StartPointsPerCell=self._per_cell.value(),
                                   ConeHalfAngle=self._cone.value(),
                                   ConeRings=self._rings.value())

        def _show_estimate(self):
            """About how many trajectories the faces start, from their areas
            and the grid (no sampling). Returns the number, or ``None``."""
            probe = self._probe()
            nodes = grid_nodes_mm(self.obj, probe)
            if nodes is None or not self._faces:
                self._estimate.setText("")
                return None
            n = estimated_start_points(probe, nodes)
            self._estimate.setText("<i>about {} start points</i>".format(n))
            return n

        def _schedule_preview(self, *_args):
            self._show_estimate()
            self._timer.start()

        def _update_preview(self):
            """Draw the panel's values in the 3D view, when there are few
            enough start points to place at once."""
            n = self._show_estimate()
            proxy = _view_proxy(self.obj)
            if proxy is None:
                return
            if n is not None and n > _LIVE_PREVIEW_POINTS:
                self._estimate.setText(self._estimate.text() + (
                    "<br><i>too many to place while editing: they are "
                    "drawn on OK</i>"))
                return
            proxy.preview(self._probe())
            mode = "Start points" if self._show_points.isChecked() else "Arrows"
            if self.obj.ViewObject.DisplayMode != mode:
                self.obj.ViewObject.DisplayMode = mode

        def _end_preview(self, redraw=True):
            self._timer.stop()
            proxy = _view_proxy(self.obj)
            if proxy is not None:
                proxy.preview(None, redraw)

        def _show_faces(self):
            self._show_estimate()
            n = sum(len(subs) for _b, subs in self._faces)
            if n == 0:
                self._face_label.setText(
                    "<i>none: select faces in the 3D view, then press the "
                    "button</i>")
            else:
                self._face_label.setText(", ".join(
                    "{} ({})".format(b.Label, ", ".join(subs))
                    for b, subs in self._faces))

        def _use_selection(self):
            faces = selected_faces()
            if faces:
                self._faces = faces
                self._show_faces()
                self._schedule_preview()

        def _on_species(self, label):
            for widget in (self._charge, self._mass):
                widget.setVisible(label == "Ion")
                lab = self._layout.labelForField(widget)
                if lab is not None:
                    lab.setVisible(label == "Ion")

        def _on_model(self, label):
            used = _MODEL_PROPS.get(MODEL_TOKENS.get(label, "fixed"), ())
            for name, widget in (("Current", self._current),
                                 ("Temperature", self._temperature),
                                 ("WorkFunction", self._work),
                                 ("FieldEnhancement", self._beta)):
                widget.setVisible(name in used)
                lab = self._layout.labelForField(widget)
                if lab is not None:
                    lab.setVisible(name in used)

        def accept(self):
            doc = self.obj.Document
            old_auto = auto_source_label(self.obj)
            # The drawing already shows these values; the property changes
            # below redraw whatever differs.
            self._end_preview(redraw=False)
            doc.openTransaction("Wavesim: Edit Particle Source")
            self.obj.Faces = self._faces
            self.obj.Species = self._species.currentText()
            self.obj.IonChargeState = self._charge.value()
            self.obj.IonMassAmu = self._mass.value()
            self.obj.EmissionModel = self._model.currentText()
            self.obj.Current = _read_float(self._current, self.obj.Current)
            self.obj.Temperature = _read_float(self._temperature,
                                               self.obj.Temperature)
            self.obj.WorkFunction = _read_float(self._work,
                                                self.obj.WorkFunction)
            self.obj.FieldEnhancement = _read_float(self._beta,
                                                    self.obj.FieldEnhancement)
            self.obj.StartEnergy = _read_float(self._energy,
                                               self.obj.StartEnergy)
            self.obj.StartPointsPerCell = self._per_cell.value()
            self.obj.ConeHalfAngle = self._cone.value()
            self.obj.ConeRings = self._rings.value()
            self.obj.Reverse = self._reverse.isChecked()
            labels_mod.retitle(self.obj, old_auto, auto_source_label(self.obj))
            doc.commitTransaction()
            doc.recompute()
            vobj = getattr(self.obj, "ViewObject", None)
            if vobj is not None:
                vobj.DisplayMode = ("Start points"
                                    if self._show_points.isChecked()
                                    else "Arrows")
            Gui.Control.closeDialog()
            return True

        def reject(self):
            self._end_preview()
            vobj = getattr(self.obj, "ViewObject", None)
            if (vobj is not None and self._initial_mode
                    and vobj.DisplayMode != self._initial_mode):
                vobj.DisplayMode = self._initial_mode
            if self.created:
                doc = self.obj.Document
                doc.openTransaction("Wavesim: Cancel Particle Source")
                doc.removeObject(self.obj.Name)
                doc.commitTransaction()
                doc.recompute()
            Gui.Control.closeDialog()
            return True

        def getStandardButtons(self):
            return _ok_cancel()

    def open_source_panel(obj, created=False):
        Gui.Control.closeDialog()
        Gui.Control.showDialog(TaskParticleSourcePanel(obj, created))

    _AXES = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0),
             "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}

    class TaskParticleMonitorPanel:
        """Edit a Particle Monitor's plane."""

        def __init__(self, obj, created=False):
            QtWidgets, _QtCore = _qt()
            self.obj = obj
            self.created = created
            form = QtWidgets.QWidget()
            form.setWindowTitle("Particle Monitor")
            layout = QtWidgets.QFormLayout(form)

            self._normal = QtWidgets.QComboBox()
            self._normal.addItems(list(_AXES))
            n = obj.Normal
            current = next((k for k, v in _AXES.items()
                            if (FreeCAD.Vector(*v) - n).Length < 1e-9), "+Z")
            self._normal.setCurrentText(current)
            self._normal.setToolTip("The plane's normal; crossings along it "
                                    "count as positive current")
            layout.addRow("Normal:", self._normal)

            self._center = []
            for axis, value in zip("XYZ", (obj.Center.x, obj.Center.y,
                                           obj.Center.z)):
                box = QtWidgets.QDoubleSpinBox()
                box.setRange(-1.0e6, 1.0e6)
                box.setDecimals(4)
                box.setSuffix(" mm")
                box.setValue(value)
                layout.addRow("Center {}:".format(axis), box)
                self._center.append(box)

            self._radius = QtWidgets.QDoubleSpinBox()
            self._radius.setRange(0.0, 1.0e6)
            self._radius.setDecimals(4)
            self._radius.setSuffix(" mm")
            self._radius.setValue(float(obj.Radius.Value))
            self._radius.setToolTip("Record only within this distance of the "
                                    "center; 0 records the whole plane")
            layout.addRow("Radius:", self._radius)
            info = QtWidgets.QLabel(
                "Records where every particle crosses the plane, with its "
                "energy and the current it carries. After a run, the particle "
                "report has a tab for this monitor with the crossing map and "
                "the energy spectrum.")
            info.setWordWrap(True)
            layout.addRow(info)
            self.form = form
            self._normal.currentTextChanged.connect(self._preview)
            for box in self._center + [self._radius]:
                box.valueChanged.connect(self._preview)

        def _values(self):
            return (FreeCAD.Vector(*(b.value() for b in self._center)),
                    FreeCAD.Vector(*_AXES[self._normal.currentText()]),
                    self._radius.value())

        def _preview(self, *_args):
            """Move the plane in the 3D view as the values change."""
            proxy = _view_proxy(self.obj)
            if proxy is not None:
                proxy.preview(self._values())

        def _end_preview(self):
            proxy = _view_proxy(self.obj)
            if proxy is not None:
                proxy.preview(None)

        def accept(self):
            center, normal, radius = self._values()
            self._end_preview()
            doc = self.obj.Document
            doc.openTransaction("Wavesim: Edit Particle Monitor")
            self.obj.Normal = normal
            self.obj.Center = center
            self.obj.Radius = radius
            doc.commitTransaction()
            doc.recompute()
            Gui.Control.closeDialog()
            return True

        def reject(self):
            self._end_preview()
            if self.created:
                doc = self.obj.Document
                doc.openTransaction("Wavesim: Cancel Particle Monitor")
                doc.removeObject(self.obj.Name)
                doc.commitTransaction()
                doc.recompute()
            Gui.Control.closeDialog()
            return True

        def getStandardButtons(self):
            return _ok_cancel()

    def open_monitor_panel(obj, created=False):
        Gui.Control.closeDialog()
        Gui.Control.showDialog(TaskParticleMonitorPanel(obj, created))

    # ----------------------------------------------------------------- #
    # Commands
    # ----------------------------------------------------------------- #

    def _particle_mode_active():
        sim = active_simulation(FreeCAD.ActiveDocument)
        return sim is not None and is_particle_tracking(sim)

    class CommandAddParticleSource:
        """Emit particles from the selected faces."""

        def GetResources(self):
            return {
                "Pixmap": SOURCE_ICON,
                "MenuText": "Add Particle Source",
                "ToolTip": "Particle tracking: emit particles from the faces "
                "selected in the 3D view, with a fixed current or a "
                "space-charge-limited, thermionic or field-emission model",
            }

        def Activated(self):
            doc = FreeCAD.ActiveDocument
            sim = active_simulation(doc)
            if sim is None:
                return
            faces = selected_faces()
            doc.openTransaction("Wavesim: Add Particle Source")
            try:
                obj = create_source(doc, sim, faces)
            except Exception:
                doc.abortTransaction()
                raise
            doc.commitTransaction()
            doc.recompute()
            open_source_panel(obj, created=True)

        def IsActive(self):
            return _particle_mode_active()

    class CommandAddParticleMonitor:
        """Record the particles crossing a plane."""

        def GetResources(self):
            return {
                "Pixmap": MONITOR_ICON,
                "MenuText": "Add Particle Monitor",
                "ToolTip": "Particle tracking: record where particles cross a "
                "plane, with their energy and current",
            }

        def Activated(self):
            doc = FreeCAD.ActiveDocument
            sim = active_simulation(doc)
            if sim is None:
                return
            doc.openTransaction("Wavesim: Add Particle Monitor")
            try:
                obj = create_monitor(doc, sim)
            except Exception:
                doc.abortTransaction()
                raise
            doc.commitTransaction()
            doc.recompute()
            open_monitor_panel(obj, created=True)

        def IsActive(self):
            return _particle_mode_active()

    Gui.addCommand("Wavesim_AddParticleSource", CommandAddParticleSource())
    Gui.addCommand("Wavesim_AddParticleMonitor", CommandAddParticleMonitor())
else:
    ParticleSourceViewProvider = None
    ParticleMonitorViewProvider = None
