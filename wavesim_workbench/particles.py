# -*- coding: utf-8 -*-
"""Particle tracking: sources on faces, monitor planes, and the run settings.

A *Particle tracking* simulation (``Simulation.SolverMode``) solves the
electrostatic field of the PEC bodies held at their potentials (Set Potential),
adds the magnetic field of any Set Current loops, and tracks a steady beam
through them, iterated to self-consistency with its own space charge. This
module holds what that mode adds to the document:

* **Particle Source** -- one or more faces of the model that emit, with an
  emission model: a fixed current, the space-charge limit (Child-Langmuir),
  thermionic emission or field emission. A face of a PEC body emits along its
  outward normal; ``Reverse`` turns it round.
* **Particle Monitor** -- a plane, or a disc of it, recording every particle
  that crosses it (where, with what energy, carrying what current).
* The **settings** on the Simulation (group *Particle tracking*): the species,
  whether space charge and the beam's own magnetic field are included, and how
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

# Colours: the source amber of the sources group, the monitor teal.
_SOURCE_COLOR = (0.878, 0.569, 0.184)
_MONITOR_COLOR = (0.310, 0.725, 0.647)


# --------------------------------------------------------------------------- #
# Run settings on the Simulation
# --------------------------------------------------------------------------- #

SPECIES_LABELS = ["Electron", "Proton", "Ion"]
_SETTINGS_GROUP = "Particle tracking"

# name: (type, default, doc)
_SETTINGS = (
    ("ParticleSpecies", "App::PropertyEnumeration", SPECIES_LABELS,
     "What is tracked. 'Ion' uses IonChargeState and IonMassAmu."),
    ("IonChargeState", "App::PropertyInteger", 1,
     "Ion species only: the charge in elementary charges (negative for a "
     "negative ion)."),
    ("IonMassAmu", "App::PropertyFloat", 1.0,
     "Ion species only: the mass in atomic mass units."),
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


def species_spec(sim):
    """``{"name", "charge", "mass"}`` (C, kg) of the species *sim* tracks."""
    ensure_settings(sim)
    label = str(sim.ParticleSpecies)
    if label == "Proton":
        return {"name": "proton", "charge": _Q_E, "mass": _M_P}
    if label == "Ion":
        z = int(sim.IonChargeState)
        if z == 0:
            raise ValueError("an ion with charge state 0 is not deflected by "
                             "any field; set IonChargeState on the Simulation")
        return {"name": "ion {:+d}".format(z), "charge": z * _Q_E,
                "mass": float(sim.IonMassAmu) * _AMU}
    return {"name": "electron", "charge": -_Q_E, "mass": _M_E}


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
        ``EmissionModel``    -- one of :data:`MODEL_LABELS`.
        ``Current``          -- A, the fixed-current model's total.
        ``Temperature``      -- K, thermionic.
        ``WorkFunction``     -- eV, thermionic and field emission.
        ``FieldEnhancement`` -- the field emitter's beta.
        ``StartEnergy``      -- eV, the kinetic energy particles start with.
        ``Subdivisions``     -- each surface triangle splits into n^2 beamlets.
        ``ConeHalfAngle``    -- deg; with ``ConeRings`` > 0 every beamlet
                                spreads over a cone of directions.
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
        add("App::PropertyInteger", "Subdivisions",
            "Each surface triangle is split into Subdivisions^2 beamlets",
            2)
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
        if prop == "EmissionModel":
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
    """Hide the model parameters the chosen emission model does not read."""
    used = _MODEL_PROPS.get(emission_model(obj), ())
    for name in _MODEL_ONLY:
        if hasattr(obj, name):
            obj.setEditorMode(name, 0 if name in used else 2)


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


def tessellate_faces(obj, tolerance_mm):
    """``(vertices_mm, triangles, area_mm2)`` of *obj*'s faces.

    Each triangle is wound so its right-hand normal is the face's outward
    normal (or the inward one with ``Reverse``): a tessellation follows the
    surface's own parametrisation, which need not agree with the solid's
    orientation, so the winding is checked triangle by triangle against the
    face's normal at the triangle's centre.
    """
    verts, tris = [], []
    area = 0.0
    sign = -1.0 if bool(getattr(obj, "Reverse", False)) else 1.0
    for _body, _sub, face in source_faces(obj):
        points, triangles = face.tessellate(max(tolerance_mm, 1.0e-4))
        if not triangles:
            continue
        base = len(verts)
        verts.extend((p.x, p.y, p.z) for p in points)
        for i, j, k in triangles:
            a, b, c = points[i], points[j], points[k]
            n_tri = (b - a).cross(c - a)
            if n_tri.Length <= 0.0:
                continue
            centre = (a + b + c) * (1.0 / 3.0)
            try:
                u, v = face.Surface.parameter(centre)
                n_face = face.normalAt(u, v)
            except Exception:                              # noqa: BLE001
                n_face = n_tri
            if n_tri.dot(n_face) * sign < 0.0:
                j, k = k, j
            tris.append((base + i, base + j, base + k))
            area += 0.5 * n_tri.Length
    return verts, tris, area


def emitter_spec(obj, origin_m, tolerance_mm):
    """The job.json ``particles.emitters`` entry for *obj*, or ``None``."""
    verts, tris, _area = tessellate_faces(obj, tolerance_mm)
    if not tris:
        return None
    model = emission_model(obj)
    spec = {
        "name": str(obj.Label),
        "model": model,
        "vertices": [[x / _MM_PER_M - origin_m[0], y / _MM_PER_M - origin_m[1],
                      z / _MM_PER_M - origin_m[2]] for x, y, z in verts],
        "triangles": [list(t) for t in tris],
        "energy_eV": max(float(obj.StartEnergy), 0.0),
        "subdivisions": max(int(obj.Subdivisions), 1),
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
    """Short text for the tree label: model and its main number."""
    model = emission_model(obj)
    if model == "fixed":
        return "{:g} A".format(float(obj.Current))
    if model == "thermionic":
        return "thermionic, {:g} K".format(float(obj.Temperature))
    if model == "fowler_nordheim":
        return "field emission"
    return "space-charge limited"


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

def job_spec(sim, vox, cell_mm):
    """The job.json keys that turn an electrostatic spec into particle tracking.

    Layered on top of the electrostatic keys (the field is the same field):
    ``mode``, the ``particles`` block and, when the document has Set Current
    loops, a ``magnetostatic`` block carrying them for the external magnetic
    field. *cell_mm* sets the tessellation tolerance of the emitting faces.
    """
    from wavesim_workbench import current_loop as loop_mod
    from wavesim_workbench import current_port as port_mod
    from wavesim_workbench import domain as domain_mod
    from wavesim_workbench import monitors as monitors_mod
    from wavesim_workbench.commands import MODE_PARTICLES

    origin_m = vox["origin_m"]
    tol = max(0.05 * float(cell_mm), 1.0e-3)
    emitters = []
    for src in find_sources(sim):
        spec = emitter_spec(src, origin_m, tol)
        if spec is None:
            FreeCAD.Console.PrintWarning(
                "Wavesim: particle source '{}' has no face to emit from; it is "
                "skipped. Select faces in the 3D view and use Add Particle "
                "Source, or edit its Faces.\n".format(src.Label))
            continue
        emitters.append(spec)
    if not emitters:
        FreeCAD.Console.PrintWarning(
            "Wavesim: no particle source with a face to emit from: the run "
            "has nothing to track.\n")
    particles = {
        "species": species_spec(sim),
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

            self._species = QtWidgets.QComboBox()
            self._species.addItems(SPECIES_LABELS)
            self._species.setCurrentText(str(sim.ParticleSpecies))
            form.addRow("Species:", self._species)
            self._charge = QtWidgets.QSpinBox()
            self._charge.setRange(-100, 100)
            self._charge.setValue(int(sim.IonChargeState))
            self._charge.setToolTip("Ion charge in elementary charges")
            form.addRow("Ion charge state:", self._charge)
            self._mass = QtWidgets.QDoubleSpinBox()
            self._mass.setRange(1.0e-3, 1.0e6)
            self._mass.setDecimals(4)
            self._mass.setSuffix(" amu")
            self._mass.setValue(float(sim.IonMassAmu))
            form.addRow("Ion mass:", self._mass)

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
            self._species.currentTextChanged.connect(self._on_species)
            self._space_charge.toggled.connect(self._on_space_charge)
            self._on_species(self._species.currentText())
            self._on_space_charge(self._space_charge.isChecked())
            self.widget = box

        def _row(self, widget, visible):
            widget.setVisible(visible)
            label = self._form.labelForField(widget)
            if label is not None:
                label.setVisible(visible)

        def _on_species(self, label):
            self._row(self._charge, label == "Ion")
            self._row(self._mass, label == "Ion")

        def _on_space_charge(self, on):
            for w in (self._self_b, self._relax, self._tol, self._iters):
                w.setEnabled(bool(on))

        def values(self):
            return {
                "ParticleSpecies": self._species.currentText(),
                "IonChargeState": self._charge.value(),
                "IonMassAmu": self._mass.value(),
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
        """Draws a Particle Source as short arrows along its emission normals."""

        def __init__(self, vobj):
            vobj.Proxy = self

        def attach(self, vobj):
            from pivy import coin

            self.Object = vobj.Object
            root = coin.SoSeparator()
            color = coin.SoBaseColor()
            color.rgb.setValue(*_SOURCE_COLOR)
            root.addChild(color)
            style = coin.SoDrawStyle()
            style.lineWidth = 2
            root.addChild(style)
            self._coords = coin.SoCoordinate3()
            root.addChild(self._coords)
            self._lines = coin.SoIndexedLineSet()
            root.addChild(self._lines)
            vobj.addDisplayMode(root, "Arrows")
            self._rebuild()

        def _rebuild(self):
            obj = getattr(self, "Object", None)
            if obj is None:
                return
            try:
                verts, tris, _area = tessellate_faces(obj, 0.5)
            except Exception:                               # noqa: BLE001
                verts, tris = [], []
            pts, idx = [], []
            if tris:
                vs = [FreeCAD.Vector(*v) for v in verts]
                box = FreeCAD.BoundBox()
                for v in vs:
                    box.add(v)
                length = max(0.15 * box.DiagonalLength, 0.5)
                step = max(1, len(tris) // 60)
                for t in tris[::step]:
                    a, b, c = (vs[i] for i in t)
                    centre = (a + b + c) * (1.0 / 3.0)
                    n = (b - a).cross(c - a)
                    if n.Length <= 0.0:
                        continue
                    n.normalize()
                    tip = centre + n * length
                    side = n.cross(FreeCAD.Vector(1, 0, 0))
                    if side.Length < 1e-6:
                        side = n.cross(FreeCAD.Vector(0, 1, 0))
                    side.normalize()
                    head = 0.25 * length
                    base = len(pts)
                    pts.extend([centre, tip, tip - n * head + side * head * 0.5,
                                tip - n * head - side * head * 0.5])
                    idx.extend([base, base + 1, -1, base + 2, base + 1,
                                base + 3, -1])
            self._coords.point.setNum(0)
            self._lines.coordIndex.setNum(0)
            if pts:
                self._coords.point.setValues(0, len(pts),
                                             [(p.x, p.y, p.z) for p in pts])
                self._lines.coordIndex.setValues(0, len(idx), idx)

        def updateData(self, obj, prop):
            if prop in ("Faces", "Reverse"):
                self._rebuild()

        def getDisplayModes(self, vobj):
            return ["Arrows"]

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
            n = FreeCAD.Vector(obj.Normal)
            if n.Length <= 0.0:
                n = FreeCAD.Vector(0, 0, 1)
            n.normalize()
            u = n.cross(FreeCAD.Vector(1, 0, 0))
            if u.Length < 1e-6:
                u = n.cross(FreeCAD.Vector(0, 1, 0))
            u.normalize()
            v = n.cross(u)
            c = obj.Center
            radius = float(obj.Radius.Value)
            if radius > 0.0:
                return [c + (u * math.cos(t) + v * math.sin(t)) * radius
                        for t in (2 * math.pi * k / 48 for k in range(48))]
            h = 0.5 * float(obj.DisplaySize.Value)
            return [c + u * a * h + v * b * h
                    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]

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

            self._subdiv = QtWidgets.QSpinBox()
            self._subdiv.setRange(1, 20)
            self._subdiv.setValue(int(obj.Subdivisions))
            self._subdiv.setToolTip("Each surface triangle emits "
                                    "Subdivisions^2 beamlets")
            layout.addRow("Subdivisions:", self._subdiv)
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
            self._show_faces()
            self.form = form

        def _show_faces(self):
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
            doc.openTransaction("Wavesim: Edit Particle Source")
            self.obj.Faces = self._faces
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
            self.obj.Subdivisions = self._subdiv.value()
            self.obj.ConeHalfAngle = self._cone.value()
            self.obj.ConeRings = self._rings.value()
            self.obj.Reverse = self._reverse.isChecked()
            labels_mod.retitle(self.obj, old_auto, auto_source_label(self.obj))
            doc.commitTransaction()
            doc.recompute()
            Gui.Control.closeDialog()
            return True

        def reject(self):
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
                "energy and the current it carries. Double-click the monitor's "
                "result after a run for the crossing map and the energy "
                "spectrum.")
            info.setWordWrap(True)
            layout.addRow(info)
            self.form = form

        def accept(self):
            doc = self.obj.Document
            doc.openTransaction("Wavesim: Edit Particle Monitor")
            self.obj.Normal = FreeCAD.Vector(*_AXES[self._normal.currentText()])
            self.obj.Center = FreeCAD.Vector(*(b.value() for b in self._center))
            self.obj.Radius = self._radius.value()
            doc.commitTransaction()
            doc.recompute()
            Gui.Control.closeDialog()
            return True

        def reject(self):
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
