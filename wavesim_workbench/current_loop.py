# -*- coding: utf-8 -*-
"""Set Current: a closed curve carrying a DC current, for a magnetostatic run.

The magnetostatic counterpart of Set Potential: what drives that solve, the way
a source or a port drives a time-domain one. A **Set Current** object links a
closed sketch (or any closed, edge-carrying object -- a Draft wire, a circle)
and states the current flowing around it. The solver carries it as a filament:
``wavesim_solver.Magnetostatics.add_loop``, which turns the curve into an exactly
divergence-free edge current by counting crossings of each edge's dual face.

Two things a user has to know, and the panel says both:

* **A filament has no thickness**, so its self-inductance is infinite in the
  continuum. On the grid it behaves like a wire a fraction of a cell thick, so
  its self-inductance changes with the mesh and is never reported as a result.
  Mutual inductance between separate loops is fine -- that is what loops are
  for. A real conductor's own inductance needs a DC Current Port across a gap in
  a solid conductor.
* **Direction** follows the curve's own direction, the order its points come
  in: the same convention a Current Monitor uses for its sign, so a probe drawn
  on the same sketch reads +I. ``Reverse`` flips it without redrawing.

Assignment mirrors the Current Monitor: drag a sketch onto the object in the tree
(or have one selected when pressing Set Current). The object draws an arrow on
the curve showing the current's direction.

Importing this module registers ``Wavesim_SetCurrent`` with ``Gui.addCommand``
when a GUI is available.
"""

import os

import FreeCAD

from wavesim_workbench import labels as labels_mod
from wavesim_workbench import monitors as monitors_mod
from wavesim_workbench.commands import active_simulation, is_magnetostatic
from wavesim_workbench.paths import ICONS_DIR

_TYPE = "CurrentLoop"
_TYPE_PROP = "WavesimType"
_SOURCES_GROUP = "Sources"

_ICON = os.path.join(ICONS_DIR, "current_loop.svg")

# Amber, as every source and port draws in, against the teal of a monitor.
_ARROW_COLOR = (0.95, 0.55, 0.05)
# The direction arrow's length as a fraction of the curve's bounding diagonal.
_ARROW_FRACTION = 0.08
# How closely the ends of a curve must meet (mm) to count as closed, beyond
# OCC's own ``isClosed`` -- a sketch closed by coincident end points.
_CLOSE_TOL_MM = 1.0e-6

_MM_PER_M = 1000.0


# --------------------------------------------------------------------------- #
# Document object
# --------------------------------------------------------------------------- #

class CurrentLoopObject:
    """``Proxy`` for a Set Current loop.

    Properties:
        ``Sketch``  -- link to the closed curve the current flows around.
        ``Current`` -- the current in amperes; its sign is relative to the
                       curve's direction.
        ``Reverse`` -- run the current against the curve's direction instead.
    """

    def __init__(self, obj):
        self.Type = _TYPE
        obj.Proxy = self
        _ensure_props(obj)

    def onDocumentRestored(self, obj):
        obj.Proxy = self
        self.Type = _TYPE
        _ensure_props(obj)

    def execute(self, obj):
        pass

    def dumps(self):
        return {"Type": _TYPE}

    def loads(self, state):
        self.Type = _TYPE
        return None

    __getstate__ = dumps
    __setstate__ = loads


def _ensure_props(obj):
    if not hasattr(obj, _TYPE_PROP):
        obj.addProperty("App::PropertyString", _TYPE_PROP, "Base",
                        "Wavesim object kind (internal)")
        obj.setEditorMode(_TYPE_PROP, 2)
    setattr(obj, _TYPE_PROP, _TYPE)
    if not hasattr(obj, "Sketch"):
        obj.addProperty(
            "App::PropertyLink", "Sketch", "Current",
            "Closed curve the current flows around (drag a sketch from the "
            "tree onto this object to assign it)")
    if not hasattr(obj, "Current"):
        obj.addProperty(
            "App::PropertyFloat", "Current", "Current",
            "Current around the curve, in amperes, positive along the curve's "
            "own direction (the arrow drawn on it)")
        obj.Current = 1.0
    if not hasattr(obj, "Reverse"):
        obj.addProperty(
            "App::PropertyBool", "Reverse", "Current",
            "Run the current against the curve's direction")
        obj.Reverse = False


def is_current_loop(obj):
    return getattr(obj, _TYPE_PROP, None) == _TYPE


def sources_group(sim):
    if sim is None:
        return None
    for child in sim.Group:
        if child.Name == _SOURCES_GROUP or child.Label == _SOURCES_GROUP:
            return child
    return sim


def find_current_loops(sim):
    """Every Set Current loop under the Simulation *sim*."""
    grp = sources_group(sim)
    if grp is None:
        return []
    return [o for o in getattr(grp, "Group", []) if is_current_loop(o)]


def auto_label(obj):
    sketch = getattr(obj, "Sketch", None)
    return "Set Current ({})".format(sketch.Label) if sketch is not None \
        else "Set Current"


def new_current_loop(sim, curve=None):
    """Create a Set Current loop under *sim*, attached to *curve* if given.

    The one creation path shared by the command and the scripting API; the
    caller owns the transaction and the recompute.
    """
    doc = sim.Document
    obj = doc.addObject("App::FeaturePython", _TYPE)
    CurrentLoopObject(obj)
    if FreeCAD.GuiUp:
        CurrentLoopViewProvider(obj.ViewObject)
    sources_group(sim).addObject(obj)
    obj.Label = auto_label(obj)
    if curve is not None:
        attach_curve(obj, curve)
    return obj


def attach_curve(obj, curve):
    """Make *curve* the loop's path (what a tree drop does). False if unusable."""
    from wavesim_workbench import domain as domain_mod
    from wavesim_workbench import visibility

    if not monitors_mod._is_curve_object(curve):
        return False
    old = auto_label(obj)
    obj.Sketch = curve
    labels_mod.retitle(obj, old, auto_label(obj))
    visibility.sync_from_children(obj)
    obj.Document.recompute()
    domain_mod.notify_domain_inputs_changed(obj.Document)
    return True


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #

def _wire(obj):
    return monitors_mod._curve_wire(obj, warn=False)


def is_closed(wire):
    if wire is None:
        return False
    try:
        if wire.isClosed():
            return True
    except Exception:                                          # noqa: BLE001
        pass
    verts = wire.OrderedVertexes or wire.Vertexes
    if len(verts) < 2:
        # A single circle edge has one vertex and is closed by construction.
        edges = wire.Edges
        return len(edges) == 1 and edges[0].isClosed()
    return (verts[0].Point - verts[-1].Point).Length <= _CLOSE_TOL_MM


def loop_problem(obj):
    """Why *obj* cannot drive a run, or ``None`` if it can."""
    wire = _wire(obj)
    if getattr(obj, "Sketch", None) is None:
        return "no curve assigned: drag a closed sketch onto it in the tree"
    if wire is None:
        return "its curve '{}' has no edges".format(obj.Sketch.Label)
    if not is_closed(wire):
        return ("its curve '{}' is open -- a current needs a closed loop "
                "(for a current through a conductor, use a DC Current Port)"
                .format(obj.Sketch.Label))
    if float(getattr(obj, "Current", 0.0)) == 0.0:
        return "its current is 0 A"
    return None


def loop_path_mm(obj, deflection_mm):
    """Ordered world-mm points around the loop, in the current's direction."""
    wire = _wire(obj)
    if wire is None or not is_closed(wire):
        return None
    pts = list(wire.discretize(Deflection=max(float(deflection_mm), 1.0e-6)))
    if len(pts) > 1 and (pts[0] - pts[-1]).Length <= _CLOSE_TOL_MM:
        pts = pts[:-1]            # the solver closes the polyline itself
    if bool(getattr(obj, "Reverse", False)):
        pts.reverse()
    return pts


def loop_spec(obj, origin_m, deflection_mm):
    """The ``job.json`` loop dict for *obj*, or ``None`` (warned) if unusable."""
    problem = loop_problem(obj)
    if problem is not None:
        FreeCAD.Console.PrintWarning(
            "Wavesim: {} is skipped: {}.\n".format(obj.Label, problem))
        return None
    pts = loop_path_mm(obj, deflection_mm)
    return {
        "name": str(obj.Label or obj.Name),
        "path": [[p.x / _MM_PER_M - origin_m[0],
                  p.y / _MM_PER_M - origin_m[1],
                  p.z / _MM_PER_M - origin_m[2]] for p in pts],
        "current": float(obj.Current),
    }


def loop_points_mm(sim):
    """Bounding-box corners of every loop's curve, for the domain auto-size."""
    pts = []
    for obj in find_current_loops(sim):
        sketch = getattr(obj, "Sketch", None)
        shape = getattr(sketch, "Shape", None) if sketch is not None else None
        if shape is None or not getattr(shape, "Edges", None):
            continue
        bb = shape.BoundBox
        pts.append((bb.XMin, bb.YMin, bb.ZMin))
        pts.append((bb.XMax, bb.YMax, bb.ZMax))
    return pts


def _arrow_frame(obj):
    """``(point, tangent, size)`` for the direction arrow, or ``None``."""
    wire = _wire(obj)
    if wire is None or wire.Length <= 0.0:
        return None
    try:
        pts = wire.discretize(Number=65)
    except Exception:                                          # noqa: BLE001
        return None
    if len(pts) < 3:
        return None
    i = len(pts) // 4                 # a quarter of the way round, clear of
    a, b = pts[i], pts[i + 1]         # the seam where the curve starts
    t = b - a
    if t.Length <= 0.0:
        return None
    t.normalize()
    if bool(getattr(obj, "Reverse", False)):
        t = t * -1.0
    if float(getattr(obj, "Current", 0.0)) < 0.0:
        t = t * -1.0
    size = _ARROW_FRACTION * max(wire.BoundBox.DiagonalLength, 1.0e-6)
    return a, t, size


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #

try:
    import FreeCADGui as Gui

    _GUI_AVAILABLE = True
except Exception:  # console mode / no Qt
    Gui = None
    _GUI_AVAILABLE = False


if _GUI_AVAILABLE:
    from wavesim_workbench import visibility

    visibility.register_owner(
        "current_loop", is_current_loop,
        lambda o: [getattr(o, "Sketch", None)])

    class CurrentLoopViewProvider(visibility.LinkedVisibilityMixin):
        """The loop's curve is the user's own sketch; this draws only an arrow.

        The sketch is claimed as a tree child (and its eye follows the
        object's), as a Current Monitor's is. The arrow sits a quarter of the
        way round the curve, pointing the way positive current flows.
        """

        def __init__(self, vobj):
            vobj.Proxy = self

        def attach(self, vobj):
            from pivy import coin

            self.ViewObject = vobj
            self.Object = vobj.Object
            root = coin.SoSeparator()
            color = coin.SoBaseColor()
            color.rgb.setValue(*_ARROW_COLOR)
            root.addChild(color)
            self._pos = coin.SoTranslation()
            root.addChild(self._pos)
            self._rot = coin.SoRotation()
            root.addChild(self._rot)
            self._scale = coin.SoScale()
            self._scale.scaleFactor.setValue(0.0, 0.0, 0.0)
            root.addChild(self._scale)
            head = coin.SoCone()          # axis +Y, centred on the origin
            head.bottomRadius = 0.35
            head.height = 1.0
            root.addChild(head)
            self._root = root
            vobj.addDisplayMode(root, "Default")
            self._rebuild()

        def _rebuild(self):
            from pivy import coin

            obj = getattr(self, "Object", None)
            frame = _arrow_frame(obj) if obj is not None else None
            if frame is None:
                self._scale.scaleFactor.setValue(0.0, 0.0, 0.0)
                return
            p, t, size = frame
            self._pos.translation.setValue(p.x, p.y, p.z)
            self._rot.rotation.setValue(coin.SbRotation(
                coin.SbVec3f(0.0, 1.0, 0.0), coin.SbVec3f(t.x, t.y, t.z)))
            self._scale.scaleFactor.setValue(size, size, size)

        def updateData(self, obj, prop):
            if prop in ("Sketch", "Reverse", "Current"):
                self._rebuild()

        def getIcon(self):
            return _ICON

        def claimChildren(self):
            obj = getattr(self, "Object", None)
            sketch = getattr(obj, "Sketch", None) if obj is not None else None
            return [sketch] if sketch is not None else []

        def canDragObjects(self):
            return True

        def canDragObject(self, obj):
            return True

        def dragObject(self, vobj, obj):
            loop = vobj.Object
            if getattr(loop, "Sketch", None) is obj:
                old = auto_label(loop)
                loop.Sketch = None
                labels_mod.retitle(loop, old, auto_label(loop))
                visibility.sync_from_children(loop)
                loop.Document.recompute()

        def canDropObjects(self):
            return True

        def canDropObject(self, obj):
            return monitors_mod._is_curve_object(obj)

        def dropObject(self, vobj, obj):
            attach_curve(vobj.Object, obj)
            self._rebuild()

        def setEdit(self, vobj, mode=0):
            if mode != 0:
                return None
            Gui.Control.closeDialog()
            Gui.Control.showDialog(TaskCurrentLoopPanel(vobj.Object))
            return True

        def unsetEdit(self, vobj, mode=0):
            Gui.Control.closeDialog()
            return True

        def doubleClicked(self, vobj):
            return self.setEdit(vobj, 0)

        def dumps(self):
            return None

        def loads(self, state):
            return None

        __getstate__ = dumps
        __setstate__ = loads

    def _qt_widgets():
        try:
            from PySide import QtWidgets
        except ImportError:
            from PySide import QtGui as QtWidgets
        return QtWidgets

    class TaskCurrentLoopPanel:
        """Current and direction of one Set Current loop."""

        def __init__(self, obj):
            QtWidgets = _qt_widgets()
            self.obj = obj
            form = QtWidgets.QWidget()
            form.setWindowTitle("Wavesim Set Current")
            layout = QtWidgets.QFormLayout(form)

            self._current = QtWidgets.QDoubleSpinBox()
            self._current.setRange(-1.0e9, 1.0e9)
            self._current.setDecimals(6)
            self._current.setSuffix(" A")
            self._current.setValue(float(getattr(obj, "Current", 1.0)))
            layout.addRow("Current:", self._current)

            self._reverse = QtWidgets.QCheckBox(
                "Reverse (run against the curve's direction)")
            self._reverse.setChecked(bool(getattr(obj, "Reverse", False)))
            layout.addRow(self._reverse)

            self._status = QtWidgets.QLabel()
            self._status.setWordWrap(True)
            layout.addRow(self._status)

            info = QtWidgets.QLabel(
                "A DC current around the closed curve, carried as a filament "
                "(a wire with no thickness). Positive current flows the way "
                "the arrow on the curve points, which is the curve's own "
                "direction -- the same convention a Current Monitor uses, so a "
                "monitor on the same sketch reads +I. A filament's own "
                "inductance depends on the mesh, since on the grid it is a "
                "wire a fraction of a cell thick, so the results show only "
                "its mutual inductance with other sources. For the inductance "
                "of a real conductor, put a DC Current Port across a gap in it."
            )
            info.setWordWrap(True)
            layout.addRow(info)

            self._current.valueChanged.connect(self._refresh)
            self._reverse.toggled.connect(self._refresh)
            self._refresh()
            self.form = form

        def _refresh(self, *_):
            # The stored current is not what counts here: the spin box's is.
            zero = "its current is 0 A"
            problem = loop_problem(self.obj)
            if problem == zero:
                problem = None
            if problem is None and self._current.value() == 0.0:
                problem = zero
            if problem is not None:
                self._status.setText("<b>Not usable yet:</b> " + problem + ".")
            else:
                wire = _wire(self.obj)
                self._status.setText(
                    "Closed curve '{}', {:.4g} mm round.".format(
                        self.obj.Sketch.Label, wire.Length))

        def accept(self):
            doc = self.obj.Document
            doc.openTransaction("Wavesim: Edit Set Current")
            self.obj.Current = float(self._current.value())
            self.obj.Reverse = bool(self._reverse.isChecked())
            doc.commitTransaction()
            doc.recompute()
            Gui.Control.closeDialog()
            return True

        def reject(self):
            Gui.Control.closeDialog()
            return True

        def getStandardButtons(self):
            QtWidgets = _qt_widgets()
            buttons = (QtWidgets.QDialogButtonBox.Ok
                       | QtWidgets.QDialogButtonBox.Cancel)
            return int(getattr(buttons, "value", buttons))

    class CommandSetCurrent:
        """Add a Set Current loop (magnetostatic mode)."""

        def GetResources(self):
            return {
                "Pixmap": _ICON,
                "MenuText": "Set Current",
                "ToolTip": "Magnetostatic mode: drive a DC current around a "
                "closed sketch curve. Select the sketch first, or drag it onto "
                "the new object in the tree afterwards",
            }

        def Activated(self):
            doc = FreeCAD.ActiveDocument
            sim = active_simulation(doc)
            if sim is None:
                return
            # A curve selected beforehand is taken as the loop.
            curve = None
            for sel in Gui.Selection.getSelection():
                if monitors_mod._is_curve_object(sel):
                    curve = sel
                    break
            doc.openTransaction("Wavesim: Set Current")
            try:
                obj = new_current_loop(sim, curve)
            except Exception:
                doc.abortTransaction()
                raise
            doc.commitTransaction()
            doc.recompute()
            if curve is None:
                FreeCAD.Console.PrintMessage(
                    "Wavesim: drag a closed sketch from the model tree onto "
                    "'{}' to set the loop the current flows around.\n".format(
                        obj.Label))
            Gui.Control.closeDialog()
            Gui.Control.showDialog(TaskCurrentLoopPanel(obj))

        def IsActive(self):
            # Magnetostatics, and particle tracking (the loop's field steers
            # the beam).
            from wavesim_workbench.commands import takes_current_loops
            sim = active_simulation(FreeCAD.ActiveDocument)
            return sim is not None and takes_current_loops(sim)

    Gui.addCommand("Wavesim_SetCurrent", CommandSetCurrent())
else:
    CurrentLoopViewProvider = None
