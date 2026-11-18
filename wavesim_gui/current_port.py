# -*- coding: utf-8 -*-
"""Current Port: a DC current driven across a gap in a conductor (magnetostatics).

Where a Set Current loop is a filament in free space, a Current Port drives a
current through the model's own conductors. The user cuts a gap in a conductor
path and picks the two faces either side of it:

* **Terminal A and terminal B** are two planar CAD faces, one either side of
  the gap. Positive current crosses the gap from A to B, then returns from B
  back to A through the conductor -- PEC, a sigma body, or the flux walls.
  The order is the polarity, so the two are separate links rather than one
  list, and Swap exchanges them.
* **The channel** is the gap's volume, which the source current crosses: a
  ruled loft between the two faces' outlines, built here and voxelised by
  :func:`wavesim_gui.voxelize._port_channel`. Nobody draws it.

The solver (``wavesim.Magnetostatics.add_port``) wants the terminals as node
masks. Those are derived by the runner, which has the solver's own conductor
node mask: the channel's node closure, restricted to conductor nodes, split by
which face plane each node is nearer. The job carries each face as a point and
a normal for that split.

Importing this module registers ``Wavesim_AddCurrentPort`` with
``Gui.addCommand`` when a GUI is available.
"""

import os

import FreeCAD

from wavesim_gui import labels as labels_mod
from wavesim_gui import lumped_port as lumped_mod
from wavesim_gui.commands import active_simulation, is_magnetostatic

_TYPE = "CurrentPort"
_TYPE_PROP = "WavesimType"
_SOURCES_GROUP = "Sources"

_WB_DIR = os.path.join(FreeCAD.getUserAppDataDir(), "Mod", "wavesim-workbench")
_ICON = os.path.join(_WB_DIR, "Resources", "icons", "current_port.svg")

# Amber like every source; the two terminals take the lumped port's +/- tints,
# A (where current leaves into the gap) green and B red.
_ARROW_COLOR = (0.95, 0.55, 0.05)
_A_COLOR = (0.10, 0.80, 0.10)
_B_COLOR = (0.90, 0.20, 0.20)
_ARROW_FRACTION = 0.35            # of the gap, for the arrow head

_MM_PER_M = 1000.0
# How far apart (mm) two face planes must be to count as a gap at all, and how
# close to parallel (|cos|) the two normals are for the extrusion fallback.
_MIN_GAP_MM = 1.0e-6
_PARALLEL_COS = 1.0 - 1.0e-9

_TERMINALS = ("TerminalA", "TerminalB")


# --------------------------------------------------------------------------- #
# Document object
# --------------------------------------------------------------------------- #

class CurrentPortObject:
    """``Proxy`` for a Current Port.

    Properties:
        ``TerminalA`` / ``TerminalB`` -- the two planar faces either side of
            the gap (``App::PropertyLinkSubGlobal``, so a face of a PartDesign
            Body can be picked).
        ``Current`` -- amperes, positive across the gap from A to B.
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
    lumped_mod._ensure_terminal_prop(
        obj, "TerminalA",
        "Planar face on the side of the gap the current leaves from. Set via "
        "the task panel.")
    lumped_mod._ensure_terminal_prop(
        obj, "TerminalB",
        "Planar face on the side of the gap the current arrives at. Set via "
        "the task panel.")
    if not hasattr(obj, "Current"):
        obj.addProperty(
            "App::PropertyFloat", "Current", "Current",
            "DC current in amperes, positive across the gap from terminal A to "
            "terminal B (and back from B to A through the conductor)")
        obj.Current = 1.0


def is_current_port(obj):
    return getattr(obj, _TYPE_PROP, None) == _TYPE


def sources_group(sim):
    if sim is None:
        return None
    for child in sim.Group:
        if child.Name == _SOURCES_GROUP or child.Label == _SOURCES_GROUP:
            return child
    return sim


def find_current_ports(sim):
    """Every Current Port under the Simulation *sim*."""
    grp = sources_group(sim)
    if grp is None:
        return []
    return [o for o in getattr(grp, "Group", []) if is_current_port(o)]


def _link_desc(link):
    if not link:
        return None
    try:
        obj = link[0]
        subs = [s for s in (link[1] or []) if s]
    except Exception:                                          # noqa: BLE001
        return None
    if obj is None:
        return None
    return "{}.{}".format(obj.Label, subs[0]) if subs else obj.Label


def auto_label(obj):
    a = _link_desc(getattr(obj, "TerminalA", None))
    b = _link_desc(getattr(obj, "TerminalB", None))
    if a and b:
        return "Current Port ({} -> {})".format(a, b)
    return "Current Port"


def new_current_port(sim, terminal_a=None, terminal_b=None):
    """Create a Current Port under *sim*, with the given ``(obj, [sub])`` links.

    The one creation path shared by the command and the scripting API; the
    caller owns the transaction and the recompute.
    """
    doc = sim.Document
    obj = doc.addObject("App::FeaturePython", _TYPE)
    CurrentPortObject(obj)
    if FreeCAD.GuiUp:
        CurrentPortViewProvider(obj.ViewObject)
    sources_group(sim).addObject(obj)
    if terminal_a is not None:
        obj.TerminalA = terminal_a
    if terminal_b is not None:
        obj.TerminalB = terminal_b
    obj.Label = auto_label(obj)
    return obj


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #

def terminal_face(obj, prop):
    """``(face, problem)`` for one terminal: the global-frame face, or why not."""
    which = "terminal " + prop[-1]
    link = getattr(obj, prop, None)
    owner, shapes = lumped_mod._link_shapes(link)
    if owner is None:
        return None, "{} is not set: pick a face".format(which)
    if not shapes:
        return None, "{}'s face no longer exists on '{}'".format(
            which, owner.Label)
    if len(shapes) != 1:
        return None, "{} must be a single face".format(which)
    shape = shapes[0]
    faces = [shape] if getattr(shape, "ShapeType", "") == "Face" \
        else list(getattr(shape, "Faces", []) or [])
    if len(faces) != 1:
        return None, "{} must be a single face, not '{}'".format(
            which, owner.Label)
    if lumped_mod._face_plane(faces[0]) is None:
        return None, ("{} is curved; a Current Port needs two flat faces "
                      "facing each other across the gap".format(which))
    return faces[0], None


def terminal_faces(obj):
    """``(face_a, face_b, problem)``; the faces are None when there is a problem."""
    fa, problem = terminal_face(obj, "TerminalA")
    if problem is not None:
        return None, None, problem
    fb, problem = terminal_face(obj, "TerminalB")
    if problem is not None:
        return None, None, problem
    pa, na = lumped_mod._face_plane(fa)
    pb, nb = lumped_mod._face_plane(fb)
    gap = pb - pa
    if gap.Length <= _MIN_GAP_MM:
        return None, None, "terminals A and B are the same face"
    if abs(gap.dot(na)) <= _MIN_GAP_MM and abs(gap.dot(nb)) <= _MIN_GAP_MM:
        return None, None, ("terminals A and B lie in one plane; pick the two "
                            "faces that face each other across the gap")
    return fa, fb, None


def port_problem(obj):
    """Why *obj* cannot drive a run, or ``None`` if it can."""
    _fa, _fb, problem = terminal_faces(obj)
    if problem is not None:
        return problem
    if float(getattr(obj, "Current", 0.0)) == 0.0:
        return "its current is 0 A"
    if channel_solid(obj) is None:
        return "no gap volume could be built between its two faces"
    return None


def gap_mm(obj):
    """Distance (mm) between the two faces along A's normal, or ``None``."""
    fa, fb, problem = terminal_faces(obj)
    if problem is not None:
        return None
    pa, na = lumped_mod._face_plane(fa)
    pb, _nb = lumped_mod._face_plane(fb)
    return abs((pb - pa).dot(na))


def channel_solid(obj):
    """The gap volume: a ruled loft between the two faces' outlines, or None.

    OCC orders the two wires compatibly itself, so faces whose outlines run in
    opposite senses (which two faces facing each other always do) or start at
    different corners still give an untwisted solid. Should the loft fail or
    come out empty anyway, two parallel faces fall back to extruding A across
    the gap, which is the same solid when their outlines match.
    """
    import Part

    fa, fb, problem = terminal_faces(obj)
    if problem is not None:
        return None
    try:
        loft = Part.makeLoft([fa.OuterWire, fb.OuterWire], True, True)
        if loft.isValid() and loft.Solids and loft.Volume > 0.0:
            return loft
    except Exception:                                          # noqa: BLE001
        pass
    pa, na = lumped_mod._face_plane(fa)
    pb, nb = lumped_mod._face_plane(fb)
    if abs(na.dot(nb)) < _PARALLEL_COS:
        return None
    try:
        solid = fa.extrude(na * (pb - pa).dot(na))
        return solid if solid.Volume > 0.0 else None
    except Exception:                                          # noqa: BLE001
        return None


def terminal_planes_m(obj, origin_m):
    """``{"a": {point, normal}, "b": ...}`` in solver metres, for the split."""
    fa, fb, problem = terminal_faces(obj)
    if problem is not None:
        return None
    out = {}
    for key, face in (("a", fa), ("b", fb)):
        p, n = lumped_mod._face_plane(face)
        out[key] = {
            "point": [p.x / _MM_PER_M - origin_m[0],
                      p.y / _MM_PER_M - origin_m[1],
                      p.z / _MM_PER_M - origin_m[2]],
            "normal": [float(n.x), float(n.y), float(n.z)],
        }
    return out


def port_points_mm(sim):
    """Bounding-box corners of every port's gap, for the domain auto-size."""
    pts = []
    for obj in find_current_ports(sim):
        solid = channel_solid(obj)
        if solid is None:
            continue
        bb = solid.BoundBox
        pts.append((bb.XMin, bb.YMin, bb.ZMin))
        pts.append((bb.XMax, bb.YMax, bb.ZMax))
    return pts


def _arrow_frame(obj):
    """``(start, end)`` world-mm of the A -> B arrow (face centres), or None."""
    fa, fb, problem = terminal_faces(obj)
    if problem is not None:
        return None
    a = FreeCAD.Vector(fa.CenterOfMass)
    b = FreeCAD.Vector(fb.CenterOfMass)
    if float(getattr(obj, "Current", 0.0)) < 0.0:
        a, b = b, a
    return a, b


# --------------------------------------------------------------------------- #
# Return path (before the run)
# --------------------------------------------------------------------------- #

def _conductive_bodies(sim):
    """``[(body, kind)]`` for the solids a port's current can return through.

    PEC bodies always; sigma bodies above the solver's own conductor threshold
    (1e3 S/m), which is what decides it until a per-material choice exists.
    """
    from wavesim_gui import materials as materials_mod

    out = []
    for body, _name, _volts in materials_mod.conductors(sim):
        out.append((body, "PEC"))
    for mat in materials_mod.find_materials(sim):
        if materials_mod.is_pec(mat):
            continue
        if materials_mod.material_sigma(mat) <= SIGMA_CONDUCTOR_S_PER_M:
            continue
        for body in getattr(mat, "Bodies", []) or []:
            shape = getattr(body, "Shape", None)
            if shape is not None and getattr(shape, "Solids", None):
                out.append((body, "sigma"))
    return out


# Mirrors ``wavesim.magnetostatics.CONDUCTOR_SIGMA_THRESHOLD`` (the workbench
# cannot import the solver). Bodies above it carry current by default.
SIGMA_CONDUCTOR_S_PER_M = 1.0e3


def _face_touches(face, body, tol):
    from wavesim_gui import potentials as pot_mod

    shape = getattr(body, "Shape", None)
    if shape is None:
        return False
    try:
        if not pot_mod._bboxes_touch(face.BoundBox, shape.BoundBox, tol):
            return False
        return float(face.distToShape(shape)[0]) <= tol
    except Exception:                                          # noqa: BLE001
        return False


def return_path_warnings(sim, ports=None):
    """Console warnings about each port's circuit, read off the CAD solids.

    A terminal face that touches no conductor, and two terminals whose
    conductors never meet, are both refusals the solver will make later with
    the voxelised geometry (and it is the authority -- a flux wall joins
    everything it touches, which this does not try to predict). Said here
    first, in the model's own names, before the voxeliser has run.
    """
    from wavesim_gui import potentials as pot_mod

    ports = find_current_ports(sim) if ports is None else ports
    if not ports:
        return []
    bodies = _conductive_bodies(sim)
    groups = pot_mod.touching_groups([b for b, _k in bodies]) if bodies else []
    group_of = {}
    for gi, members in enumerate(groups):
        for i in members:
            group_of[i] = gi
    tol = max(pot_mod.TOUCH_TOL_MM, 1.0e-6)
    out = []
    for port in ports:
        fa, fb, problem = terminal_faces(port)
        if problem is not None:
            continue
        on = {}
        for key, face in (("A", fa), ("B", fb)):
            on[key] = {group_of[i] for i, (body, _k) in enumerate(bodies)
                       if _face_touches(face, body, tol)}
            if not on[key]:
                out.append(
                    "Current Port '{}': terminal {} touches no conductor (PEC "
                    "or a body above {:g} S/m), so the current has nowhere to "
                    "go. Pick a face of the conductor either side of the gap."
                    .format(port.Label, key, SIGMA_CONDUCTOR_S_PER_M))
        if on["A"] and on["B"] and not (on["A"] & on["B"]):
            out.append(
                "Current Port '{}': the conductors at its two terminals do not "
                "touch each other, so the current has no way back from B to A "
                "unless both reach a flux wall. Close the circuit with PEC or "
                "a conductive body.".format(port.Label))
    return out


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

    class CurrentPortViewProvider:
        """Tints the two terminal faces and draws an arrow across the gap.

        The faces belong to the user's bodies, so they are drawn over (a
        slightly lifted copy of each), never recoloured; the port claims no
        children, as a lumped port claims none.
        """

        def __init__(self, vobj):
            vobj.Proxy = self

        def attach(self, vobj):
            from pivy import coin

            self.ViewObject = vobj
            self.Object = vobj.Object
            root = coin.SoSeparator()
            self._faces = {}
            for key, color in (("A", _A_COLOR), ("B", _B_COLOR)):
                sep = coin.SoSeparator()
                mat = coin.SoMaterial()
                mat.diffuseColor.setValue(*color)
                mat.transparency = 0.35
                sep.addChild(mat)
                coords = coin.SoCoordinate3()
                sep.addChild(coords)
                fset = coin.SoIndexedFaceSet()
                sep.addChild(fset)
                root.addChild(sep)
                self._faces[key] = (coords, fset)

            arrow = coin.SoSeparator()
            color = coin.SoBaseColor()
            color.rgb.setValue(*_ARROW_COLOR)
            arrow.addChild(color)
            self._line_coords = coin.SoCoordinate3()
            arrow.addChild(self._line_coords)
            style = coin.SoDrawStyle()
            style.lineWidth = 3
            arrow.addChild(style)
            self._line = coin.SoLineSet()
            self._line.numVertices.setValue(0)
            arrow.addChild(self._line)
            head = coin.SoSeparator()
            self._pos = coin.SoTranslation()
            head.addChild(self._pos)
            self._rot = coin.SoRotation()
            head.addChild(self._rot)
            self._scale = coin.SoScale()
            self._scale.scaleFactor.setValue(0.0, 0.0, 0.0)
            head.addChild(self._scale)
            cone = coin.SoCone()          # axis +Y, centred on the origin
            cone.bottomRadius = 0.35
            cone.height = 1.0
            head.addChild(cone)
            arrow.addChild(head)
            root.addChild(arrow)
            self._root = root
            vobj.addDisplayMode(root, "Default")
            self._rebuild()

        def _set_face(self, key, face, lift):
            coords, fset = self._faces[key]
            if face is None:
                fset.coordIndex.setValue(-1)
                coords.point.setNum(0)
                return
            try:
                verts, tris = face.tessellate(0.05)
                _p, n = lumped_mod._face_plane(face)
            except Exception:                                  # noqa: BLE001
                fset.coordIndex.setValue(-1)
                coords.point.setNum(0)
                return
            # Lift the copy off the body's own face so the two do not z-fight.
            pts = [(v.x + n.x * lift, v.y + n.y * lift, v.z + n.z * lift)
                   for v in verts]
            coords.point.setValues(0, len(pts), pts)
            if coords.point.getNum() > len(pts):
                coords.point.deleteValues(len(pts))
            idx = []
            for t in tris:
                idx.extend([int(t[0]), int(t[1]), int(t[2]), -1])
            fset.coordIndex.setValues(0, len(idx), idx)
            if fset.coordIndex.getNum() > len(idx):
                fset.coordIndex.deleteValues(len(idx))

        def _rebuild(self):
            from pivy import coin

            obj = getattr(self, "Object", None)
            if obj is None:
                return
            fa, _ = terminal_face(obj, "TerminalA")
            fb, _ = terminal_face(obj, "TerminalB")
            gap = gap_mm(obj) or 0.0
            lift = max(gap * 0.02, 1.0e-3)
            self._set_face("A", fa, lift)
            self._set_face("B", fb, lift)
            frame = _arrow_frame(obj)
            if frame is None:
                self._line.numVertices.setValue(0)
                self._scale.scaleFactor.setValue(0.0, 0.0, 0.0)
                return
            a, b = frame
            d = b - a
            if d.Length <= 0.0:
                self._line.numVertices.setValue(0)
                self._scale.scaleFactor.setValue(0.0, 0.0, 0.0)
                return
            self._line_coords.point.setValues(
                0, 2, [(a.x, a.y, a.z), (b.x, b.y, b.z)])
            self._line.numVertices.setValue(2)
            size = _ARROW_FRACTION * max(gap, 1.0e-3)
            tip = b - d * (1.0 / d.Length) * (0.5 * size)
            self._pos.translation.setValue(tip.x, tip.y, tip.z)
            self._rot.rotation.setValue(coin.SbRotation(
                coin.SbVec3f(0.0, 1.0, 0.0), coin.SbVec3f(d.x, d.y, d.z)))
            self._scale.scaleFactor.setValue(size, size, size)

        def updateData(self, obj, prop):
            if prop in ("TerminalA", "TerminalB", "Current"):
                self._rebuild()

        def getDisplayModes(self, vobj):
            return ["Default"]

        def getDefaultDisplayMode(self):
            return "Default"

        def setDisplayMode(self, mode):
            return mode

        def getIcon(self):
            return _ICON

        def setEdit(self, vobj, mode=0):
            if mode != 0:
                return None
            _open_panel(vobj.Object)
            return True

        def unsetEdit(self, vobj, mode=0):
            Gui.Control.closeDialog()
            return True

        def doubleClicked(self, vobj):
            _open_panel(vobj.Object)
            return True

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

    def selected_faces():
        """``[(obj, [sub]), ...]`` for every face picked in the 3D view."""
        picks = []
        for sel in Gui.Selection.getSelectionEx():
            for name in getattr(sel, "SubElementNames", []) or []:
                if name.startswith("Face"):
                    picks.append((sel.Object, [name]))
        return picks

    class TaskCurrentPortPanel:
        """Terminals and current of one Current Port."""

        def __init__(self, obj, created=False):
            QtWidgets = _qt_widgets()
            self._QtWidgets = QtWidgets
            self.obj = obj
            self.created = created
            # Picks write through live (so the overlay follows them); these
            # are what Cancel restores.
            self._orig = {p: getattr(obj, p, None) for p in _TERMINALS}

            form = QtWidgets.QWidget()
            form.setWindowTitle("Wavesim Current Port")
            layout = QtWidgets.QFormLayout(form)
            self.form = form

            self._labels = {}
            for prop in _TERMINALS:
                label = QtWidgets.QLabel()
                label.setWordWrap(True)
                self._labels[prop] = label
                layout.addRow("Terminal {}:".format(prop[-1]), label)
                layout.addRow("", self._pick_row(prop))
            swap = QtWidgets.QPushButton("Swap A / B")
            swap.clicked.connect(self._swap)
            layout.addRow("", swap)

            self._current = QtWidgets.QDoubleSpinBox()
            self._current.setRange(-1.0e9, 1.0e9)
            self._current.setDecimals(6)
            self._current.setSuffix(" A")
            self._current.setValue(float(getattr(obj, "Current", 1.0)))
            self._current.valueChanged.connect(self._refresh)
            layout.addRow("Current:", self._current)

            self._status = QtWidgets.QLabel()
            self._status.setWordWrap(True)
            layout.addRow(self._status)

            info = QtWidgets.QLabel(
                "A DC current driven across a gap in a conductor. Pick the "
                "two flat faces facing each other across the gap: positive "
                "current leaves terminal A (green), crosses the gap to "
                "terminal B (red), and returns from B to A through the "
                "conductor -- PEC, a conductive body, or the flux walls. The "
                "gap's volume between the two faces carries the source "
                "current, so leave it empty (no metal in it). The results "
                "give the circuit's inductance, and its resistance when the "
                "return path runs through a conductive body rather than PEC."
            )
            info.setWordWrap(True)
            layout.addRow(info)
            self._refresh()

        def _pick_row(self, prop):
            QtWidgets = self._QtWidgets
            row = QtWidgets.QWidget()
            hbox = QtWidgets.QHBoxLayout(row)
            hbox.setContentsMargins(0, 0, 0, 0)
            pick = QtWidgets.QPushButton("Set from selection")
            clear = QtWidgets.QPushButton("Clear")
            hbox.addWidget(pick)
            hbox.addWidget(clear)
            pick.clicked.connect(lambda *_: self._pick(prop))
            clear.clicked.connect(lambda *_: self._set(prop, None))
            return row

        def _pick(self, prop):
            faces = selected_faces()
            if not faces:
                self._QtWidgets.QMessageBox.information(
                    self.form, "Wavesim Current Port",
                    "Select one flat face in the 3D view first, then click "
                    "'Set from selection'.")
                return
            self._set(prop, faces[0])

        def _set(self, prop, link):
            setattr(self.obj, prop, link)
            self.obj.Document.recompute()
            self._refresh()

        def _swap(self, *_):
            a = getattr(self.obj, "TerminalA", None)
            b = getattr(self.obj, "TerminalB", None)
            self.obj.TerminalA = b
            self.obj.TerminalB = a
            self.obj.Document.recompute()
            self._refresh()

        def _refresh(self, *_):
            for prop in _TERMINALS:
                desc = _link_desc(getattr(self.obj, prop, None))
                self._labels[prop].setText(desc or "(none)")
            fa, fb, problem = terminal_faces(self.obj)
            if problem is None and self._current.value() == 0.0:
                problem = "its current is 0 A"
            if problem is None and channel_solid(self.obj) is None:
                problem = "no gap volume could be built between the two faces"
            if problem is not None:
                self._status.setText("<b>Not usable yet:</b> {}.".format(
                    problem))
                return
            lines = ["Gap {:.4g} mm between the faces.".format(
                gap_mm(self.obj))]
            sim = active_simulation(self.obj.Document)
            if sim is not None:
                for message in return_path_warnings(sim, [self.obj]):
                    lines.append("<b>Note:</b> " + message.split(": ", 1)[-1])
            self._status.setText(" ".join(lines))

        def getStandardButtons(self):
            QtWidgets = self._QtWidgets
            buttons = (QtWidgets.QDialogButtonBox.Ok
                       | QtWidgets.QDialogButtonBox.Cancel)
            return int(getattr(buttons, "value", buttons))

        def accept(self):
            from wavesim_gui import domain as domain_mod

            doc = self.obj.Document
            # Restore the pre-edit picks so the transaction records the whole
            # change for undo (the picks above wrote through live).
            new = {p: getattr(self.obj, p, None) for p in _TERMINALS}
            for p in _TERMINALS:
                setattr(self.obj, p, self._orig[p])
            old_auto = auto_label(self.obj)
            doc.openTransaction("Wavesim: Edit Current Port")
            for p in _TERMINALS:
                setattr(self.obj, p, new[p])
            self.obj.Current = float(self._current.value())
            labels_mod.retitle(self.obj, old_auto, auto_label(self.obj))
            doc.commitTransaction()
            doc.recompute()
            domain_mod.notify_domain_inputs_changed(doc)
            Gui.Control.closeDialog()
            return True

        def reject(self):
            doc = self.obj.Document
            if self.created:
                doc.openTransaction("Wavesim: Cancel Current Port")
                doc.removeObject(self.obj.Name)
                doc.commitTransaction()
            else:
                for p in _TERMINALS:
                    setattr(self.obj, p, self._orig[p])
            doc.recompute()
            Gui.Control.closeDialog()
            return True

    def _open_panel(obj, created=False):
        Gui.Control.closeDialog()
        Gui.Control.showDialog(TaskCurrentPortPanel(obj, created=created))

    class CommandAddCurrentPort:
        """Add a Current Port across a gap (magnetostatic mode)."""

        def GetResources(self):
            return {
                "Pixmap": _ICON,
                "MenuText": "Add Current Port",
                "ToolTip": "Magnetostatic mode: drive a DC current across a "
                "gap in a conductor. Select the two flat faces either side of "
                "the gap first (A, then B), or pick them in the panel",
            }

        def Activated(self):
            doc = FreeCAD.ActiveDocument
            sim = active_simulation(doc)
            if sim is None:
                return
            faces = selected_faces()
            a = faces[0] if faces else None
            b = faces[1] if len(faces) > 1 else None
            doc.openTransaction("Wavesim: Add Current Port")
            try:
                obj = new_current_port(sim, a, b)
            except Exception:
                doc.abortTransaction()
                raise
            doc.commitTransaction()
            doc.recompute()
            _open_panel(obj, created=True)

        def IsActive(self):
            sim = active_simulation(FreeCAD.ActiveDocument)
            return sim is not None and is_magnetostatic(sim)

    Gui.addCommand("Wavesim_AddCurrentPort", CommandAddCurrentPort())
else:
    CurrentPortViewProvider = None
