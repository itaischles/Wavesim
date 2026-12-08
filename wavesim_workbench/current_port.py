# -*- coding: utf-8 -*-
"""DC Current Port: a DC current driven across a gap in a conductor (magnetostatics).

Where a Set Current loop is a filament in free space, a DC Current Port drives a
current through the model's own conductors. The user cuts a gap in a conductor
path and picks the two faces either side of it:

* **Terminal A and terminal B** are two planar CAD faces, one either side of
  the gap. Positive current crosses the gap from A to B, then returns from B
  back to A through the conductor -- PEC, a sigma body, or the flux walls.
  The order is the polarity, so the two are separate links rather than one
  list, and Swap exchanges them.
* **The channel** is the gap's volume, which the source current crosses: a
  ruled loft between the two faces' outlines, built here and voxelised by
  :func:`wavesim_workbench.voxelize._port_channel`. Nobody draws it.

The solver (``wavesim_solver.Magnetostatics.add_port``) wants the terminals as node
masks. Those are derived by the runner, which has the solver's own conductor
node mask: the channel's node closure, restricted to conductor nodes, split by
which face plane each node is nearer. The job carries each face as a point and
a normal for that split.

Importing this module registers ``Wavesim_AddCurrentPort`` with
``Gui.addCommand`` when a GUI is available.
"""

import os

import FreeCAD

from wavesim_workbench import labels as labels_mod
from wavesim_workbench import lumped_port as lumped_mod
from wavesim_workbench.commands import active_simulation, is_magnetostatic
from wavesim_workbench.paths import ICONS_DIR

_TYPE = "CurrentPort"
_TYPE_PROP = "WavesimType"
_SOURCES_GROUP = "Sources"

_ICON = os.path.join(ICONS_DIR, "current_port.svg")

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

# How the port is driven. A voltage drive sets I = V/R from the circuit's own
# DC resistance, so it needs a resistive (sigma) path; see the runner.
DRIVE_CURRENT = "Current"
DRIVE_VOLTAGE = "Voltage"
DRIVE_CHOICES = [DRIVE_CURRENT, DRIVE_VOLTAGE]

# Shown in the panel when a voltage drive shares the model with other sources.
TWO_SOLVE_NOTE = ("Voltage drive with more than one source needs an extra "
                  "solve to find this port's resistance first (none when the "
                  "inductance matrix is extracted, which finds it anyway). "
                  "With this port alone it needs one.")


# --------------------------------------------------------------------------- #
# Document object
# --------------------------------------------------------------------------- #

class CurrentPortObject:
    """``Proxy`` for a DC Current Port.

    Properties:
        ``TerminalA`` / ``TerminalB`` -- the two planar faces either side of
            the gap (``App::PropertyLinkSubGlobal``, so a face of a PartDesign
            Body can be picked).
        ``Drive`` -- ``Current`` (a current source) or ``Voltage``.
        ``Current`` -- amperes, positive across the gap from A to B.
        ``Voltage`` -- volts, the EMF driving I = V/R in that same direction;
            R is the circuit's DC resistance, so it needs a conductive body
            in the circuit (an all-PEC one has R = 0).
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
    if not hasattr(obj, "Drive"):
        obj.addProperty(
            "App::PropertyEnumeration", "Drive", "Current",
            "Current: a DC current source. Voltage: an EMF that drives "
            "I = V/R, R being the circuit's DC resistance")
        obj.Drive = list(DRIVE_CHOICES)
        obj.Drive = DRIVE_CURRENT
    if not hasattr(obj, "Voltage"):
        obj.addProperty(
            "App::PropertyFloat", "Voltage", "Current",
            "EMF in volts when Drive is Voltage, positive driving current "
            "across the gap from terminal A to terminal B")
        obj.Voltage = 1.0


def drive_mode(obj):
    """``"current"`` or ``"voltage"``: the job token for the port's drive."""
    return "voltage" if str(getattr(obj, "Drive", DRIVE_CURRENT)) \
        == DRIVE_VOLTAGE else "current"


def other_sources(obj):
    """How many sources besides *obj* the port's simulation has."""
    from wavesim_workbench import current_loop as loop_mod

    sim = active_simulation(obj.Document)
    if sim is None:
        return 0
    return (len(loop_mod.find_current_loops(sim))
            + len([p for p in find_current_ports(sim) if p is not obj]))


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
    """Every DC Current Port under the Simulation *sim*."""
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
        return "DC Current Port ({} -> {})".format(a, b)
    return "DC Current Port"


def new_current_port(sim, terminal_a=None, terminal_b=None):
    """Create a DC Current Port under *sim*, with the given ``(obj, [sub])`` links.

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
        return None, ("{} is curved; a DC Current Port needs two flat faces "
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
    if drive_mode(obj) == "voltage":
        if float(getattr(obj, "Voltage", 0.0)) == 0.0:
            return "its voltage is 0 V"
    elif float(getattr(obj, "Current", 0.0)) == 0.0:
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
    value = (getattr(obj, "Voltage", 0.0) if drive_mode(obj) == "voltage"
             else getattr(obj, "Current", 0.0))
    if float(value) < 0.0:
        a, b = b, a
    return a, b


# --------------------------------------------------------------------------- #
# Return path (before the run)
# --------------------------------------------------------------------------- #

def _conductive_bodies(sim):
    """``[(body, kind)]`` for the solids a port's current can return through.

    PEC bodies always; sigma bodies whose material carries current in
    magnetostatics (its ``MSConductor`` choice, see
    :func:`wavesim_workbench.materials.ms_carries_current`).

    One entry per **solid**, not per object: a part whose shape is two
    disjoint solids (a ring cut through at two gaps) is two conductors, and
    treating it as one would join the two sides of the gap it was cut by.
    """
    from wavesim_workbench import materials as materials_mod

    out = []
    for body, _name, _volts in materials_mod.conductors(sim):
        out.extend((piece, "PEC") for piece in _solid_pieces(body))
    for body in materials_mod.ms_conductor_bodies(sim):
        out.extend((piece, "sigma") for piece in _solid_pieces(body))
    return out


class _Piece(object):
    """One solid of a body, shaped like a document object for the sweep."""

    def __init__(self, body, shape, index, count):
        self.Shape = shape
        self.Label = (body.Label if count == 1
                      else "{} (solid {})".format(body.Label, index + 1))


def _solid_pieces(body):
    shape = getattr(body, "Shape", None)
    solids = list(getattr(shape, "Solids", []) or []) if shape else []
    return [_Piece(body, s, i, len(solids)) for i, s in enumerate(solids)]


def _face_touches(face, body, tol):
    from wavesim_workbench import potentials as pot_mod

    shape = getattr(body, "Shape", None)
    if shape is None:
        return False
    try:
        if not pot_mod._bboxes_touch(face.BoundBox, shape.BoundBox, tol):
            return False
        return float(face.distToShape(shape)[0]) <= tol
    except Exception:                                          # noqa: BLE001
        return False


def return_path_warnings(sim, ports=None, drive=None):
    """Console warnings about each port's circuit, read off the CAD solids.

    *drive* (``"current"``/``"voltage"``) overrides every given port's stored
    drive: the panel asks about what it shows, before OK stores it.

    A terminal face that touches no conductor, and two terminals whose
    conductors never meet, are both refusals the solver will make later with
    the voxelised geometry (and it is the authority -- a flux wall joins
    everything it touches, which this does not try to predict). Said here
    first, in the model's own names, before the voxeliser has run.
    """
    from wavesim_workbench import potentials as pot_mod

    whole = ports is None
    ports = find_current_ports(sim) if ports is None else ports
    bodies = _conductive_bodies(sim)
    if not ports and not (whole and any(k == "sigma" for _b, k in bodies)):
        return []
    groups = pot_mod.touching_groups([b for b, _k in bodies]) if bodies else []
    group_of = {}
    for gi, members in enumerate(groups):
        for i in members:
            group_of[i] = gi
    # The same bodies, joined through PEC only: a voltage drive whose two
    # terminals share one of these has R = 0.
    pec_idx = [i for i, (_b, k) in enumerate(bodies) if k == "PEC"]
    pec_groups = (pot_mod.touching_groups([bodies[i][0] for i in pec_idx])
                  if pec_idx else [])
    pec_group_of = {}
    for gi, members in enumerate(pec_groups):
        for m in members:
            pec_group_of[pec_idx[m]] = gi
    tol = max(pot_mod.TOUCH_TOL_MM, 1.0e-6)
    out = []
    reached = set()
    for port in ports:
        fa, fb, problem = terminal_faces(port)
        if problem is not None:
            continue
        on, touching = {}, {}
        for key, face in (("A", fa), ("B", fb)):
            touching[key] = [i for i, (body, _k) in enumerate(bodies)
                             if _face_touches(face, body, tol)]
            on[key] = {group_of[i] for i in touching[key]}
            reached |= on[key]
            if not on[key]:
                out.append(
                    "DC Current Port '{}': terminal {} touches no conductor (PEC, "
                    "or a material that carries current), so the current has "
                    "nowhere to go. Pick a face of the conductor either side "
                    "of the gap.".format(port.Label, key))
        if on["A"] and on["B"] and not (on["A"] & on["B"]):
            out.append(
                "DC Current Port '{}': the conductors at its two terminals do not "
                "touch each other, so the current has no way back from B to A "
                "unless both reach a flux wall. Close the circuit with PEC or "
                "a conductive body.".format(port.Label))
        if (drive or drive_mode(port)) == "voltage":
            pa ={pec_group_of[i] for i in touching["A"] if i in pec_group_of}
            pb = {pec_group_of[i] for i in touching["B"] if i in pec_group_of}
            if pa & pb:
                out.append(
                    "DC Current Port '{}' is driven by voltage, but PEC alone "
                    "joins its two terminals, so its circuit has no "
                    "resistance and I = V/R is infinite; the run will refuse "
                    "it. Drive it by current, or put a resistor (a body set "
                    "to Conductor) in the circuit.".format(port.Label))
    if whole:
        # A conductor no port's circuit reaches carries nothing: statics has
        # no EMF, so a closed sigma loop without a port in it -- or a resistor
        # off on its own -- has no current, whatever links it.
        for i, (body, kind) in enumerate(bodies):
            if kind == "sigma" and group_of.get(i) not in reached:
                out.append(
                    "'{}' conducts but no DC Current Port's circuit runs "
                    "through it, so it carries no current (a static field "
                    "induces none). Put a DC Current Port in its circuit, or "
                    "leave it as it is if that is intended.".format(
                        body.Label))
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
            if prop in ("TerminalA", "TerminalB", "Current", "Voltage",
                        "Drive"):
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
        """Terminals and current of one DC Current Port."""

        def __init__(self, obj, created=False):
            QtWidgets = _qt_widgets()
            self._QtWidgets = QtWidgets
            self.obj = obj
            self.created = created
            # Picks write through live (so the overlay follows them); these
            # are what Cancel restores.
            self._orig = {p: getattr(obj, p, None) for p in _TERMINALS}

            form = QtWidgets.QWidget()
            form.setWindowTitle("Wavesim DC Current Port")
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

            self._drive = QtWidgets.QComboBox()
            self._drive.addItems(DRIVE_CHOICES)
            self._drive.setCurrentText(str(getattr(obj, "Drive",
                                                   DRIVE_CURRENT)))
            layout.addRow("Drive:", self._drive)

            self._current = QtWidgets.QDoubleSpinBox()
            self._current.setRange(-1.0e9, 1.0e9)
            self._current.setDecimals(6)
            self._current.setSuffix(" A")
            self._current.setValue(float(getattr(obj, "Current", 1.0)))
            self._current.valueChanged.connect(self._refresh)
            layout.addRow("Current:", self._current)

            self._voltage = QtWidgets.QDoubleSpinBox()
            self._voltage.setRange(-1.0e9, 1.0e9)
            self._voltage.setDecimals(6)
            self._voltage.setSuffix(" V")
            self._voltage.setValue(float(getattr(obj, "Voltage", 1.0)))
            self._voltage.valueChanged.connect(self._refresh)
            layout.addRow("Voltage:", self._voltage)
            self._layout = layout

            # Re-evaluated whenever the panel opens and the drive changes.
            self._drive_note = QtWidgets.QLabel(TWO_SOLVE_NOTE)
            self._drive_note.setWordWrap(True)
            layout.addRow(self._drive_note)
            self._drive.currentTextChanged.connect(self._sync_drive)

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
                "return path runs through a conductive body rather than PEC.\n"
                "A voltage drive sets the current to I = V/R from that "
                "resistance, so its circuit needs a conductive body; an "
                "all-PEC circuit has R = 0."
            )
            info.setWordWrap(True)
            layout.addRow(info)
            self._sync_drive()

        def _voltage_driven(self):
            return self._drive.currentText() == DRIVE_VOLTAGE

        def _sync_drive(self, *_):
            volt = self._voltage_driven()
            for widget, show in ((self._current, not volt),
                                 (self._voltage, volt)):
                widget.setVisible(show)
                label = self._layout.labelForField(widget)
                if label is not None:
                    label.setVisible(show)
            self._drive_note.setVisible(volt and other_sources(self.obj) > 0)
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
                    self.form, "Wavesim DC Current Port",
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
            if problem is None:
                if self._voltage_driven():
                    if self._voltage.value() == 0.0:
                        problem = "its voltage is 0 V"
                elif self._current.value() == 0.0:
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
                # Judged on what the panel shows, not the stored drive.
                messages = return_path_warnings(
                    sim, [self.obj],
                    drive="voltage" if self._voltage_driven() else "current")
                for message in messages:
                    lines.append("<b>Note:</b> " + message.split(": ", 1)[-1])
            self._status.setText(" ".join(lines))

        def getStandardButtons(self):
            QtWidgets = self._QtWidgets
            buttons = (QtWidgets.QDialogButtonBox.Ok
                       | QtWidgets.QDialogButtonBox.Cancel)
            return int(getattr(buttons, "value", buttons))

        def accept(self):
            from wavesim_workbench import domain as domain_mod

            doc = self.obj.Document
            # Restore the pre-edit picks so the transaction records the whole
            # change for undo (the picks above wrote through live).
            new = {p: getattr(self.obj, p, None) for p in _TERMINALS}
            for p in _TERMINALS:
                setattr(self.obj, p, self._orig[p])
            old_auto = auto_label(self.obj)
            doc.openTransaction("Wavesim: Edit DC Current Port")
            for p in _TERMINALS:
                setattr(self.obj, p, new[p])
            self.obj.Current = float(self._current.value())
            self.obj.Voltage = float(self._voltage.value())
            self.obj.Drive = self._drive.currentText()
            labels_mod.retitle(self.obj, old_auto, auto_label(self.obj))
            doc.commitTransaction()
            doc.recompute()
            domain_mod.notify_domain_inputs_changed(doc)
            Gui.Control.closeDialog()
            return True

        def reject(self):
            doc = self.obj.Document
            if self.created:
                doc.openTransaction("Wavesim: Cancel DC Current Port")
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
        """Add a DC Current Port across a gap (magnetostatic mode)."""

        def GetResources(self):
            return {
                "Pixmap": _ICON,
                "MenuText": "Add DC Current Port",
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
            doc.openTransaction("Wavesim: Add DC Current Port")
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
