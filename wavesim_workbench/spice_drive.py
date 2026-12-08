# -*- coding: utf-8 -*-
"""The SPICE drive shared by the Lumped Port and the Waveguide Port.

Either port can be driven by a user-authored ngspice netlist instead of an
analytic source: each FDTD step the port hands ngspice its Thevenin equivalent
(a voltage behind the port's discrete self-coupling) and reads the resulting
branch current back, so the circuit and the fields advance together (the
solver's :class:`wavesim_solver.circuit.SpiceCircuit`, see :mod:`wavesim_solver.spice`).

This module holds what both ports need for that drive: the netlist/node
properties, their job-spec fields, and the netlist picker row of the task
panels. The two nodes must already exist in the netlist; wavesim splices its own
port companion across them (the user places no port component). One netlist
drives one port -- several ports run independent ngspice instances, not a shared
multi-port circuit.
"""

import os


# Property names the SPICE drive adds; shown only while that drive is selected.
SPICE_PROPS = ("Netlist", "NodePlus", "NodeMinus",
               "UseInitialConditions", "InvertPortCurrent")

# Panel note shared by both ports' SPICE controls.
NOTE = (
    "The two nodes must already exist in the netlist; wavesim splices its own "
    "port companion across them (add no port component). A DC path to ground "
    "node '0' is required. One netlist drives one port; several ports run "
    "independent ngspice instances. The ngspice library path is set in "
    "Wavesim -> Settings."
)


def ensure_spice_props(obj):
    """Add the netlist/node/advanced properties of the SPICE drive (idempotent)."""
    if not hasattr(obj, "Netlist"):
        obj.addProperty(
            "App::PropertyFile", "Netlist", "SPICE",
            "Path to the ngspice netlist file this port couples to. The two "
            "port nodes below must already exist in it; wavesim splices its own "
            "port companion across them (place no port component yourself).",
        )
    if not hasattr(obj, "NodePlus"):
        obj.addProperty(
            "App::PropertyString", "NodePlus", "SPICE",
            "Netlist node wired to the port '+' terminal. Must already exist in "
            "the netlist.",
        )
        obj.NodePlus = "port1p"
    if not hasattr(obj, "NodeMinus"):
        obj.addProperty(
            "App::PropertyString", "NodeMinus", "SPICE",
            "Netlist node wired to the port '-' terminal. A DC path to ground "
            "node '0' is required (simplest: use '0' here).",
        )
        obj.NodeMinus = "0"
    if not hasattr(obj, "UseInitialConditions"):
        obj.addProperty(
            "App::PropertyBool", "UseInitialConditions", "SPICE Advanced",
            "Skip ngspice's DC operating-point solve and start the transient "
            "from the netlist's initial conditions (SPICE '.tran ... uic'). "
            "Leave off unless your netlist sets nonzero initial conditions -- "
            "the fields start at zero, so the DC operating point is correct.",
        )
        obj.UseInitialConditions = False
    if not hasattr(obj, "InvertPortCurrent"):
        obj.addProperty(
            "App::PropertyBool", "InvertPortCurrent", "SPICE Advanced",
            "Flip the sign of the port branch current if it couples with the "
            "wrong polarity (maps to the solver's sign=-1). The default is "
            "correct for standard node ordering.",
        )
        obj.InvertPortCurrent = False


def set_visible(obj, visible):
    """Show (editable) or hide the SPICE properties in the property editor."""
    for prop in SPICE_PROPS:
        if hasattr(obj, prop):
            obj.setEditorMode(prop, 0 if visible else 2)


def spice_spec(obj):
    """The ``netlist``/``nodes``/``sign``/``uic`` job fields of a SPICE drive."""
    netlist = str(getattr(obj, "Netlist", "") or "")
    return {
        "netlist": os.path.abspath(netlist) if netlist else "",
        "nodes": [str(getattr(obj, "NodePlus", "port1p")),
                  str(getattr(obj, "NodeMinus", "0"))],
        "sign": -1.0 if bool(getattr(obj, "InvertPortCurrent", False)) else 1.0,
        "uic": bool(getattr(obj, "UseInitialConditions", False)),
    }


def netlist_name(obj):
    """Short netlist file name for labels, or a placeholder when unset."""
    netlist = str(getattr(obj, "Netlist", "") or "")
    return os.path.basename(netlist) if netlist else "no netlist"


def describe(obj):
    """Label fragment naming the drive, e.g. ``diode.cir, port1p/0``."""
    return "{}, {}/{}".format(
        netlist_name(obj),
        getattr(obj, "NodePlus", "port1p"), getattr(obj, "NodeMinus", "0"))


class SpiceControls(object):
    """The netlist path + node widgets of a task panel's SPICE drive.

    *layout* is the ``QFormLayout`` the three rows are added to; *parent* owns
    the file dialog.
    """

    def __init__(self, obj, layout, QtWidgets, parent):
        self.netlist = QtWidgets.QLineEdit(str(getattr(obj, "Netlist", "")))
        self.node_plus = QtWidgets.QLineEdit(
            str(getattr(obj, "NodePlus", "port1p")))
        self.node_minus = QtWidgets.QLineEdit(
            str(getattr(obj, "NodeMinus", "0")))

        row = QtWidgets.QWidget()
        hbox = QtWidgets.QHBoxLayout(row)
        hbox.setContentsMargins(0, 0, 0, 0)
        hbox.addWidget(self.netlist)
        browse = QtWidgets.QPushButton("Browse...")

        def _pick():
            start = self.netlist.text() or os.path.expanduser("~")
            chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
                parent, "Select the SPICE netlist", os.path.dirname(start),
                "SPICE netlist (*.net *.cir *.sp *.spice *.txt);;All files (*)",
            )
            if chosen:
                self.netlist.setText(chosen)

        browse.clicked.connect(_pick)
        hbox.addWidget(browse)

        layout.addRow("Netlist:", row)
        layout.addRow("Node + :", self.node_plus)
        layout.addRow("Node - :", self.node_minus)

    def write(self, obj):
        """Store the widget values on *obj*."""
        obj.Netlist = self.netlist.text().strip()
        obj.NodePlus = self.node_plus.text().strip() or "port1p"
        obj.NodeMinus = self.node_minus.text().strip() or "0"
