# -*- coding: utf-8 -*-
"""The chain-interface drive shared by the Lumped Port and the Waveguide Port.

A port whose drive is *Chain interface* is where this simulation joins others
in a chain (:mod:`wavesim_workbench.chain`): run as part of the chain, the
interconnect circuit drives it, solved in lock-step with every member's fields;
run on its own, the port is left open (a lumped port) or matched (a waveguide
port), so the document still simulates by itself.

A chain refers to the port by its **interface name**, which this module stores
(``Interface``; empty means the port's label) and writes into the job entry as
``"drive": "chain", "interface": <name>``. Interface names are unique within a
document (:func:`duplicate_interfaces`).
"""

# Property names the chain drive adds; shown only while that drive is selected.
CHAIN_PROPS = ("Interface",)

# Panel note shared by both ports' chain controls.
NOTE = (
    "A chain interface is where this simulation connects to others: add the "
    "document to a Chain (Wavesim -> New Chain) and wire this interface there. "
    "Run on its own, a lumped port is left open and a waveguide port is a "
    "matched absorber."
)


def ensure_chain_props(obj):
    """Add the chain drive's interface-name property (idempotent)."""
    if not hasattr(obj, "Interface"):
        obj.addProperty(
            "App::PropertyString", "Interface", "Chain",
            "Name a Chain uses for this port. Empty means the port's label. "
            "Unique within the document.",
        )
        obj.Interface = ""


def set_visible(obj, visible):
    """Show (editable) or hide the chain properties in the property editor."""
    for prop in CHAIN_PROPS:
        if hasattr(obj, prop):
            obj.setEditorMode(prop, 0 if visible else 2)


def interface_name(obj):
    """The port's interface name: ``Interface``, or its label when empty."""
    name = str(getattr(obj, "Interface", "") or "").strip()
    return name or str(obj.Label or obj.Name)


def chain_spec(obj):
    """The ``interface`` job field of a chain drive."""
    return {"interface": interface_name(obj)}


def describe(obj):
    """Label fragment naming the drive, e.g. ``chain interface 'in'``."""
    return "chain interface '{}'".format(interface_name(obj))


def duplicate_interfaces(ports):
    """Interface names used by more than one of *ports*, sorted."""
    seen, dup = set(), set()
    for port in ports:
        name = interface_name(port)
        (dup if name in seen else seen).add(name)
    return sorted(dup)


def extend_enumeration(obj, prop, labels):
    """Give the enumeration *prop* every option in *labels*, keeping its value.

    A document saved before an option existed stores the old list.
    """
    try:
        current = list(obj.getEnumerationsOfProperty(prop))
    except Exception:
        return
    if all(label in current for label in labels):
        return
    value = getattr(obj, prop)
    setattr(obj, prop, list(labels))
    setattr(obj, prop, value)


class ChainControls(object):
    """The interface-name widget of a task panel's chain drive.

    *layout* is the ``QFormLayout`` the row is added to.
    """

    def __init__(self, obj, layout, QtWidgets):
        self.name = QtWidgets.QLineEdit(str(getattr(obj, "Interface", "") or ""))
        self.name.setPlaceholderText(str(obj.Label or obj.Name))
        self.name.setToolTip(
            "The name a Chain uses for this port; empty means the port's label.")
        layout.addRow("Interface name:", self.name)

    def write(self, obj):
        """Store the widget value on *obj*."""
        obj.Interface = self.name.text().strip()
