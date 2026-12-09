# -*- coding: utf-8 -*-
"""Chains: several Wavesim simulations run together, joined at their ports.

A **chain document** holds one ``Chain`` object. It lists **members** -- other
``.FCStd`` documents, each with its own Simulation -- and the **circuit** that
joins their *chain interfaces*: Lumped or Waveguide Ports whose drive is
"Chain interface" (:mod:`wavesim_workbench.chain_drive`). Running the chain
voxelises every member into its own job folder and runs them in one solver
process, in lock-step on one shared time step, with the circuit solved every
step (``runner.py --chain``; :class:`wavesim_solver.chain.Chain`).

The circuit
-----------
Every interface has two terminals, ``+`` and ``-``. The **wiring** joins
terminals into named nodes; terminals on one node are connected by an ideal
wire. **Elements** add R, L and C between nodes. Together they are written as a
SPICE netlist (``circuit.cir``): the wiring supplies the node names, the
elements are ordinary SPICE lines. The circuit source can instead be

* the generated netlist plus a user ``.include`` file, whose R/L/C lines use
  the wiring's node names; or
* a user netlist file alone, with each interface's two nodes given by hand.

The built-in solver reads wires, R, L and C (:mod:`wavesim_workbench.netlist`,
a copy of the solver's parser, says which lines it cannot model).

Members' interfaces share no ground: a group of interfaces joined only to one
another is floating, which the built-in solver handles by itself (it gives
each connected piece its own reference node).

Storage
-------
* ``Chain`` -- ``App::DocumentObjectGroupPython``: the circuit (``Wiring``,
  ``Elements``, ``CircuitSource``, ``NetlistFile``, ``PortNodes``), the run
  (``MaxTime``, ``SaveNodes``), a ``Members`` group, and after a run the
  ``Results`` group :func:`wavesim_workbench.results.build_results` builds.
* ``ChainMember`` -- ``App::FeaturePython`` in ``Members``: the member file
  (``File``, plus ``RelativeFile`` against the chain document, so a project
  folder can move) and the interfaces found in it the last time it was read.

``Wiring`` and ``PortNodes`` entries are JSON strings; a terminal is
``[member object Name, interface name, "+" or "-"]``, so renaming a member's
label does not break the wiring.
"""

import json
import os
import re
import shutil

import FreeCAD

from wavesim_workbench.paths import RESOURCES_DIR

_TYPE_PROP = "WavesimType"
_CHAIN_TYPE = "Chain"
_MEMBER_TYPE = "ChainMember"
_MEMBERS_GROUP = "Members"

_ICONS_DIR = os.path.join(RESOURCES_DIR, "icons")
_CHAIN_ICON = os.path.join(_ICONS_DIR, "chain.svg")
_CHAIN_NEW_ICON = os.path.join(_ICONS_DIR, "chain_new.svg")
_MEMBER_ICON = os.path.join(_ICONS_DIR, "chain_member.svg")
_CHAIN_RUN_ICON = os.path.join(_ICONS_DIR, "chain_run.svg")

SOURCE_WIRING = "Generated from wiring"
SOURCE_INCLUDE = "Generated + include file"
SOURCE_FILE = "User netlist file"
SOURCES = [SOURCE_WIRING, SOURCE_INCLUDE, SOURCE_FILE]

PLUS, MINUS = "+", "-"
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
_NODE_SAFE = re.compile(r"[^A-Za-z0-9_]+")
#: The chain job's own files in its folder (members have job.JOB_ARTEFACTS).
CHAIN_ARTEFACTS = ("chain.json", "circuit.cir", "results.npz", "summary.json",
                   "exit.json")


class ChainError(Exception):
    """A chain that cannot be built or run as it stands (message for the user)."""


# --------------------------------------------------------------------------- #
# Document objects
# --------------------------------------------------------------------------- #

def _mark(obj, kind, doc_text):
    if not hasattr(obj, _TYPE_PROP):
        obj.addProperty("App::PropertyString", _TYPE_PROP, "Wavesim", doc_text)
        setattr(obj, _TYPE_PROP, kind)
        obj.setEditorMode(_TYPE_PROP, 1)


class ChainContainer(object):
    """``Proxy`` of the Chain group (see the module docstring)."""

    def __init__(self, obj):
        self.Type = _CHAIN_TYPE
        obj.Proxy = self
        _mark(obj, _CHAIN_TYPE, "Marks this group as a Wavesim chain")
        _ensure_chain_props(obj)

    def onDocumentRestored(self, obj):
        obj.Proxy = self
        self.Type = _CHAIN_TYPE
        _ensure_chain_props(obj)

    def execute(self, obj):
        pass

    def dumps(self):
        return {"Type": _CHAIN_TYPE}

    def loads(self, state):
        self.Type = _CHAIN_TYPE
        return None

    __getstate__ = dumps
    __setstate__ = loads


def _ensure_chain_props(obj):
    props = (
        ("App::PropertyFloat", "MaxTime", "Run",
         "Simulated time of the chain run, in SECONDS. 0 means the longest "
         "of the members' own Max Time.", 0.0),
        ("App::PropertyStringList", "SaveNodes", "Run",
         "Circuit nodes whose voltage the run records.", []),
        ("App::PropertyStringList", "Wiring", "Circuit",
         "The nodes joining interface terminals (JSON; edit in the Chain "
         "panel).", []),
        ("App::PropertyStringList", "Elements", "Circuit",
         "R/L/C lines between nodes, in SPICE syntax (e.g. 'R1 n1 n2 50').",
         []),
        ("App::PropertyFile", "NetlistFile", "Circuit",
         "The include file (Generated + include file) or the whole circuit "
         "(User netlist file).", ""),
        ("App::PropertyStringList", "PortNodes", "Circuit",
         "Each interface's two nodes in a user netlist (JSON; edit in the "
         "Chain panel).", []),
    )
    for kind, name, group, doc_text, default in props:
        if not hasattr(obj, name):
            obj.addProperty(kind, name, group, doc_text)
            setattr(obj, name, default)
    if not hasattr(obj, "CircuitSource"):
        obj.addProperty("App::PropertyEnumeration", "CircuitSource", "Circuit",
                        "Where the circuit comes from.")
        obj.CircuitSource = list(SOURCES)
        obj.CircuitSource = SOURCE_WIRING
    for name in ("Wiring", "PortNodes"):
        obj.setEditorMode(name, 1)


class ChainMemberObject(object):
    """``Proxy`` of a member: one simulation document in the chain."""

    def __init__(self, obj):
        self.Type = _MEMBER_TYPE
        obj.Proxy = self
        _mark(obj, _MEMBER_TYPE, "Marks this object as a Wavesim chain member")
        _ensure_member_props(obj)

    def onDocumentRestored(self, obj):
        obj.Proxy = self
        self.Type = _MEMBER_TYPE
        _ensure_member_props(obj)

    def execute(self, obj):
        pass

    def dumps(self):
        return {"Type": _MEMBER_TYPE}

    def loads(self, state):
        self.Type = _MEMBER_TYPE
        return None

    __getstate__ = dumps
    __setstate__ = loads


def _ensure_member_props(obj):
    props = (
        ("App::PropertyFile", "File", "Member",
         "The member's .FCStd document."),
        ("App::PropertyString", "RelativeFile", "Member",
         "The same file relative to the chain document (used first, so a "
         "project folder can move)."),
        ("App::PropertyStringList", "Interfaces", "Member",
         "The member's chain interfaces when it was last read "
         "(name and port kind)."),
        ("App::PropertyString", "Status", "Member",
         "What reading the member last found."),
    )
    for kind, name, group, doc_text in props:
        if not hasattr(obj, name):
            obj.addProperty(kind, name, group, doc_text)
    for name in ("RelativeFile", "Interfaces", "Status"):
        obj.setEditorMode(name, 1)


def is_chain(obj):
    return getattr(obj, _TYPE_PROP, None) == _CHAIN_TYPE


def is_member(obj):
    return getattr(obj, _TYPE_PROP, None) == _MEMBER_TYPE


def find_chain(doc):
    """The Chain object of *doc*, or ``None``."""
    if doc is None:
        return None
    for obj in doc.Objects:
        if is_chain(obj):
            return obj
    return None


def members_group(chain):
    for child in chain.Group:
        if child.Name.startswith(_MEMBERS_GROUP) or child.Label == _MEMBERS_GROUP:
            return child
    return None


def members(chain):
    """The chain's member objects, in tree order."""
    grp = members_group(chain)
    return [o for o in (grp.Group if grp else []) if is_member(o)]


def create_chain(doc, label="Chain"):
    """Add a Chain (with its Members group) to *doc* and return it."""
    chain = doc.addObject("App::DocumentObjectGroupPython", "Chain")
    ChainContainer(chain)
    chain.Label = label
    grp = doc.addObject("App::DocumentObjectGroup", _MEMBERS_GROUP)
    chain.addObject(grp)
    if FreeCAD.GuiUp:
        ChainViewProvider(chain.ViewObject)
    return chain


# --------------------------------------------------------------------------- #
# Members: files and their interfaces
# --------------------------------------------------------------------------- #

def member_path(member):
    """The member's file: ``RelativeFile`` against the chain document when
    that exists, else ``File``."""
    rel = str(getattr(member, "RelativeFile", "") or "")
    chain_file = str(getattr(member.Document, "FileName", "") or "")
    if rel and chain_file:
        candidate = os.path.normpath(os.path.join(os.path.dirname(chain_file),
                                                  rel))
        if os.path.isfile(candidate):
            return candidate
    return str(getattr(member, "File", "") or "")


def sync_relative_paths(chain):
    """Store each member's file relative to the chain document (if saved)."""
    chain_file = str(getattr(chain.Document, "FileName", "") or "")
    if not chain_file:
        return
    for member in members(chain):
        path = str(member.File or "")
        if not path:
            continue
        try:
            member.RelativeFile = os.path.relpath(path, os.path.dirname(chain_file))
        except ValueError:          # another drive on Windows
            member.RelativeFile = ""


def open_member(member):
    """``(document, opened_here)`` for the member's file.

    A document FreeCAD already has open is used as is; otherwise the file is
    opened hidden. Raises :class:`ChainError` when the file is missing.
    """
    path = member_path(member)
    if not path or not os.path.isfile(path):
        raise ChainError("Member '{}': file not found ({}).".format(
            member.Label, path or "unset"))
    want = os.path.normcase(os.path.abspath(path))
    for doc in FreeCAD.listDocuments().values():
        name = str(getattr(doc, "FileName", "") or "")
        if name and os.path.normcase(os.path.abspath(name)) == want:
            return doc, False
    try:
        doc = FreeCAD.openDocument(path, True)
    except TypeError:
        doc = FreeCAD.openDocument(path)
    return doc, True


def _close(doc, opened_here):
    if opened_here:
        try:
            FreeCAD.closeDocument(doc.Name)
        except Exception:
            pass


def document_interfaces(doc):
    """``[(interface name, 'lumped' | 'waveguide')]`` of *doc*'s chain ports."""
    from wavesim_workbench import chain_drive
    from wavesim_workbench import commands
    from wavesim_workbench import lumped_port as lumped_mod
    from wavesim_workbench import waveguide_port as waveguide_mod

    sim = commands.active_simulation(doc)
    if sim is None:
        return []
    out = [(chain_drive.interface_name(p), "lumped")
           for p in lumped_mod.find_lumped_ports(sim)
           if lumped_mod.drive_mode(p) == "chain"]
    out += [(chain_drive.interface_name(p), "waveguide")
            for p in waveguide_mod.find_waveguide_ports(sim)
            if waveguide_mod.excitation_mode(p) == waveguide_mod.MODE_CHAIN]
    return out


def scan_member(member):
    """Read the member's interfaces into ``Interfaces``/``Status``.

    Returns ``{"interfaces": [(name, kind)], "error": str or None,
    "mesh": mesh info or None}``.
    """
    from wavesim_workbench import api_simulation
    from wavesim_workbench import commands

    result = {"interfaces": [], "error": None, "mesh": None}
    try:
        doc, opened = open_member(member)
    except ChainError as exc:
        result["error"] = str(exc)
    else:
        try:
            sim = commands.active_simulation(doc)
            if sim is None:
                result["error"] = "has no Wavesim simulation"
            elif commands.is_static(sim):
                result["error"] = ("is a static simulation; only full-wave "
                                   "simulations can be chained")
            else:
                result["interfaces"] = document_interfaces(doc)
                try:
                    result["mesh"] = api_simulation.mesh_info(sim)
                except Exception as exc:
                    result["error"] = "mesh not ready ({})".format(exc)
        finally:
            _close(doc, opened)
    member.Interfaces = ["{} ({})".format(n, k) for n, k in result["interfaces"]]
    member.Status = result["error"] or "{} interface(s)".format(
        len(result["interfaces"]))
    return result


def member_interfaces(member):
    """``[(name, kind)]`` from the member's last scan."""
    out = []
    for text in member.Interfaces or []:
        name, _sep, kind = str(text).rpartition(" (")
        out.append((name, kind.rstrip(")")))
    return out


def add_member(chain, path, label=None):
    """Add the document *path* as a member and read its interfaces."""
    path = os.path.abspath(path)
    for member in members(chain):
        if os.path.normcase(member_path(member)) == os.path.normcase(path):
            raise ChainError("{} is already a member ('{}').".format(
                path, member.Label))
    doc = chain.Document
    member = doc.addObject("App::FeaturePython", _MEMBER_TYPE)
    ChainMemberObject(member)
    member.Label = label or os.path.splitext(os.path.basename(path))[0]
    member.File = path
    members_group(chain).addObject(member)
    if FreeCAD.GuiUp:
        ChainMemberViewProvider(member.ViewObject)
    sync_relative_paths(chain)
    scan_member(member)
    return member


def remove_member(chain, member):
    """Remove *member* and every wiring/port-node entry naming it."""
    name = member.Name
    chain.Wiring = [json.dumps(n) for n in
                    ({"node": n["node"],
                      "terminals": [t for t in n["terminals"] if t[0] != name]}
                     for n in wiring(chain)) if n["terminals"]]
    chain.PortNodes = [json.dumps(p) for p in port_node_overrides(chain)
                       if p["member"] != name]
    chain.Document.removeObject(name)


# --------------------------------------------------------------------------- #
# Terminals, wiring, elements
# --------------------------------------------------------------------------- #

def terminals(chain):
    """Every interface of every member: ``[(member, interface, kind)]``."""
    return [(m, name, kind) for m in members(chain)
            for name, kind in member_interfaces(m)]


def terminal_label(chain, term):
    """``'Member.interface+'`` for a ``[member Name, interface, sign]``."""
    member = chain.Document.getObject(term[0])
    label = member.Label if member is not None else term[0]
    return "{}.{}{}".format(label, term[1], term[2])


def wiring(chain):
    """The chain's nodes: ``[{"node": name, "terminals": [[M, I, s], ...]}]``."""
    out = []
    for text in chain.Wiring or []:
        try:
            entry = json.loads(text)
        except ValueError:
            continue
        out.append({"node": str(entry["node"]),
                    "terminals": [list(t) for t in entry.get("terminals", [])]})
    return out


def _store_wiring(chain, nodes):
    chain.Wiring = [json.dumps(n) for n in nodes if n["terminals"]]


def node_of(chain, term):
    """The node a terminal is on, or ``None``."""
    for node in wiring(chain):
        if list(term) in node["terminals"]:
            return node["node"]
    return None


def _new_node_name(nodes, base="n"):
    used = {n["node"] for n in nodes}
    k = 1
    while "{}{}".format(base, k) in used:
        k += 1
    return "{}{}".format(base, k)


def join(chain, a, b, node=None):
    """Put terminals *a* and *b* on one node (merging their nodes if both
    already had one). Returns the node name."""
    nodes = wiring(chain)
    a, b = list(a), list(b)
    na = next((n for n in nodes if a in n["terminals"]), None)
    nb = next((n for n in nodes if b in n["terminals"]), None)
    if na is None and nb is None:
        target = {"node": node or _new_node_name(nodes), "terminals": [a, b]}
        nodes.append(target)
    elif na is not None and nb is None:
        na["terminals"].append(b)
        target = na
    elif na is None:
        nb["terminals"].append(a)
        target = nb
    elif na is nb:
        target = na
    else:
        na["terminals"].extend(nb["terminals"])
        nodes.remove(nb)
        target = na
    if node:
        target["node"] = node
    _store_wiring(chain, nodes)
    return target["node"]


def connect(chain, member_a, interface_a, member_b, interface_b, swap=False):
    """Join two interfaces ``+`` to ``+`` and ``-`` to ``-`` (crossed with
    *swap*). Returns the two node names."""
    plus = join(chain, [member_a.Name, interface_a, PLUS],
                [member_b.Name, interface_b, MINUS if swap else PLUS])
    minus = join(chain, [member_a.Name, interface_a, MINUS],
                 [member_b.Name, interface_b, PLUS if swap else MINUS])
    return plus, minus


def detach(chain, term):
    """Take a terminal off its node."""
    nodes = wiring(chain)
    for node in nodes:
        if list(term) in node["terminals"]:
            node["terminals"].remove(list(term))
    _store_wiring(chain, nodes)


def rename_node(chain, old, new):
    """Rename a node, in the wiring and in the elements."""
    new = _NODE_SAFE.sub("_", new.strip())
    if not new:
        raise ChainError("A node needs a name.")
    nodes = wiring(chain)
    if any(n["node"] == new for n in nodes) and new != old:
        raise ChainError("Node '{}' already exists.".format(new))
    for n in nodes:
        if n["node"] == old:
            n["node"] = new
    _store_wiring(chain, nodes)
    pattern = re.compile(r"(?i)(?<=\s){}(?=\s)".format(re.escape(old)))
    chain.Elements = [pattern.sub(new, " {} ".format(line)).strip()
                      for line in chain.Elements or []]
    return new


def add_element(chain, line):
    """Append an element line after checking it parses as R, L or C."""
    from wavesim_workbench import netlist as net_mod

    parsed = net_mod.parse_netlist("* element\n" + line)
    if parsed.problems:
        raise ChainError(str(parsed.problems[0]))
    if parsed.unsupported or not parsed.elements:
        raise ChainError("'{}' is not an R, L or C line.".format(line.strip()))
    names = {e.name for e in net_mod.parse_netlist(
        "* elements\n" + "\n".join(chain.Elements or [])).elements}
    if parsed.elements[0].name in names:
        raise ChainError("An element named {} already exists.".format(
            parsed.elements[0].name.upper()))
    chain.Elements = list(chain.Elements or []) + [line.strip()]


def port_node_overrides(chain):
    """User-netlist node pairs: ``[{"member","interface","plus","minus"}]``."""
    out = []
    for text in chain.PortNodes or []:
        try:
            out.append(json.loads(text))
        except ValueError:
            continue
    return out


def set_port_nodes(chain, member, interface, plus, minus):
    """Set an interface's two nodes in a user netlist."""
    entries = [p for p in port_node_overrides(chain)
               if not (p["member"] == member.Name
                       and p["interface"] == interface)]
    entries.append({"member": member.Name, "interface": interface,
                    "plus": str(plus).strip(), "minus": str(minus).strip()})
    chain.PortNodes = [json.dumps(p) for p in entries]


def _open_node(member, interface, sign):
    return _NODE_SAFE.sub("_", "open_{}_{}_{}".format(
        member.Label, interface, "p" if sign == PLUS else "n"))


def port_nodes(chain):
    """Each interface's netlist nodes: ``[(member, interface, plus, minus)]``.

    With a generated circuit a terminal on no node gets a node of its own
    (``open_...``), which leaves it open; :func:`validate` reports it.
    """
    out = []
    if chain.CircuitSource == SOURCE_FILE:
        given = {(p["member"], p["interface"]): p
                 for p in port_node_overrides(chain)}
        for member, name, _kind in terminals(chain):
            p = given.get((member.Name, name), {})
            out.append((member, name,
                        p.get("plus") or _open_node(member, name, PLUS),
                        p.get("minus") or _open_node(member, name, MINUS)))
        return out
    for member, name, _kind in terminals(chain):
        plus = node_of(chain, [member.Name, name, PLUS])
        minus = node_of(chain, [member.Name, name, MINUS])
        out.append((member, name, plus or _open_node(member, name, PLUS),
                    minus or _open_node(member, name, MINUS)))
    return out


# --------------------------------------------------------------------------- #
# The netlist
# --------------------------------------------------------------------------- #

def netlist_text(chain, include_name=None):
    """The chain's circuit as a SPICE deck.

    *include_name* replaces the include file's path in ``.include`` (the
    exported job copies the file next to ``circuit.cir``).
    """
    source = chain.CircuitSource
    if source == SOURCE_FILE:
        path = str(chain.NetlistFile or "")
        if not path or not os.path.isfile(path):
            raise ChainError("The circuit is a user netlist file, but none is "
                             "set (or it is missing): {}".format(path or "unset"))
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read()
    lines = ["* Wavesim chain '{}'".format(chain.Label),
             "* Interfaces (member.interface: + node, - node):"]
    for member, name, plus, minus in port_nodes(chain):
        lines.append("*   {}.{}: {} {}".format(member.Label, name, plus, minus))
    lines += [str(line) for line in chain.Elements or []]
    if source == SOURCE_INCLUDE:
        path = str(chain.NetlistFile or "")
        if not path:
            raise ChainError("The circuit includes a user file, but none is set.")
        lines.append(".include '{}'".format(include_name or path))
    lines.append(".end")
    return "\n".join(lines) + "\n"


def template_text(chain):
    """A starting netlist naming every interface's two nodes, for a user file."""
    lines = ["* Wavesim chain '{}' -- circuit template".format(chain.Label),
             "* Each interface is a two-terminal port between its two nodes.",
             "* Use wires (shared node names), R, L and C."]
    for member, name, plus, minus in port_nodes(chain):
        lines.append("* {}.{}: + {}  - {}".format(member.Label, name, plus,
                                                  minus))
    lines.append(".end")
    return "\n".join(lines) + "\n"


def parsed_netlist(chain):
    """The chain's circuit through the workbench copy of the solver's parser."""
    from wavesim_workbench import netlist as net_mod

    if chain.CircuitSource == SOURCE_FILE:
        path = str(chain.NetlistFile or "")
        if not path or not os.path.isfile(path):
            raise ChainError("The user netlist file is not set or missing.")
        return net_mod.parse_netlist_file(path)
    text = netlist_text(chain)
    base = os.path.dirname(str(chain.NetlistFile or "")) or None
    return net_mod.parse_netlist(text, source="circuit.cir", base_dir=base)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def validate(chain, rescan=True):
    """Check the chain before running; nothing is voxelised or written.

    Returns ``{"ok", "errors", "warnings", "members": [...], "total_cells",
    "dt_s", "steps", "memory_MB", "runtime_s"}``. Members are re-read first
    (``rescan``), so the interfaces are the files' current ones.
    """
    from wavesim_workbench import api_simulation
    from wavesim_workbench import netlist as net_mod

    errors, warnings, rows = [], [], []
    mems = members(chain)
    if len(mems) < 1:
        errors.append("The chain has no members. Add the simulation "
                      "documents to join.")
    labels = [m.Label for m in mems]
    for label in sorted({l for l in labels if labels.count(l) > 1}):
        errors.append("Two members are labelled '{}'; rename one.".format(label))

    total, dts, times = 0, [], []
    for member in mems:
        info = scan_member(member) if rescan else {
            "interfaces": member_interfaces(member), "error": None,
            "mesh": None}
        row = {"member": member.Label, "file": member_path(member),
               "interfaces": [n for n, _k in info["interfaces"]]}
        if info["error"]:
            errors.append("Member '{}' {}.".format(member.Label, info["error"]))
        names = [n for n, _k in info["interfaces"]]
        for dup in sorted({n for n in names if names.count(n) > 1}):
            errors.append("Member '{}' has two interfaces named '{}'.".format(
                member.Label, dup))
        if not info["error"] and not names:
            warnings.append("Member '{}' has no chain interfaces; it runs "
                            "alongside but nothing connects to it.".format(
                                member.Label))
        mesh = info["mesh"]
        if mesh:
            row.update(cells=mesh["total_cells"], dt_s=mesh["dt_s"],
                       max_time_s=mesh["max_time_s"])
            total += int(mesh["total_cells"])
            if mesh["dt_s"]:
                dts.append(float(mesh["dt_s"]))
            times.append(float(mesh["max_time_s"]))
        rows.append(row)

    known = {(m.Name, n) for m, n, _k in terminals(chain)}
    if chain.CircuitSource == SOURCE_FILE:
        given = {(p["member"], p["interface"]) for p in
                 port_node_overrides(chain) if p.get("plus") and p.get("minus")}
        for member, name, _kind in terminals(chain):
            if (member.Name, name) not in given:
                errors.append(
                    "Interface {}.{} has no nodes in the user netlist; give "
                    "its + and - node names.".format(member.Label, name))
    else:
        for node in wiring(chain):
            for term in node["terminals"]:
                if (term[0], term[1]) not in known:
                    warnings.append(
                        "Node '{}' lists {}, which no member has now; it is "
                        "ignored.".format(node["node"],
                                          terminal_label(chain, term)))
        for member, name, _kind in terminals(chain):
            for sign in (PLUS, MINUS):
                if node_of(chain, [member.Name, name, sign]) is None:
                    errors.append("Terminal {}.{}{} is not wired.".format(
                        member.Label, name, sign))

    try:
        net = parsed_netlist(chain)
    except ChainError as exc:
        errors.append(str(exc))
        net = None
    if net is not None:
        for problem in net.problems:
            errors.append("Circuit: {}".format(problem))
        for line in net.unsupported:
            errors.append(
                "Circuit: {}:{}: '{}' needs the SPICE backend, which is not "
                "available yet (the built-in solver reads wires, R, L and "
                "C).".format(os.path.basename(line.source), line.line,
                             line.text.strip()))
        branches = [(p, m) for _mm, _n, p, m in port_nodes(chain)]
        dangling = set(net_mod.dangling_nodes(net, branches))
        for member, name, plus, minus in port_nodes(chain):
            for node, sign in ((plus, PLUS), (minus, MINUS)):
                if node.lower() in dangling and not node.startswith("open_"):
                    warnings.append(
                        "{}.{}{} is on node '{}', which nothing else "
                        "reaches: the interface is open there.".format(
                            member.Label, name, sign, node))
        save = [str(n).lower() for n in chain.SaveNodes or []]
        reachable = {n for group in net_mod.components(net, branches)
                     for n in group}
        for node in save:
            if node not in reachable:
                errors.append("Saved node '{}' is not in the circuit.".format(
                    node))

    dt = min(dts) if dts else None
    max_time = float(chain.MaxTime or 0.0) or (max(times) if times else 0.0)
    steps = int(max_time / dt) + 1 if dt else None
    per_cell = api_simulation._BYTES_PER_CELL_FDTD
    estimate = {"total_cells": total, "dt_s": dt, "steps": steps,
                "max_time_s": max_time,
                "memory_MB": round(total * per_cell / 1e6, 1)}
    estimate["runtime_s"] = (round(total * steps
                                   / api_simulation._DEFAULT_THROUGHPUT, 1)
                             if steps else None)
    if dts and max(dts) > 1.5 * min(dts):
        warnings.append(
            "The members' time steps differ by {:.1f}x: all run at the "
            "smallest, so the coarsest member takes that many more steps than "
            "it would alone.".format(max(dts) / min(dts)))
    out = {"ok": not errors, "errors": errors, "warnings": warnings,
           "members": rows}
    out.update(estimate)
    return out


# --------------------------------------------------------------------------- #
# Export and results
# --------------------------------------------------------------------------- #

def member_folder_names(chain):
    """``{member Name: folder name}``, unique and filesystem-safe."""
    out, used = {}, set()
    for member in members(chain):
        base = _UNSAFE.sub("_", member.Label).strip("._") or member.Name
        name, k = base, 2
        while name.lower() in used:
            name = "{}_{}".format(base, k)
            k += 1
        used.add(name.lower())
        out[member.Name] = name
    return out


def chain_workdir(chain):
    """The chain document's run folder (``<results>/<document>/chain``)."""
    from wavesim_workbench import job as job_mod
    return job_mod.workdir_for(chain.Document, prefix="chain")


def existing_artefacts(workdir):
    """Chain files a new run would overwrite in *workdir*."""
    return [name for name in CHAIN_ARTEFACTS
            if os.path.isfile(os.path.join(workdir, name))]


def _clear(workdir, folders):
    from wavesim_workbench import job as job_mod

    os.makedirs(workdir, exist_ok=True)
    for name in CHAIN_ARTEFACTS:
        path = os.path.join(workdir, name)
        if os.path.isfile(path):
            os.remove(path)
    for folder in folders:
        path = os.path.join(workdir, folder)
        if os.path.isdir(path):
            for name in job_mod.JOB_ARTEFACTS:
                target = os.path.join(path, name)
                if os.path.isfile(target):
                    os.remove(target)
            for name in job_mod.JOB_ARTEFACT_DIRS:
                shutil.rmtree(os.path.join(path, name), ignore_errors=True)


def export_job(chain, workdir=None, progress=None):
    """Voxelise every member and write the chain job into *workdir*.

    Writes ``chain.json``, ``circuit.cir`` (and a copy of an include file) and
    one ``job.json`` + ``materials.npz`` folder per member. *progress* is
    ``progress(member_index, member_count, label, done, total)``; returning
    True cancels (``voxelize.VoxelizationCancelled``). Raises
    :class:`ChainError` for a chain that cannot run.
    Returns ``(workdir, chain.json dict)``.
    """
    from wavesim_workbench import commands
    from wavesim_workbench import job as job_mod
    from wavesim_workbench import voxelize as vox_mod

    report = validate(chain)
    if not report["ok"]:
        raise ChainError("The chain cannot run:\n  " + "\n  ".join(
            report["errors"]))
    sync_relative_paths(chain)
    workdir = os.path.abspath(workdir or chain_workdir(chain))
    folders = member_folder_names(chain)
    _clear(workdir, folders.values())

    mems = members(chain)
    for index, member in enumerate(mems):
        doc, opened = open_member(member)
        try:
            sim = commands.active_simulation(doc)
            doc.recompute()

            def vox_progress(done, total, _i=index, _m=member):
                if progress is not None:
                    return progress(_i, len(mems), _m.Label, done, total)
                return False

            spec, arrays = vox_mod.build_job_from_document(
                doc, progress=vox_progress)
            if spec is None:
                raise ChainError("Member '{}' has nothing to simulate (no "
                                 "material assigned).".format(member.Label))
            folder = os.path.join(workdir, folders[member.Name])
            os.makedirs(folder, exist_ok=True)
            job_mod.write_job(folder, spec)
            if arrays is not None:
                vox_mod.write_materials(folder, arrays)
            if sim is None:
                raise ChainError("Member '{}' lost its simulation.".format(
                    member.Label))
        finally:
            _close(doc, opened)

    include = None
    if chain.CircuitSource == SOURCE_INCLUDE:
        src = str(chain.NetlistFile or "")
        include = os.path.basename(src)
        shutil.copyfile(src, os.path.join(workdir, include))
    with open(os.path.join(workdir, "circuit.cir"), "w", encoding="utf-8") as fh:
        fh.write(netlist_text(chain, include_name=include))

    spec = {
        "chain_version": 1,
        "netlist": "circuit.cir",
        "members": [{"name": folders[m.Name], "workdir": folders[m.Name]}
                    for m in mems],
        "ports": [{"member": folders[m.Name], "interface": name,
                   "plus": plus, "minus": minus}
                  for m, name, plus, minus in port_nodes(chain)],
        "circuit_backend": "auto",
        "save_nodes": [str(n) for n in chain.SaveNodes or []],
    }
    if float(chain.MaxTime or 0.0) > 0.0:
        spec["max_time"] = float(chain.MaxTime)
    with open(os.path.join(workdir, "chain.json"), "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)
    return workdir, spec


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def load_results(chain, workdir=None, members_too=True):
    """Build the chain's Results group from a finished chain run, and each
    member's in its own document when that document is open.

    Returns ``{"chain": Results group or None, "members": {label: group}}``.
    """
    from wavesim_workbench import commands
    from wavesim_workbench import results as results_mod

    workdir = os.path.abspath(workdir or chain_workdir(chain))
    summary = _read_json(os.path.join(workdir, "summary.json"))
    if summary is None:
        raise ChainError("No summary.json in {}: the chain has not run "
                         "there.".format(workdir))
    if not summary.get("ok", False):
        raise ChainError("The chain run failed: {}".format(summary.get("error")))
    out = {"chain": results_mod.build_results(chain.Document, chain, workdir,
                                              summary),
           "members": {}}
    if not members_too:
        return out
    folders = member_folder_names(chain)
    open_docs = {os.path.normcase(os.path.abspath(str(d.FileName))): d
                 for d in FreeCAD.listDocuments().values() if d.FileName}
    for member in members(chain):
        doc = open_docs.get(os.path.normcase(os.path.abspath(
            member_path(member) or ".")))
        folder = os.path.join(workdir, folders[member.Name])
        msum = _read_json(os.path.join(folder, "summary.json"))
        sim = commands.active_simulation(doc) if doc is not None else None
        if sim is None or msum is None:
            continue
        out["members"][member.Label] = results_mod.build_results(
            doc, sim, folder, msum)
    return out


def member_results_dir(chain, member, workdir=None):
    """Where *member*'s results of the last chain run are."""
    workdir = os.path.abspath(workdir or chain_workdir(chain))
    return os.path.join(workdir, member_folder_names(chain)[member.Name])


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #

try:
    import FreeCADGui as Gui

    _GUI_AVAILABLE = hasattr(Gui, "addCommand")
except Exception:
    _GUI_AVAILABLE = False


class ChainViewProvider(object):
    def __init__(self, vobj):
        vobj.Proxy = self

    def attach(self, vobj):
        self.Object = vobj.Object

    def getIcon(self):
        return _CHAIN_ICON

    def doubleClicked(self, vobj):
        open_panel(vobj.Object)
        return True

    def setEdit(self, vobj, mode=0):
        open_panel(vobj.Object)
        return True

    def dumps(self):
        return None

    def loads(self, state):
        return None

    __getstate__ = dumps
    __setstate__ = loads


class ChainMemberViewProvider(object):
    def __init__(self, vobj):
        vobj.Proxy = self

    def attach(self, vobj):
        self.Object = vobj.Object

    def getIcon(self):
        return _MEMBER_ICON

    def doubleClicked(self, vobj):
        path = member_path(vobj.Object)
        if not path or not os.path.isfile(path):
            return True
        want = os.path.normcase(os.path.abspath(path))
        for doc in FreeCAD.listDocuments().values():
            if doc.FileName and os.path.normcase(
                    os.path.abspath(doc.FileName)) == want:
                break
        else:
            doc = FreeCAD.openDocument(path)
        FreeCAD.setActiveDocument(doc.Name)
        return True

    def dumps(self):
        return None

    def loads(self, state):
        return None

    __getstate__ = dumps
    __setstate__ = loads


def open_panel(chain):
    """Show the Chain task panel for *chain* (GUI only)."""
    if not _GUI_AVAILABLE:
        return
    from wavesim_workbench import chain_panel
    Gui.Control.closeDialog()
    Gui.Control.showDialog(chain_panel.TaskChainPanel(chain))


if _GUI_AVAILABLE:
    try:
        from wavesim_workbench import chain_panel as _chain_panel  # noqa: F401  (registers commands)
    except Exception as _exc:  # console mode without Qt
        FreeCAD.Console.PrintWarning(
            "Wavesim: chain commands not registered ({}: {})\n".format(
                type(_exc).__name__, _exc))
