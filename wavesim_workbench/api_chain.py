# -*- coding: utf-8 -*-
"""Scripting API: chains -- several simulations run together, joined at ports.

A chain lives in its own document and lists **members** (other ``.FCStd``
documents, each with a Simulation). Their **chain interfaces** -- Lumped or
Waveguide Ports added with ``drive="chain"`` / ``drive_mode="chain"`` -- are
joined by a circuit of ideal wires and R/L/C elements. See
:mod:`wavesim_workbench.chain` for the model.

Typical script::

    chain = new_chain()
    add_chain_member(chain, file="C:/proj/filter.FCStd")
    add_chain_member(chain, file="C:/proj/feed.FCStd")
    connect_interfaces(chain, a="filter.in", b="feed.out")
    add_chain_element(chain, line="R1 n1 0 1k")
    report = validate_chain(chain)
    export_chain_job(chain, workdir="C:/runs/chain")   # then runner.py --chain
    load_chain_results(chain, workdir="C:/runs/chain")

Interfaces are named ``"<member label>.<interface>"``; a terminal adds ``+``
or ``-``.
"""

import os

import FreeCAD

from wavesim_workbench import api_common as c
from wavesim_workbench.api_common import ApiError, api_function

__all__ = ["new_chain", "add_chain_member", "remove_chain_member",
           "connect_interfaces", "add_chain_element", "set_chain_circuit",
           "chain_netlist", "list_chain", "validate_chain", "export_chain_job",
           "load_chain_results"]


def _chain(chain=None):
    """Resolve *chain*: the Chain object, its document (or name), or None for
    the active document."""
    from wavesim_workbench import chain as chain_mod

    if chain is not None and not isinstance(chain, str) \
            and chain_mod.is_chain(chain):
        return chain
    doc = c.get_doc(chain if chain is None or isinstance(chain, str)
                    or hasattr(chain, "Objects") else chain.Document)
    found = chain_mod.find_chain(doc)
    if found is None:
        raise ApiError("Document {!r} has no chain. Create one with new_chain "
                       "first.".format(doc.Label))
    return found


def _member(chain, ref):
    from wavesim_workbench import chain as chain_mod

    for member in chain_mod.members(chain):
        if ref in (member, member.Name, member.Label):
            return member
    raise ApiError("No member {!r} in the chain. Members: {}".format(
        ref, ", ".join(m.Label for m in chain_mod.members(chain)) or "none"))


def _interface(chain, ref):
    """``(member, interface name)`` for ``"<member label>.<interface>"``."""
    from wavesim_workbench import chain as chain_mod

    text = str(ref or "")
    for member in chain_mod.members(chain):
        prefix = member.Label + "."
        if text.startswith(prefix):
            name = text[len(prefix):]
            if name in [n for n, _k in chain_mod.member_interfaces(member)]:
                return member, name
            raise ApiError("Member {!r} has no chain interface {!r}. It has: "
                           "{}".format(member.Label, name, ", ".join(
                               n for n, _k in chain_mod.member_interfaces(
                                   member)) or "none"))
    raise ApiError("{!r} is not '<member>.<interface>' for a member of this "
                   "chain.".format(text))


def _guard(func, *args, **kwargs):
    from wavesim_workbench import chain as chain_mod

    try:
        return func(*args, **kwargs)
    except chain_mod.ChainError as exc:
        raise ApiError(str(exc))


@api_function("chain")
def new_chain(doc=None, label="Chain"):
    """Create a chain and return it.

    :param doc: the document to hold it; ``None`` (default) makes a new
        document for it. A chain document holds no Simulation of its own.
    :returns: the Chain object.
    """
    from wavesim_workbench import chain as chain_mod
    from wavesim_workbench import commands

    if doc is None:
        doc = FreeCAD.newDocument("Chain")
    else:
        doc = c.get_doc(doc)
    if chain_mod.find_chain(doc) is not None:
        raise ApiError("Document {!r} already has a chain.".format(doc.Label))
    if commands.active_simulation(doc) is not None:
        raise ApiError("Document {!r} holds a Simulation; a chain needs a "
                       "document of its own.".format(doc.Label))
    with c.transaction(doc, "Wavesim: New Chain"):
        chain = chain_mod.create_chain(doc, label)
    doc.recompute()
    return chain


@api_function("chain")
def add_chain_member(chain=None, *, file, label=None):
    """Add a simulation document to the chain and read its interfaces.

    :param file: path to the member's ``.FCStd`` (it is opened hidden while
        being read, unless already open).
    :param label: member name (default: the file name).
    :returns: ``{"member": label, "interfaces": [[name, kind], ...],
        "status": text}``.
    """
    from wavesim_workbench import chain as chain_mod

    chain = _chain(chain)
    if not file or not os.path.isfile(str(file)):
        raise ApiError("No file at {!r}.".format(file))
    with c.transaction(chain.Document, "Wavesim: Add Chain Member"):
        member = _guard(chain_mod.add_member, chain, str(file), label)
    return {"member": member.Label,
            "interfaces": [list(i) for i in chain_mod.member_interfaces(member)],
            "status": member.Status}


@api_function("chain")
def remove_chain_member(chain=None, *, member):
    """Remove a member (and every wire to its interfaces)."""
    from wavesim_workbench import chain as chain_mod

    chain = _chain(chain)
    target = _member(chain, member)
    with c.transaction(chain.Document, "Wavesim: Remove Chain Member"):
        chain_mod.remove_member(chain, target)
    return {"removed": member}


@api_function("chain")
def connect_interfaces(chain=None, *, a, b, swap=False):
    """Wire interface *a* to interface *b*: ``+`` to ``+`` and ``-`` to
    ``-`` (crossed with *swap*).

    :param a: ``"<member>.<interface>"``.
    :param b: the same for the other side.
    :returns: ``{"plus_node", "minus_node"}`` -- the nodes now holding the
        joined terminals (connecting a third interface to either joins it too).
    """
    from wavesim_workbench import chain as chain_mod

    chain = _chain(chain)
    (ma, ia), (mb, ib) = _interface(chain, a), _interface(chain, b)
    if (ma, ia) == (mb, ib):
        raise ApiError("An interface cannot be connected to itself.")
    with c.transaction(chain.Document, "Wavesim: Connect Interfaces"):
        plus, minus = chain_mod.connect(chain, ma, ia, mb, ib, bool(swap))
    return {"plus_node": plus, "minus_node": minus}


@api_function("chain")
def add_chain_element(chain=None, *, line):
    """Add an R, L or C between two nodes, as a SPICE line.

    :param line: e.g. ``"R1 n1 0 50"``, ``"L2 n1 n3 2n"``, ``"C1 n3 0 1p"``.
        Nodes are the wiring's node names (see ``list_chain``) or new ones.
    """
    from wavesim_workbench import chain as chain_mod

    chain = _chain(chain)
    with c.transaction(chain.Document, "Wavesim: Add Chain Element"):
        _guard(chain_mod.add_element, chain, str(line))
    return {"elements": list(chain.Elements)}


@api_function("chain")
def set_chain_circuit(chain=None, *, source=None, file=None, port_nodes=None,
                      max_time=None, save_nodes=None, elements=None):
    """Configure the circuit and the run. ``None`` leaves a value as is.

    :param source: ``"wiring"`` (the netlist generated from the wiring and
        elements), ``"include"`` (that, plus ``.include`` of *file*) or
        ``"file"`` (*file* is the whole circuit; give *port_nodes*).
    :param file: the include file or user netlist.
    :param port_nodes: user netlist: ``{"<member>.<interface>": [plus, minus]}``.
    :param max_time: simulated time, seconds or a string with units; 0 = the
        longest member's own Max Time.
    :param save_nodes: node names whose voltage the run records.
    :param elements: replace every element line.
    """
    from wavesim_workbench import chain as chain_mod

    chain = _chain(chain)
    choices = {"wiring": chain_mod.SOURCE_WIRING,
               "include": chain_mod.SOURCE_INCLUDE,
               "file": chain_mod.SOURCE_FILE}
    with c.transaction(chain.Document, "Wavesim: Chain Circuit"):
        if source is not None:
            key = str(source).strip().lower()
            chain.CircuitSource = choices.get(key) or c.enum_choice(
                source, chain_mod.SOURCES, "source")
        if file is not None:
            chain.NetlistFile = os.path.abspath(str(file)) if file else ""
        if port_nodes is not None:
            for ref, nodes in dict(port_nodes).items():
                member, name = _interface(chain, ref)
                if len(nodes) != 2:
                    raise ApiError("port_nodes[{!r}] must be [plus, minus]."
                                   .format(ref))
                chain_mod.set_port_nodes(chain, member, name, nodes[0],
                                         nodes[1])
        if max_time is not None:
            chain.MaxTime = c.quantity_value(max_time, "time", "s",
                                             "max_time")
        if save_nodes is not None:
            chain.SaveNodes = [str(n) for n in save_nodes]
        if elements is not None:
            chain.Elements = []
            for line in elements:
                _guard(chain_mod.add_element, chain, str(line))
    return list_chain(chain)


@api_function("chain")
def chain_netlist(chain=None):
    """The chain's circuit as the run will see it (SPICE text)."""
    from wavesim_workbench import chain as chain_mod

    return _guard(chain_mod.netlist_text, _chain(chain))


@api_function("chain")
def list_chain(chain=None):
    """Everything about the chain: members, interfaces, wiring, circuit, run.

    :returns: ``{"label", "members": [{"label", "file", "interfaces",
        "status"}], "nodes": {node: [terminal, ...]}, "elements",
        "circuit_source", "netlist_file", "port_nodes": {interface: [plus,
        minus]}, "max_time_s", "save_nodes"}``.
    """
    from wavesim_workbench import chain as chain_mod

    chain = _chain(chain)
    return {
        "label": chain.Label,
        "members": [{"label": m.Label, "file": chain_mod.member_path(m),
                     "interfaces": [list(i) for i in
                                    chain_mod.member_interfaces(m)],
                     "status": str(m.Status or "")}
                    for m in chain_mod.members(chain)],
        "nodes": {n["node"]: [chain_mod.terminal_label(chain, t)
                              for t in n["terminals"]]
                  for n in chain_mod.wiring(chain)},
        "elements": list(chain.Elements or []),
        "circuit_source": str(chain.CircuitSource),
        "netlist_file": str(chain.NetlistFile or ""),
        "port_nodes": {"{}.{}".format(m.Label, name): [plus, minus]
                       for m, name, plus, minus in chain_mod.port_nodes(chain)},
        "max_time_s": float(chain.MaxTime or 0.0),
        "save_nodes": list(chain.SaveNodes or []),
    }


@api_function("chain")
def validate_chain(chain=None):
    """Check the chain before running (members are re-read; nothing is
    voxelised).

    :returns: ``{"ok", "errors", "warnings", "members": [{"member", "file",
        "interfaces", "cells", "dt_s", "max_time_s"}], "total_cells", "dt_s",
        "steps", "max_time_s", "memory_MB", "runtime_s"}`` -- the run uses the
        smallest member ``dt``; the runtime is a rough estimate.
    """
    from wavesim_workbench import chain as chain_mod

    chain = _chain(chain)
    with c.transaction(chain.Document, "Wavesim: Validate Chain"):
        return chain_mod.validate(chain)


@api_function("run")
def export_chain_job(chain=None, *, workdir=None, progress=None):
    """Voxelise every member and write the chain job.

    Run it with ``<solver-python> solver/runner.py --chain <workdir>``.

    :param workdir: output folder (default: the chain document's results
        folder, ``<results>/<document>/chain``).
    :returns: ``{"workdir", "chain_json", "members": [folder, ...],
        "ports": [...], "warnings"}``.
    """
    from wavesim_workbench import chain as chain_mod

    chain = _chain(chain)

    def report(index, count, label, done, total):
        if progress is not None:
            progress(done, total)
        return False

    with c.capture_warnings() as warnings:
        workdir, spec = _guard(chain_mod.export_job, chain,
                               os.path.abspath(workdir) if workdir else None,
                               report)
    return {"workdir": workdir,
            "chain_json": os.path.join(workdir, "chain.json"),
            "members": [m["workdir"] for m in spec["members"]],
            "ports": spec["ports"],
            "warnings": [w for w in warnings if w]}


@api_function("run")
def load_chain_results(chain=None, *, workdir=None):
    """Load a finished chain run: the interfaces' V/I (and saved nodes) into
    the chain's Results group, and each member's results into its own
    document when that document is open.

    :returns: ``{"results_group", "members": [label, ...]}``.
    """
    from wavesim_workbench import chain as chain_mod

    chain = _chain(chain)
    loaded = _guard(chain_mod.load_results, chain,
                    os.path.abspath(workdir) if workdir else None)
    group = loaded["chain"]
    return {"results_group": group.Label if group is not None else None,
            "members": sorted(loaded["members"])}
