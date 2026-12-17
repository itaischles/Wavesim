# -*- coding: utf-8 -*-
"""
SPICE-syntax netlists for the circuit that joins chained simulations.

The interconnect of a :class:`~wavesim_solver.chain.Chain` is written as a SPICE
deck, so the same file can be handed to a full SPICE engine. This module reads
a deck into a :class:`Netlist` and does not solve anything. A circuit backend
decides which of the parsed lines it can handle
(:meth:`wavesim_solver.circuit.LinearNetwork.unsupported`).

What is parsed
--------------
* The first line of a top-level deck is its **title** and is ignored, as in
  SPICE. An ``.include``d file has no title line.
* ``*`` comment lines, ``;`` and `` $ `` inline comments, blank lines, and
  ``+`` continuation lines.
* ``R``/``L``/``C`` element lines: ``name node1 node2 value``. Values take the
  SPICE scale suffixes (``f p n u m k meg g t``, plus ``mil``); letters after
  the number and suffix are units and are ignored (``10pF``, ``1kohm``).
* ``.include <file>`` (path relative to the including file, optionally
  quoted), ``.title``, ``.end`` (stops reading).

Every other element letter or dot card is kept as an :class:`Unsupported`
line, so a backend can name it. SPICE is case-insensitive: element and node
names are lowercased.

Two identical copies of this file exist: ``solver/wavesim_solver/netlist.py``
and ``wavesim_workbench/netlist.py`` (FreeCAD checks decks without importing
the solver). ``tools/check_netlist.py`` keeps them byte-identical. Standard
library only.
"""

import os
import re

__all__ = ["Element", "Unsupported", "Problem", "Netlist", "parse_value",
           "parse_netlist", "parse_netlist_file", "components",
           "dangling_nodes"]


# Scale suffixes, longest first so "meg" and "mil" win over "m".
_SUFFIXES = (("meg", 1e6), ("mil", 25.4e-6), ("t", 1e12), ("g", 1e9),
             ("k", 1e3), ("m", 1e-3), ("u", 1e-6), ("\u00b5", 1e-6),
             ("n", 1e-9), ("p", 1e-12), ("f", 1e-15))
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_PASSIVE = {"r": "resistor", "l": "inductor", "c": "capacitor"}
_INCLUDE_DEPTH = 16


class Element(object):
    """One passive element line: ``kind`` is ``'R'``, ``'L'`` or ``'C'``."""

    __slots__ = ("kind", "name", "nodes", "value", "source", "line")

    def __init__(self, kind, name, nodes, value, source, line):
        self.kind = kind
        self.name = name
        self.nodes = tuple(nodes)
        self.value = float(value)
        self.source = source
        self.line = int(line)

    def __repr__(self):
        return "Element({} {} {} {:g})".format(
            self.name, self.nodes[0], self.nodes[1], self.value)


class Unsupported(object):
    """A line the parser recognised but did not model (``kind`` is the element
    letter, upper case, or the dot card such as ``'.tran'``)."""

    __slots__ = ("kind", "text", "source", "line")

    def __init__(self, kind, text, source, line):
        self.kind = kind
        self.text = text
        self.source = source
        self.line = int(line)

    def __repr__(self):
        return "Unsupported({} at {}:{})".format(self.kind, self.source, self.line)


class Problem(object):
    """A line that is wrong whatever the backend (bad value, missing node...)."""

    __slots__ = ("message", "text", "source", "line")

    def __init__(self, message, text, source, line):
        self.message = message
        self.text = text
        self.source = source
        self.line = int(line)

    def __str__(self):
        return "{}:{}: {} ({})".format(self.source, self.line, self.message,
                                       self.text.strip())

    __repr__ = __str__


class Netlist(object):
    """A parsed deck: its elements, the lines it did not model, and errors."""

    def __init__(self, title=""):
        self.title = title
        self.elements = []
        self.unsupported = []
        self.problems = []
        self.includes = []

    def nodes(self):
        """Every node name the modelled elements use, sorted."""
        out = set()
        for el in self.elements:
            out.update(el.nodes)
        return sorted(out)

    def element(self, name):
        """The element called *name* (case-insensitive), or None."""
        name = name.lower()
        for el in self.elements:
            if el.name == name:
                return el
        return None


def parse_value(token):
    """A SPICE number: ``'4.7k'`` -> 4700.0, ``'10pF'`` -> 1e-11.

    Raises ValueError when *token* does not start with a number.
    """
    text = token.strip().lower()
    match = _NUMBER.match(text)
    if match is None:
        raise ValueError("not a number: {!r}".format(token))
    value = float(match.group(0))
    rest = text[match.end():]
    for suffix, scale in _SUFFIXES:
        if rest.startswith(suffix):
            return value * scale
    return value


def _strip_comment(line):
    """Drop ``;`` comments and `` $ `` comments (ngspice's inline forms)."""
    cut = line.find(";")
    if cut >= 0:
        line = line[:cut]
    match = re.search(r"\s\$", line)
    if match is not None:
        line = line[:match.start()]
    return line


def _logical_lines(text):
    """``(line_number, text)`` per logical line, ``+`` continuations joined.

    The number is that of the line the statement starts on.
    """
    out = []
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if stripped.startswith("+") and out:
            start, body = out[-1]
            out[-1] = (start, body + " " + _strip_comment(stripped[1:]))
            continue
        out.append((number, _strip_comment(raw)))
    return out


def _read_file(path):
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def parse_netlist(text, source="<netlist>", base_dir=None, title_line=True,
                  read_file=_read_file):
    """Parse the SPICE deck *text* into a :class:`Netlist`.

    :param source: a name for messages (usually the file path).
    :param base_dir: folder ``.include`` paths are relative to (default: the
        current directory).
    :param title_line: treat the first line as the title (a top-level deck).
    :param read_file: ``read_file(path) -> str``, for tests.
    """
    netlist = Netlist()
    _parse_into(netlist, text, source, base_dir or os.getcwd(), title_line,
                read_file, depth=0, names={})
    return netlist


def parse_netlist_file(path, read_file=_read_file):
    """Parse the deck in the file *path* (its first line is the title)."""
    path = os.path.abspath(path)
    return parse_netlist(read_file(path), source=path,
                         base_dir=os.path.dirname(path), read_file=read_file)


def _parse_into(netlist, text, source, base_dir, title_line, read_file, depth,
                names):
    lines = _logical_lines(text)
    if title_line and lines:
        if depth == 0:
            netlist.title = lines[0][1].strip()
        lines = lines[1:]
    for number, body in lines:
        stripped = body.strip()
        if not stripped or stripped.startswith("*"):
            continue
        tokens = stripped.split()
        head = tokens[0].lower()
        if head.startswith("."):
            if head == ".end":
                return True
            if head == ".title":
                if depth == 0:
                    netlist.title = stripped[len(tokens[0]):].strip()
                continue
            if head in (".include", ".inc"):
                if _include(netlist, stripped, tokens, source, base_dir, number,
                            read_file, depth, names):
                    return True
                continue
            netlist.unsupported.append(Unsupported(head, body, source, number))
            continue
        letter = head[0]
        if letter not in _PASSIVE:
            netlist.unsupported.append(
                Unsupported(letter.upper(), body, source, number))
            continue
        _passive(netlist, letter, tokens, body, source, number, names)
    return False


def _include(netlist, stripped, tokens, source, base_dir, number, read_file,
             depth, names):
    """Parse an ``.include`` line; True when the included file hit ``.end``."""
    target = stripped[len(tokens[0]):].strip().strip("'\"")
    if not target:
        netlist.problems.append(
            Problem(".include needs a file name", stripped, source, number))
        return False
    if depth + 1 > _INCLUDE_DEPTH:
        netlist.problems.append(Problem(
            ".include nested more than {} deep".format(_INCLUDE_DEPTH),
            stripped, source, number))
        return False
    path = target if os.path.isabs(target) else os.path.join(base_dir, target)
    path = os.path.normpath(path)
    try:
        text = read_file(path)
    except (IOError, OSError) as exc:
        netlist.problems.append(Problem(
            "cannot read included file {}: {}".format(path, exc),
            stripped, source, number))
        return False
    netlist.includes.append(path)
    return _parse_into(netlist, text, path, os.path.dirname(path), False,
                       read_file, depth + 1, names)


def _passive(netlist, letter, tokens, body, source, number, names):
    name = tokens[0].lower()
    what = _PASSIVE[letter]
    if len(tokens) < 4:
        netlist.problems.append(Problem(
            "a {} needs two nodes and a value".format(what), body, source,
            number))
        return
    if len(tokens) > 4:
        netlist.problems.append(Problem(
            "a {} takes only two nodes and a value; extra parameters "
            "({}) are not supported".format(what, " ".join(tokens[4:])),
            body, source, number))
        return
    try:
        value = parse_value(tokens[3])
    except ValueError:
        netlist.problems.append(Problem(
            "{!r} is not a value".format(tokens[3]), body, source, number))
        return
    if not value > 0.0:
        netlist.problems.append(Problem(
            "a {} must have a positive value (to join two nodes, give them "
            "the same name)".format(what), body, source, number))
        return
    if name in names:
        netlist.problems.append(Problem(
            "duplicate element name {} (first at {}:{})".format(
                name, *names[name]), body, source, number))
        return
    names[name] = (source, number)
    nodes = (tokens[1].lower(), tokens[2].lower())
    netlist.elements.append(
        Element(letter.upper(), name, nodes, value, source, number))


def components(netlist, branches=()):
    """Connected groups of nodes, as a list of sorted lists.

    *branches* adds extra two-node connections (the chain's ports) to the
    netlist's own elements. Groups come out sorted by their first node.
    """
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for el in netlist.elements:
        union(*el.nodes)
    for a, b in branches:
        union(a.lower(), b.lower())
    groups = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])

def dangling_nodes(netlist, branches=()):
    """Nodes only one element or branch end touches, sorted.

    Such a node connects to nothing else, so whatever ends there is left open.
    *branches* are extra two-node connections, as for :func:`components`.
    """
    count = {}
    ends = [n for el in netlist.elements for n in el.nodes]
    ends += [n.lower() for pair in branches for n in pair]
    for node in ends:
        count[node] = count.get(node, 0) + 1
    return sorted(node for node, n in count.items() if n == 1)
