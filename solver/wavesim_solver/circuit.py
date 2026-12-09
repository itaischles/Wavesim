"""
External circuits that drive a port.

A port hands its circuit, once, the series resistance it presents and the time
step, then each step a Thevenin voltage; the circuit answers with the current it
pushes into the port. The port turns that current back into fields.

:class:`SpiceCircuit` is that circuit as a user ngspice netlist, co-simulated in
lockstep (:class:`wavesim_solver.spice.SpiceCoupler`). Importing this module
does not import PySpice; the coupler is built on :meth:`SpiceCircuit.connect`.

Multi-port circuits (chaining)
------------------------------
A :class:`ChainCircuit` joins the ports of several simulations. Each port gets
a :class:`ChainTerminal` as its ``circuit=``; the terminal speaks the one-port
protocol above, while the :class:`~wavesim_solver.chain.Chain` gathers every
port's Thevenin voltage, solves the whole circuit once per step and hands each
terminal its current. Port k is, to the circuit, a source ``u_k`` behind
``r_k`` between its two nodes, with ``I_k`` flowing out of the circuit at the
``+`` node and into the structure.

A backend is a :class:`ChainCircuit` subclass that implements
:meth:`~ChainCircuit.connect` and :meth:`~ChainCircuit.advance` and says which
netlist lines it cannot model (:meth:`~ChainCircuit.unsupported`).
:func:`build_chain_circuit` picks one from :data:`CHAIN_BACKENDS`. The built-in
backend is :class:`LinearNetwork` (wires, R, L, C).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


class SpiceCircuit:
    """A user ngspice netlist wired across a port.

    Parameters
    ----------
    netlist : str
        Path to the SPICE netlist. Both ``nodes`` must already exist in it;
        wavesim splices the port's Thevenin companion across them.
    nodes : (str, str)
        Port node names ``(plus, minus)``.
    library_path : str, optional
        Full path to the ngspice shared library (else PySpice's own search).
    sign : float
        +-1 orientation of the branch current (see :class:`SpiceCoupler`).
    uic : bool
        Pass ``uic`` to ngspice's ``.tran`` (skip the DC operating point).
    """

    def __init__(self, *, netlist: str, nodes: Sequence[str],
                 library_path: str | None = None, sign: float = 1.0,
                 uic: bool = False) -> None:
        if len(tuple(nodes)) != 2:
            raise ValueError(f"nodes must be (plus, minus); got {nodes!r}")
        self.netlist = netlist
        self.nodes = (str(nodes[0]), str(nodes[1]))
        self.library_path = library_path
        self.sign = float(sign)
        self.uic = bool(uic)
        self._coupler = None

    def connect(self, resistance: float, dt: float) -> None:
        """Splice the port into the netlist: a source behind *resistance* ohms."""
        from wavesim_solver.spice import SpiceCoupler

        self._coupler = SpiceCoupler(
            netlist=self.netlist, nodes=self.nodes, kappa=2.0 * float(resistance),
            dt=dt, library_path=self.library_path, sign=self.sign, uic=self.uic)
        self._coupler.start()

    def advance(self, v_thevenin: float, dt: float) -> float:
        """Advance the circuit one step; return the current into the port."""
        return self._coupler.advance(v_thevenin, dt)

    def close(self) -> None:
        """Tear down the ngspice instance (also freed on garbage collection)."""
        if self._coupler is not None:
            self._coupler.close()
            self._coupler = None


# --------------------------------------------------------------------------- #
# Multi-port circuits for chained simulations
# --------------------------------------------------------------------------- #

class ChainTerminal:
    """One port's view of a :class:`ChainCircuit` (its ``circuit=``).

    The port calls :meth:`connect` once and :meth:`advance` each step, exactly
    as it would a one-port circuit. The current it gets back was solved
    beforehand by the :class:`~wavesim_solver.chain.Chain`, from the Thevenin
    voltage the chain read off the port. :meth:`advance` checks the port is
    asking with that same voltage, which catches a port stepped outside its
    chain, or another source disturbing the port's edges in between.
    """

    def __init__(self, circuit: "ChainCircuit", index: int) -> None:
        self.circuit = circuit
        self.index = int(index)
        self.resistance: float | None = None
        self.dt: float | None = None
        self._v = 0.0
        self._i = 0.0
        self._ready = False

    def connect(self, resistance: float, dt: float) -> None:
        """Record the port's series resistance and the step (no solve yet)."""
        self.resistance = float(resistance)
        self.dt = float(dt)

    def preset(self, v_thevenin: float, current: float) -> None:
        """Hand the terminal the current solved for *v_thevenin* (chain-side)."""
        self._v = float(v_thevenin)
        self._i = float(current)
        self._ready = True

    def advance(self, v_thevenin: float, dt: float) -> float:
        """Return the presolved current; the port's ``v_thevenin`` must match."""
        if not self._ready:
            raise RuntimeError(
                f"chain terminal {self.index} was stepped without a circuit "
                "solve; a chained port must be stepped by its Chain.")
        v = float(v_thevenin)
        if v != self._v and abs(v - self._v) > 1e-9 * max(abs(v), abs(self._v)):
            raise RuntimeError(
                f"chain terminal {self.index}: the port asks with "
                f"{v!r} V but the circuit was solved for {self._v!r} V. Is "
                "another source writing the same grid edges?")
        self._ready = False
        return self._i

    def close(self) -> None:
        """Nothing to release; the shared circuit is closed by its owner."""


class ChainCircuit:
    """Base class of the circuits that join chained ports.

    Parameters
    ----------
    ports : sequence of (str, str)
        For each port, its ``(plus, minus)`` node names in the circuit. Port k
        is reached through ``terminal(k)``.

    A circuit is solved in **groups**: sets of ports no element connects to
    any other set. A :class:`~wavesim_solver.chain.Chain` solves each group
    at the point of the step where all its ports' Thevenin voltages exist
    (:meth:`advance_group`). A backend that cannot split its circuit leaves
    the default, one group of every port.
    """

    #: Name in :data:`CHAIN_BACKENDS`.
    backend = ""

    def __init__(self, ports: Sequence[Tuple[str, str]]) -> None:
        self.ports: List[Tuple[str, str]] = [
            (str(p).lower(), str(m).lower()) for p, m in ports]
        if not self.ports:
            raise ValueError("a chain circuit needs at least one port.")
        self.terminals = [ChainTerminal(self, k) for k in range(len(self.ports))]
        self.groups: List[List[int]] = [list(range(len(self.ports)))]

    @property
    def n_ports(self) -> int:
        return len(self.ports)

    def terminal(self, k: int) -> ChainTerminal:
        """The ``circuit=`` object for port *k*."""
        return self.terminals[k]

    @classmethod
    def unsupported(cls, netlist) -> list:
        """The lines of *netlist* this backend cannot model (none = usable)."""
        raise NotImplementedError

    def connect(self, resistances: Sequence[float], dt: float) -> None:
        """Build the circuit for the ports' series resistances and the step."""
        raise NotImplementedError

    def advance_group(self, g: int, u: Sequence[float], dt: float) -> np.ndarray:
        """Advance group *g* one step from its ports' Thevenin voltages (in
        the order of ``groups[g]``); return the current into each of them."""
        raise NotImplementedError

    def advance(self, u: Sequence[float], dt: float) -> np.ndarray:
        """Advance every group one step; *u* and the result are per port."""
        u = np.asarray(u, dtype=np.float64)
        if u.shape != (self.n_ports,):
            raise ValueError(
                f"need {self.n_ports} Thevenin voltages, got shape {u.shape}")
        out = np.zeros(self.n_ports)
        for g, ports in enumerate(self.groups):
            out[ports] = self.advance_group(g, u[ports], dt)
        return out

    def node_voltages(self) -> Dict[str, float]:
        """The recorded nodes' voltages after the last solve of their group."""
        return {}

    def close(self) -> None:
        """Release whatever the backend holds."""


class _Block:
    """One connected piece of a :class:`LinearNetwork`: its own MNA system."""

    def __init__(self, ports, nodes, elements):
        self.ports = ports          # port indices, in group order
        self.nodes = nodes          # node names, sorted
        self.elements = elements
        self.ref = "0" if "0" in nodes else nodes[0]
        self.index = {n: i for i, n in enumerate(x for x in nodes
                                                 if x != self.ref)}
        self.lu = None
        self.reactive = []
        self.phi: Dict[str, float] = {}


class LinearNetwork(ChainCircuit):
    """The built-in chain circuit: ideal wires and R, L, C between the ports.

    Solved by modified nodal analysis (MNA): one unknown per node voltage and
    one per port current, one Kirchhoff current-law row per node and one row
    ``φ(plus_k) − φ(minus_k) − r_k·I_k = u_k`` per port. Wires are not
    elements: nodes with the same name are the same node. Inductors and
    capacitors use the trapezoidal companion model, the integrator of
    :mod:`wavesim_solver.lumped`, so each is a conductance plus a history
    current updated every step. Every value in the matrix is fixed for the run,
    so it is LU-factorised once in :meth:`connect`; a step is one
    back-substitution.

    Ports in separate simulations share no ground, so the circuit is usually
    several unconnected pieces. Each piece that holds a port is one group (see
    :class:`ChainCircuit`), solved on its own, with one reference node: ``0``
    if the piece has it, else its first node by name. Node voltages are
    relative to that reference. Elements in a piece with no port are never
    driven and are left out.

    Parameters
    ----------
    netlist : wavesim_solver.netlist.Netlist
        The parsed interconnect. Only wires, R, L and C are allowed.
    ports : sequence of (str, str)
        ``(plus, minus)`` node names of each port.
    record_nodes : sequence of str, optional
        Nodes whose voltage :meth:`node_voltages` reports.
    """

    backend = "linear"

    def __init__(self, netlist, ports: Sequence[Tuple[str, str]],
                 record_nodes: Sequence[str] = ()) -> None:
        from wavesim_solver.netlist import components

        super().__init__(ports)
        problems = list(netlist.problems) + list(self.unsupported(netlist))
        if problems:
            raise ValueError(
                "the netlist cannot be used by the built-in circuit solver:\n  "
                + "\n  ".join(_describe(p) for p in problems))
        self.netlist = netlist
        self.record_nodes = [str(n).lower() for n in record_nodes]
        self._dt: float | None = None
        self._blocks: List[_Block] = []
        for nodes in components(netlist, self.ports):
            members = set(nodes)
            ports_here = [k for k, (p, _m) in enumerate(self.ports)
                          if p in members]
            if not ports_here:
                continue
            elements = [el for el in netlist.elements if el.nodes[0] in members]
            self._blocks.append(_Block(ports_here, nodes, elements))
        self.groups = [b.ports for b in self._blocks]
        known = set(n for b in self._blocks for n in b.nodes)
        unknown = [n for n in self.record_nodes if n not in known]
        if unknown:
            raise ValueError(
                f"record_nodes are not connected to any port: {unknown}")

    @classmethod
    def unsupported(cls, netlist) -> list:
        return list(netlist.unsupported)

    def connect(self, resistances: Sequence[float], dt: float) -> None:
        rs = [float(r) for r in resistances]
        if len(rs) != self.n_ports or not all(r > 0.0 for r in rs):
            raise ValueError(
                f"need one positive resistance per port ({self.n_ports}), "
                f"got {resistances!r}")
        self._dt = float(dt)
        for block in self._blocks:
            self._build(block, rs)

    def _build(self, block: _Block, rs: List[float]) -> None:
        from scipy.linalg import lu_factor

        index = block.index
        n_v = len(index)
        a = np.zeros((n_v + len(block.ports),) * 2)

        def stamp(n1, n2, g):
            i, j = index.get(n1), index.get(n2)
            if i is not None:
                a[i, i] += g
            if j is not None:
                a[j, j] += g
            if i is not None and j is not None:
                a[i, j] -= g
                a[j, i] -= g

        # Reactive elements: node indices, conductance and kind, then the
        # element's last (current, voltage) for the per-step history source.
        block.reactive = []
        for el in block.elements:
            if el.kind == "R":
                g = 1.0 / el.value
            elif el.kind == "L":
                g = self._dt / (2.0 * el.value)
            else:
                g = 2.0 * el.value / self._dt
            stamp(el.nodes[0], el.nodes[1], g)
            if el.kind != "R":
                block.reactive.append(
                    [index.get(el.nodes[0]), index.get(el.nodes[1]), g, el.kind,
                     0.0, 0.0])
        for row_k, k in enumerate(block.ports):
            plus, minus = self.ports[k]
            row = n_v + row_k
            ip, im = index.get(plus), index.get(minus)
            if ip is not None:
                a[row, ip] += 1.0
                a[ip, row] += 1.0       # I_k leaves the circuit at plus
            if im is not None:
                a[row, im] -= 1.0
                a[im, row] -= 1.0       # ... and returns at minus
            a[row, row] = -rs[k]
        block.lu = lu_factor(a)

    def advance_group(self, g: int, u: Sequence[float], dt: float) -> np.ndarray:
        from scipy.linalg import lu_solve

        block = self._blocks[g]
        if block.lu is None:
            raise RuntimeError("LinearNetwork.advance before connect.")
        if dt != self._dt:
            raise ValueError(
                f"the circuit was built for dt={self._dt!r}, stepped with "
                f"dt={dt!r}")
        n_v = len(block.index)
        z = np.zeros(n_v + len(block.ports))
        z[n_v:] = u
        # Each reactive element's companion current source for this step, the
        # element current taken from its first node to its second.
        hist = [(ip + g_ * vp) if kind == "L" else (-g_ * vp - ip)
                for _i, _j, g_, kind, ip, vp in block.reactive]
        for (i, j, _g, _kind, _ip, _vp), h in zip(block.reactive, hist):
            if i is not None:
                z[i] -= h
            if j is not None:
                z[j] += h
        x = lu_solve(block.lu, z)
        for el, h in zip(block.reactive, hist):
            i, j, g_ = el[0], el[1], el[2]
            v = (x[i] if i is not None else 0.0) - (x[j] if j is not None else 0.0)
            el[4] = g_ * v + h
            el[5] = v
        block.phi = {n: (float(x[block.index[n]]) if n in block.index else 0.0)
                     for n in self.record_nodes if n in block.nodes}
        return x[n_v:].copy()

    def node_voltages(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for block in self._blocks:
            out.update(block.phi)
        return out


def _describe(line) -> str:
    """One netlist problem or unsupported line, for an error message."""
    if hasattr(line, "message"):
        return str(line)
    what = ("the {} card".format(line.kind) if line.kind.startswith(".")
            else "element type {}".format(line.kind))
    return "{}:{}: {} is not supported by the built-in circuit solver (wires, " \
        "R, L and C only) ({})".format(line.source, line.line, what,
                                       line.text.strip())


#: Chain circuit backends by name, in the order ``'auto'`` tries them.
CHAIN_BACKENDS = {"linear": LinearNetwork}


def build_chain_circuit(netlist, ports: Sequence[Tuple[str, str]], *,
                        backend: str = "auto",
                        record_nodes: Sequence[str] = ()) -> ChainCircuit:
    """The chain circuit for *netlist* with *ports* (``(plus, minus)`` each).

    ``backend='auto'`` takes the first backend in :data:`CHAIN_BACKENDS` that
    can model every line of the netlist; a name picks that backend.
    """
    if backend != "auto":
        try:
            cls = CHAIN_BACKENDS[backend]
        except KeyError:
            raise ValueError(
                f"unknown circuit backend {backend!r}; available: "
                f"{sorted(CHAIN_BACKENDS)}") from None
        return cls(netlist, ports, record_nodes=record_nodes)
    for cls in CHAIN_BACKENDS.values():
        if not cls.unsupported(netlist):
            return cls(netlist, ports, record_nodes=record_nodes)
    first = next(iter(CHAIN_BACKENDS.values()))
    return first(netlist, ports, record_nodes=record_nodes)
