"""
chain.py — several simulations stepped in lock-step through a shared circuit.

A :class:`Chain` joins the ports of two or more
:class:`~wavesim_solver.simulation.Simulation` objects with one
:class:`~wavesim_solver.circuit.ChainCircuit`. Each chained port (a
:class:`~wavesim_solver.sources.LineSource` or a
:class:`~wavesim_solver.sources.WaveguidePort`) takes one of the circuit's
terminals as its ``circuit=``; everything else in each simulation is unchanged.

Every step::

    advance_fields() on every member         (H, boundaries, E, PEC)
    u_k = thevenin_voltage() of every port   (all known at this point)
    I = circuit.advance(u, dt)               (one solve for the whole circuit)
    finish_step() on every member            (sources, monitors, counter)

Seen from the circuit, a port is a source ``u_k`` behind ``r_k``. A lumped
port's ``u = (Vⁿ + V*)/2`` needs this step's E update and its current is
injected in ``finish_step``. A waveguide port's ``u = 2b`` comes from the step
just recorded, and its current drives the sheet at the next ``apply``. That is
the timing either port has with a one-port circuit, so lumped and waveguide
ports mix freely in one circuit, with no added delay.

All members run on one step: the smallest of their own ``dt``, set before the
first step (:meth:`Simulation.set_dt`). A member's monitors keep counting in
steps, so a caller that sized ``every_N_steps`` or a run length for the
member's own ``dt`` rescales them by ``dt_requested[i] / dt``.

Example
-------
    net = ws.parse_netlist("* wire\\n")          # no elements: ports A, B joined
    circuit = ws.LinearNetwork(net, ports=[("a", "0"), ("a", "0")])
    pa = ws.LineSource(p0=..., p1=..., circuit=circuit.terminal(0))
    pb = ws.WaveguidePort(mode, circuit=circuit.terminal(1))
    chain = ws.Chain([ws.Simulation(grid_a, sources=[pa]),
                      ws.Simulation(grid_b, boundaries=[pb])], circuit)
    chain.run(2000)
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence

from wavesim_solver.circuit import ChainCircuit, ChainTerminal
from wavesim_solver.simulation import Simulation
from wavesim_solver.sources import LineSource, WaveguidePort

__all__ = ["Chain"]


class Chain:
    """Lock-step run of several simulations joined by a circuit.

    Parameters
    ----------
    members : sequence of Simulation
        The simulations, none of them stepped yet. Every terminal of
        *circuit* must be the ``circuit=`` of exactly one ``LineSource``
        (in ``sources``) or ``WaveguidePort`` (in ``boundaries``) among them.
    circuit : ChainCircuit
        The circuit joining the ports, e.g. a
        :class:`~wavesim_solver.circuit.LinearNetwork`.

    Attributes
    ----------
    dt : float
        The shared step.
    dt_requested : list of float
        Each member's own step before it was shortened to ``dt``.
    node_times, node_values
        Time stamps and per-node voltages of the circuit's recorded nodes.
    """

    def __init__(self, members: Sequence[Simulation],
                 circuit: ChainCircuit) -> None:
        self.members: List[Simulation] = list(members)
        self.circuit = circuit
        if not self.members:
            raise ValueError("a Chain needs at least one simulation.")
        for n, sim in enumerate(self.members):
            if sim.grid.time_step != 0:
                raise ValueError(
                    f"member {n} has already been stepped "
                    f"(time_step={sim.grid.time_step}).")

        self._ports = self._find_ports()

        # One shared step: the smallest stable one. Done before the ports
        # compile, because κ and the waveguide sheet are built from dt.
        self.dt_requested = [float(sim.grid.dt) for sim in self.members]
        self.dt = min(self.dt_requested)
        for sim in self.members:
            sim.set_dt(self.dt)

        # A chained lumped port reads its Thevenin voltage before any source
        # of its simulation injects, so it has to inject first too.
        for sim in self.members:
            chained = [s for s in sim.sources if _terminal_of(s, circuit)]
            others = [s for s in sim.sources if not _terminal_of(s, circuit)]
            sim.sources = chained + others

        for sim, port in self._ports:
            port.prepare(sim.grid)
        circuit.connect([t.resistance for t in circuit.terminals], self.dt)
        # A waveguide port asks for its current in apply(), before the chain's
        # first solve; it starts from the zero record, as it would alone.
        for term, (sim, port) in zip(circuit.terminals, self._ports):
            if isinstance(port, WaveguidePort):
                term.preset(port.thevenin_voltage(sim.grid), 0.0)

        self.node_times: List[float] = []
        self.node_values: Dict[str, List[float]] = {}

    def _find_ports(self):
        """``[(simulation, port)]`` in terminal order."""
        found: Dict[int, tuple] = {}
        for sim in self.members:
            for obj in list(sim.sources) + list(sim.boundaries):
                term = _terminal_of(obj, self.circuit)
                if term is None:
                    continue
                if not isinstance(obj, (LineSource, WaveguidePort)):
                    raise TypeError(
                        f"chain terminal {term.index} is attached to a "
                        f"{type(obj).__name__}; only LineSource and "
                        "WaveguidePort can be chained.")
                if term.index in found:
                    raise ValueError(
                        f"chain terminal {term.index} is attached to more "
                        "than one port.")
                found[term.index] = (sim, obj)
        missing = [k for k in range(self.circuit.n_ports) if k not in found]
        if missing:
            raise ValueError(
                f"chain terminals {missing} are not attached to any port of "
                "the member simulations.")
        return [found[k] for k in range(self.circuit.n_ports)]

    @property
    def ports(self):
        """``[(simulation, port)]``, one per circuit terminal, in order."""
        return list(self._ports)

    @property
    def time_step(self) -> int:
        """Steps taken so far (the same in every member)."""
        return self.members[0].grid.time_step

    def step(self) -> None:
        """Advance every member, and the circuit, by one step."""
        t = self.time_step * self.dt
        for sim in self.members:
            sim.advance_fields()
        u = [port.thevenin_voltage(sim.grid) for sim, port in self._ports]
        currents = self.circuit.advance(u, self.dt)
        for term, v, i in zip(self.circuit.terminals, u, currents):
            term.preset(v, float(i))
        for sim in self.members:
            sim.finish_step()
        nodes = self.circuit.node_voltages()
        if nodes:
            self.node_times.append(t)
            for name, v in nodes.items():
                self.node_values.setdefault(name, []).append(v)

    def run(self, n_steps: int,
            callback: Callable[["Chain", int], None] | None = None) -> None:
        """Run ``n_steps`` steps; ``callback(chain, n)`` after each."""
        for n in range(int(n_steps)):
            self.step()
            if callback is not None:
                callback(self, n)

    def close(self) -> None:
        """Release the circuit (and anything its backend holds)."""
        self.circuit.close()


def _terminal_of(obj, circuit: ChainCircuit) -> ChainTerminal | None:
    """*obj*'s chain terminal if it belongs to *circuit*, else None."""
    term = getattr(obj, "circuit", None)
    if isinstance(term, ChainTerminal) and term.circuit is circuit:
        return term
    return None
