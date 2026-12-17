"""
chain.py — several simulations stepped in lock-step through a shared circuit.

A :class:`Chain` joins the ports of two or more
:class:`~wavesim_solver.simulation.Simulation` objects with one
:class:`~wavesim_solver.circuit.ChainCircuit`. Each chained port (a
:class:`~wavesim_solver.sources.LineSource` or a
:class:`~wavesim_solver.sources.WaveguidePort`) takes one of the circuit's
terminals as its ``circuit=``; everything else in each simulation is unchanged.

Seen from the circuit, a port is a source ``u_k`` behind ``r_k``, and each
port is solved in the same step as its fields, exactly as with a one-port
circuit. The two families need their current at different points of a step:

* a lumped port's ``u = (Vⁿ + V*)/2`` needs its grid's E update, and its
  current is injected afterwards, with the sources;
* a waveguide port's ``u`` needs its grid's H update, and its current sets the
  sheet the E update then consumes.

So every step runs the H update of every member, then the rest of each
member's step (:meth:`Simulation.advance_E`) in an order where each circuit
group is solved as soon as all its ports' ``u`` exist and before any of its
waveguide ports' sheets is needed::

    advance_H() on every member
    for each member, in dependency order:
        solve the groups whose waveguide sheets this member runs next
        advance_E() on the member
    solve the remaining groups (lumped ports only)
    finish_step() on every member              (sources, monitors, counter)

A group joining waveguide ports in one member to lumped ports in another needs
the lumped member's E update first. If the groups ask for a circular order --
at its simplest, one member holding a lumped and a waveguide port of the same
group -- the chain is refused.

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
    order : list of int
        The order the members run their E updates in.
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
        self._schedule()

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

        for m, port in self._ports:
            port.prepare(self.members[m].grid)
        circuit.connect([t.resistance for t in circuit.terminals], self.dt)

        self.node_times: List[float] = []
        self.node_values: Dict[str, List[float]] = {}

    def _find_ports(self):
        """``[(member index, port)]`` in terminal order."""
        found: Dict[int, tuple] = {}
        for m, sim in enumerate(self.members):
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
                found[term.index] = (m, obj)
        missing = [k for k in range(self.circuit.n_ports) if k not in found]
        if missing:
            raise ValueError(
                f"chain terminals {missing} are not attached to any port of "
                "the member simulations.")
        return [found[k] for k in range(self.circuit.n_ports)]

    def _schedule(self) -> None:
        """Order the members' E updates and place each group's solve.

        A group with waveguide ports is solved just before the first of their
        members runs its E update, and after every member holding one of its
        lumped ports has. Groups of lumped ports only are solved last.
        """
        n = len(self.members)
        after = {m: set() for m in range(n)}      # m runs E after these
        wave_members = []
        for ports in self.circuit.groups:
            wave = {self._ports[k][0] for k in ports
                    if isinstance(self._ports[k][1], WaveguidePort)}
            lumped = {self._ports[k][0] for k in ports
                      if not isinstance(self._ports[k][1], WaveguidePort)}
            both = wave & lumped
            if both:
                raise ValueError(
                    f"member {min(both)} holds a waveguide port and a lumped "
                    f"port of the same circuit group (ports "
                    f"{sorted(ports)}); a waveguide port's current is needed "
                    "before that member's E update and a lumped port's "
                    "voltage only after it, so the group cannot be solved.")
            for w in wave:
                after[w] |= lumped
            wave_members.append(wave)

        order: List[int] = []
        done: set = set()
        while len(order) < n:
            ready = [m for m in range(n) if m not in done and after[m] <= done]
            if not ready:
                raise ValueError(
                    "the circuit joins waveguide and lumped ports in a "
                    "circular order: some member's waveguide ports wait for "
                    "lumped ports whose members wait for it in turn.")
            order.append(ready[0])
            done.add(ready[0])
        self.order = order

        position = {m: i for i, m in enumerate(order)}
        self._before: Dict[int, List[int]] = {m: [] for m in range(n)}
        self._last: List[int] = []
        for g, wave in enumerate(wave_members):
            if wave:
                self._before[min(wave, key=position.get)].append(g)
            else:
                self._last.append(g)

    @property
    def ports(self):
        """``[(simulation, port)]``, one per circuit terminal, in order."""
        return [(self.members[m], port) for m, port in self._ports]

    @property
    def time_step(self) -> int:
        """Steps taken so far (the same in every member)."""
        return self.members[0].grid.time_step

    def _solve(self, g: int) -> None:
        ports = self.circuit.groups[g]
        u = [self._ports[k][1].thevenin_voltage(self.members[self._ports[k][0]].grid)
             for k in ports]
        currents = self.circuit.advance_group(g, u, self.dt)
        for k, v, i in zip(ports, u, currents):
            self.circuit.terminals[k].preset(v, float(i))

    def step(self) -> None:
        """Advance every member, and the circuit, by one step."""
        t = self.time_step * self.dt
        for sim in self.members:
            sim.advance_H()
        for m in self.order:
            for g in self._before[m]:
                self._solve(g)
            self.members[m].advance_E()
        for g in self._last:
            self._solve(g)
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
