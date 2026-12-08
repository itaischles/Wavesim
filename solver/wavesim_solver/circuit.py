"""
External circuits that drive a port.

A port hands its circuit, once, the series resistance it presents and the time
step, then each step a Thevenin voltage; the circuit answers with the current it
pushes into the port. The port turns that current back into fields.

:class:`SpiceCircuit` is that circuit as a user ngspice netlist, co-simulated in
lockstep (:class:`wavesim_solver.spice.SpiceCoupler`). Importing this module
does not import PySpice; the coupler is built on :meth:`SpiceCircuit.connect`.
"""

from __future__ import annotations

from typing import Sequence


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
