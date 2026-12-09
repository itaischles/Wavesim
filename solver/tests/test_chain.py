"""Chained simulations: the built-in circuit and the lock-step Chain.

What the tests lock in:

* **The circuit algebra.** :class:`~wavesim_solver.circuit.LinearNetwork`
  solves ports joined by wires and R/L/C exactly as circuit theory says, and
  its inductors and capacitors are the same trapezoidal companions as
  :class:`~wavesim_solver.lumped.LumpedNetwork`, step for step.
* **A one-member chain is the one-port drive.** A resistor or inductor netlist
  across a chained port injects exactly what the port's built-in load (lumped)
  or a one-port circuit (waveguide) does, so the chain adds no delay.
* **Mixed families keep that timing.** A waveguide port and a lumped port in
  one circuit, the lumped member coupled through 1 TΩ, reproduce the waveguide
  port's one-port answer.
* **Split coax.** A coax cut in two and rejoined by a wire between two
  waveguide ports carries the pulse through as the whole line does, and a cut
  between two impedances reflects ``(Z_B − Z_A)/(Z_B + Z_A)``.
* **Lossless coupling.** Two closed cavities joined through lumped ports
  exchange energy without creating any.
* **One shared dt.** Members with different CFL steps run at the smallest.
"""
import dataclasses

import numpy as np
import pytest

import wavesim_solver as ws
from wavesim_solver.lumped import LumpedNetwork
from wavesim_solver.mode_solver import solve_tem_modes

BACKEND = 'numba'


def _net(text):
    return ws.parse_netlist("* test circuit\n" + text)


def _solve(text, ports, rs, u, dt=1e-12):
    circ = ws.LinearNetwork(_net(text), ports)
    circ.connect(rs, dt)
    return circ.advance(u, dt)


# --------------------------------------------------------------------------- #
# Circuit algebra
# --------------------------------------------------------------------------- #

def test_two_ports_on_a_wire():
    i = _solve("", [("a", "0"), ("a", "0")], [10.0, 30.0], [1.0, 3.0])
    assert i[0] == pytest.approx((3.0 - 1.0) / 40.0, rel=1e-12)
    assert i[1] == pytest.approx(-i[0], rel=1e-12)


def test_three_ports_on_one_node():
    rs, u = np.array([10.0, 20.0, 40.0]), np.array([1.0, -2.0, 0.5])
    i = _solve("", [("n", "g")] * 3, rs, u)
    phi = np.sum(u / rs) / np.sum(1.0 / rs)
    assert np.allclose(i, (phi - u) / rs, rtol=1e-12)
    assert abs(i.sum()) < 1e-15


def test_polarity_swap():
    i = _solve("", [("p", "m"), ("m", "p")], [10.0, 30.0], [1.0, 3.0])
    assert i[0] == pytest.approx(-(1.0 + 3.0) / 40.0, rel=1e-12)
    assert i[1] == pytest.approx(i[0], rel=1e-12)


def test_series_resistor_between_ports_and_separate_grounds():
    # The two ports share no node: the resistor and the return wire join them.
    i = _solve("R1 a b 60\n", [("a", "ga"), ("b", "ga")], [10.0, 30.0],
               [1.0, 3.0])
    assert i[0] == pytest.approx((3.0 - 1.0) / 100.0, rel=1e-12)


def test_shorted_and_open_ports():
    # Port 0 is shorted by a wire (both nodes the same); port 1 is open.
    i = _solve("", [("s", "s"), ("x", "y")], [10.0, 30.0], [2.0, 3.0])
    assert i[0] == pytest.approx(-0.2, rel=1e-12)
    assert i[1] == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("topology, deck", [
    ("series", "R1 p a 30\nL1 a b 2n\nC1 b m 0.5p\n"),
    ("parallel", "R1 p m 30\nL1 p m 2n\nC1 p m 0.5p\n"),
])
def test_reactive_elements_match_lumped_network(topology, deck):
    """Driven step by step, the network's L and C follow LumpedNetwork's
    trapezoidal companions exactly, in series and in parallel."""
    dt, r = 1e-12, 7.0
    ref = LumpedNetwork(resistance=30.0, inductance=2e-9, capacitance=0.5e-12,
                        topology=topology)
    circ = ws.LinearNetwork(_net(deck), [("p", "m")])
    circ.connect([r], dt)
    for n in range(400):
        u = np.sin(2e10 * n * dt) + 0.3 * np.cos(7e10 * n * dt)
        z, vh = ref.companion(dt)
        i_ref = (vh - u) / (z + r)
        ref.update(dt, i_ref, u + r * i_ref)
        i = circ.advance([u], dt)[0]
        assert i == pytest.approx(i_ref, rel=1e-9, abs=1e-15)


def test_record_nodes():
    circ = ws.LinearNetwork(_net("R1 a mid 10\nR2 mid 0 10\n"), [("a", "0")],
                            record_nodes=["MID"])
    circ.connect([1e-9], 1e-12)
    circ.advance([2.0], 1e-12)
    assert circ.node_voltages()["mid"] == pytest.approx(1.0, rel=1e-6)


def test_unsupported_lines_are_refused_by_line():
    with pytest.raises(ValueError, match=r"element type V"):
        ws.build_chain_circuit(_net("V1 a 0 1\n"), [("a", "0")])
    with pytest.raises(ValueError, match=r"positive value"):
        ws.build_chain_circuit(_net("R1 a 0 0\n"), [("a", "0")])
    assert isinstance(ws.build_chain_circuit(_net("R1 a 0 5\n"), [("a", "0")]),
                      ws.LinearNetwork)
    with pytest.raises(ValueError, match="unknown circuit backend"):
        ws.build_chain_circuit(_net(""), [("a", "0")], backend="spice9")


def test_terminal_checks_the_port_voltage():
    circ = ws.LinearNetwork(_net(""), [("a", "0")])
    term = circ.terminal(0)
    with pytest.raises(RuntimeError, match="stepped without"):
        term.advance(0.0, 1e-12)
    term.preset(1.0, 0.25)
    with pytest.raises(RuntimeError, match="solved for"):
        term.advance(1.5, 1e-12)
    term.preset(1.0, 0.25)
    assert term.advance(1.0, 1e-12) == 0.25


# --------------------------------------------------------------------------- #
# Lumped ports
# --------------------------------------------------------------------------- #

_LINE = dict(p0=(4.5e-3, 5e-3, 5e-3), p1=(4.5e-3, 5e-3, 5.5e-3))


def _cube(port, steps=150):
    """A point-source-lit vacuum cube with *port* on a one-cell z line."""
    dx = 0.5e-3
    g = ws.create_grid(Nx=20, Ny=20, Nz=20, dx=dx, dy=dx, dz=dx)
    ws.set_vacuum(g)
    sim = ws.Simulation(g, backend=BACKEND)
    sim.add_source(ws.PointSource('Ez', 10 * dx, 10 * dx, 10 * dx,
                                  ws.GaussianPulse.for_fmax(60e9)))
    sim.add_source(port)
    return sim


@pytest.mark.parametrize("load, deck", [
    (dict(resistance=50.0), "R1 p 0 50\n"),
    (dict(inductance=0.5e-9), "L1 p 0 0.5n\n"),
])
def test_one_member_chain_is_the_builtin_load(load, deck):
    ref = _cube(ws.LineSource(**load, **_LINE))
    ref.run(150)
    circ = ws.LinearNetwork(_net(deck), [("p", "0")])
    port = ws.LineSource(circuit=circ.terminal(0), **_LINE)
    chain = ws.Chain([_cube(port)], circ)
    # The chained port injects first, whatever order it was added in.
    assert chain.members[0].sources[0] is port
    chain.run(150)
    ref_port = ref.sources[1]
    scale_v = np.max(np.abs(ref_port.voltages))
    scale_i = np.max(np.abs(ref_port.currents))
    assert scale_i > 0.0
    assert np.max(np.abs(np.subtract(port.voltages, ref_port.voltages))) \
        <= 1e-9 * scale_v
    assert np.max(np.abs(np.subtract(port.currents, ref_port.currents))) \
        <= 1e-9 * scale_i


def _cavity(dx, source):
    """A closed PEC box with a lumped chain port on a z line near one corner."""
    n = 14
    g = ws.create_grid(Nx=n, Ny=n, Nz=n, dx=dx, dy=dx, dz=dx)
    ws.set_vacuum(g)
    energy = ws.EnergyMonitor()
    sim = ws.Simulation(g, monitors=[energy], backend=BACKEND,
                        pec_faces=tuple(f + s for f in 'xyz' for s in '01'))
    if source:
        # Zero-mean (a Gaussian's derivative): a plain Gaussian would leave
        # a static field behind in a closed box, which no port can carry off.
        t0, w = 30 * g.dt, 5 * g.dt
        sim.add_source(ws.PointSource(
            'Ez', 7.5 * dx, 7.5 * dx, 7.5 * dx,
            lambda t: -(t - t0) / w * np.exp(-0.5 * ((t - t0) / w) ** 2)))
    return sim, energy


@pytest.mark.parametrize("deck", ["", "L1 a b 1n\n", "C1 a 0 0.2p\n"])
def test_cavities_exchange_energy_without_creating_it(deck):
    dx = 0.5e-3
    sim_a, e_a = _cavity(dx, source=True)
    sim_b, e_b = _cavity(dx, source=False)
    ports = [("a", "0"), ("b" if "L1" in deck else "a", "0")]
    circ = ws.LinearNetwork(_net(deck), ports)
    line = dict(p0=(3 * dx, 3 * dx, 6 * dx), p1=(3 * dx, 3 * dx, 8 * dx))
    pa = ws.LineSource(circuit=circ.terminal(0), **line)
    pb = ws.LineSource(circuit=circ.terminal(1), **line)
    sim_a.add_source(pa)
    sim_b.add_source(pb)
    chain = ws.Chain([sim_a, sim_b], circ)
    chain.run(3000)

    total = np.add(e_a.values, e_b.values)
    quiet = 100                         # the pulse is over by then
    assert np.all(np.isfinite(total))
    assert np.max(total[quiet:]) <= 1.02 * np.max(total[quiet:quiet + 200])
    assert np.max(e_b.values) > 0.1 * e_a.values[quiet]
    # The wire's own law, each step: equal mid-step voltages, opposite currents.
    if not deck:
        ia, ib = np.array(pa.currents), np.array(pb.currents)
        va, vb = np.array(pa.voltages), np.array(pb.voltages)
        mid_a = 0.5 * (va[1:] + va[:-1])
        mid_b = 0.5 * (vb[1:] + vb[:-1])
        assert np.allclose(ia, -ib, rtol=0, atol=1e-12 * np.max(np.abs(ia)))
        assert np.allclose(mid_a, mid_b, rtol=0,
                           atol=1e-9 * np.max(np.abs(va)))


def test_shared_dt_is_the_smallest():
    def member(dx):
        g = ws.create_grid(Nx=16, Ny=16, Nz=16, dx=dx, dy=dx, dz=dx)
        ws.set_vacuum(g)
        cpml = ws.init_cpml(g, d_pml=4)
        circ_port = dict(p0=(8 * dx, 8 * dx, 7 * dx), p1=(8 * dx, 8 * dx, 9 * dx))
        return ws.Simulation(g, cpml=cpml, backend=BACKEND), circ_port

    sim_a, line_a = member(0.5e-3)
    sim_b, line_b = member(0.25e-3)
    circ = ws.LinearNetwork(_net(""), [("a", "0"), ("a", "0")])
    sim_a.add_source(ws.LineSource(circuit=circ.terminal(0), **line_a))
    sim_b.add_source(ws.LineSource(circuit=circ.terminal(1), **line_b))
    dt_a, dt_b = sim_a.grid.dt, sim_b.grid.dt
    chain = ws.Chain([sim_a, sim_b], circ)
    assert chain.dt == min(dt_a, dt_b) == dt_b
    assert chain.dt_requested == [dt_a, dt_b]
    assert sim_a.grid.dt == sim_b.grid.dt == chain.dt
    # The coarse member's CPML was rebuilt for the shorter step.
    fresh = ws.init_cpml(sim_a.grid, d_pml=4)
    for f in dataclasses.fields(fresh):
        if not f.name.startswith("psi_"):
            assert np.array_equal(np.asarray(getattr(sim_a.cpml, f.name)),
                                  np.asarray(getattr(fresh, f.name))), f.name
    chain.run(5)
    with pytest.raises(RuntimeError):
        sim_a.set_dt(chain.dt / 2)


def test_every_terminal_needs_a_port():
    circ = ws.LinearNetwork(_net(""), [("a", "0"), ("a", "0")])
    sim = _cube(ws.LineSource(circuit=circ.terminal(0), **_LINE))
    with pytest.raises(ValueError, match="not attached"):
        ws.Chain([sim], circ)


def test_one_member_cannot_hold_both_kinds_in_one_group():
    """A waveguide port needs its current before its member's E update, a
    lumped port has its voltage only after it: in one group, in one member,
    there is no order that works."""
    circ = ws.LinearNetwork(_net(""), [("a", "0"), ("a", "0")])
    sim = _coax_sim(_coax(), _launch,
                    lambda m: ws.WaveguidePort(m, circuit=circ.terminal(0)))
    sim.add_source(ws.LineSource(circuit=circ.terminal(1),
                                 p0=(5e-3, 9e-3, 0.06), p1=(5e-3, 9e-3, 0.062)))
    with pytest.raises(ValueError, match="same circuit group"):
        ws.Chain([sim], circ)


# --------------------------------------------------------------------------- #
# Waveguide ports
# --------------------------------------------------------------------------- #

def _coax(nz=60, r_outer=9e-3, nx=36, dx=0.5e-3, dz=2e-3):
    g = ws.create_grid(Nx=nx, Ny=nx, Nz=nz, dx=dx, dy=dx, dz=dz)
    ws.set_vacuum(g)
    c = 0.5 * nx * dx
    ws.set_coax(g, cx=c, cy=c, r_inner=3e-3, r_outer=r_outer, eps_r_fill=1.0)
    return g


def _mode(g, k):
    return solve_tem_modes(g, normal='z', position=k * g.dz,
                           compute_params=True)[0]


def _coax_sim(g, low, high):
    """*g* with ports from ``low(mode)`` on z0 and ``high(mode)`` on z1."""
    sim = ws.Simulation(g, cpml=None, pec_faces=('x0', 'x1', 'y0', 'y1'),
                        backend=BACKEND)
    sim.add_boundary(low(_mode(g, 1)))
    sim.add_boundary(high(_mode(g, g.Nz - 1)))
    return sim


class _Resistor:
    """A one-port circuit: a resistor of ``ohms`` across the port."""

    def __init__(self, ohms):
        self.ohms = ohms

    def connect(self, resistance, dt):
        self.r = resistance

    def advance(self, v_thevenin, dt):
        return -v_thevenin / (self.ohms + self.r)

    def close(self):
        pass


_WF = ws.GaussianPulse.for_fmax(8e9)


def _launch(m):
    return ws.WaveguidePort(m, amplitude=1.0, waveform=_WF)


@pytest.mark.slow
def test_one_member_waveguide_chain_is_the_one_port_drive():
    ohms, steps = 150.0, 700
    ref = _coax_sim(_coax(), _launch,
                    lambda m: ws.WaveguidePort(m, circuit=_Resistor(ohms)))
    ref.run(steps)
    circ = ws.LinearNetwork(_net("R1 p 0 {}\n".format(ohms)), [("p", "0")])
    sim = _coax_sim(_coax(), _launch,
                    lambda m: ws.WaveguidePort(m, circuit=circ.terminal(0)))
    ws.Chain([sim], circ).run(steps)
    v_ref = np.array(ref.boundaries[1].voltages)
    v = np.array(sim.boundaries[1].voltages)
    assert np.max(np.abs(v_ref)) > 0.1
    assert np.max(np.abs(v - v_ref)) <= 1e-9 * np.max(np.abs(v_ref))


@pytest.mark.slow
def test_mixed_families_keep_the_one_port_timing():
    """A waveguide port and a lumped port in one circuit: with the lumped
    member hanging off a 1 TΩ resistor the waveguide side must reproduce its
    one-port answer, which pins the waveguide terminal's step timing."""
    ohms, steps = 150.0, 700
    circ = ws.LinearNetwork(
        _net("R1 p 0 {}\nRc p q 1e12\n".format(ohms)), [("p", "0"), ("q", "0")])
    sim = _coax_sim(_coax(), _launch,
                    lambda m: ws.WaveguidePort(m, circuit=circ.terminal(0)))
    # Compiled at the coax's own dt, as the runner does; the chain then
    # shortens dt to the cube's and the ports must re-time themselves.
    for port in sim.boundaries:
        port.prepare(sim.grid)
    cube = _cube(ws.LineSource(circuit=circ.terminal(1), **_LINE))
    chain = ws.Chain([sim, cube], circ)
    assert chain.dt < chain.dt_requested[0]
    chain.run(steps)
    # The cube's CFL step is the shorter one; the reference runs on it too.
    ref = _coax_sim(_coax(), _launch,
                    lambda m: ws.WaveguidePort(m, circuit=_Resistor(ohms)))
    ref.set_dt(chain.dt)
    ref.run(steps)
    v_ref = np.array(ref.boundaries[1].voltages)
    v = np.array(sim.boundaries[1].voltages)
    assert np.max(np.abs(v - v_ref)) <= 1e-6 * np.max(np.abs(v_ref))
    assert np.all(np.isfinite(cube.sources[0].voltages))


def _waves(port):
    v = np.array(port.voltages)
    zi = port.reference_impedance * np.array(port.currents)
    return 0.5 * (v + zi), 0.5 * (v - zi)


@pytest.mark.slow
def test_split_coax_carries_the_pulse_like_the_whole_line():
    steps = int(round(1.4e-9 / _coax().dt))
    whole = _coax_sim(_coax(nz=60), _launch, lambda m: ws.WaveguidePort(m))
    whole.run(steps)

    # Each half spans 29 cells between its port planes; so does the whole
    # line's 58, so only the interface's own step separates the two.
    circ = ws.LinearNetwork(_net(""), [("a", "0"), ("a", "0")])
    half_a = _coax_sim(_coax(nz=31), _launch,
                       lambda m: ws.WaveguidePort(m, circuit=circ.terminal(0)))
    half_b = _coax_sim(_coax(nz=31),
                       lambda m: ws.WaveguidePort(m, circuit=circ.terminal(1)),
                       lambda m: ws.WaveguidePort(m))
    ws.Chain([half_a, half_b], circ).run(steps)

    v_whole = np.array(whole.boundaries[1].voltages)
    v_split = np.array(half_b.boundaries[1].voltages)
    peak = np.max(np.abs(v_whole))
    assert peak > 0.5
    lag = int(np.argmax(np.abs(v_split))) - int(np.argmax(np.abs(v_whole)))
    assert 0 <= lag <= 3
    shifted = v_split[lag:]
    assert np.max(np.abs(shifted - v_whole[:len(shifted)])) <= 0.03 * peak


@pytest.mark.slow
def test_split_between_two_impedances_reflects_gamma():
    steps = int(round(1.2e-9 / _coax().dt))
    circ = ws.LinearNetwork(_net(""), [("a", "0"), ("a", "0")])
    half_a = _coax_sim(_coax(nz=30), _launch,
                       lambda m: ws.WaveguidePort(m, circuit=circ.terminal(0)))
    half_b = _coax_sim(_coax(nz=30, r_outer=6e-3),
                       lambda m: ws.WaveguidePort(m, circuit=circ.terminal(1)),
                       lambda m: ws.WaveguidePort(m))
    ws.Chain([half_a, half_b], circ).run(steps)
    port_a, port_b = half_a.boundaries[1], half_b.boundaries[0]
    z_a, z_b = port_a.reference_impedance, port_b.reference_impedance
    a, b = _waves(port_a)       # b arrives at the cut, a returns from it
    peak = int(np.argmax(np.abs(b)))
    gamma = (z_b - z_a) / (z_b + z_a)
    assert gamma < -0.1
    assert a[peak + 1] / b[peak] == pytest.approx(gamma, abs=0.03)
