"""External circuits driving a port: the waveguide port's sheet and a lumped
:class:`~wavesim_solver.sources.LineSource` line.

The waveguide port couples a circuit through travelling waves (see "Circuit
drive" in :class:`~wavesim_solver.sources.WaveguidePort`): the sheet launches
``a = b + Z_ref*I``, with the circuit solved in the same step as the sheet.
What the tests lock in:

* **A matched source is a waveform launch.** A Thévenin source of EMF ``2*w(t)``
  behind ``Z_ref`` launches exactly what ``WaveguidePort(amplitude=1, waveform=w)``
  does -- ``a = w(t)`` holds to round-off, whatever ``b`` is.
* **A resistor reflects its own Γ.** ``R = 3*Z_ref`` and ``R = Z_ref/3`` return
  ``±1/2`` of the arriving wave.
* **A short stays stable on a fine mesh.** With ``c*dt/dn`` above 0.3 a
  near-short circuit used to drive the open-loop ghost plane into a
  grid-scale oscillation.
* **On a line, a resistor circuit is ``resistance=R``.** The circuit gets the
  line's Thevenin pair and the injected current matches the built-in load.
* **ngspice is that circuit.** With PySpice and the ngspice library present
  (``NGSPICE_LIBRARY_PATH``, or the path in Wavesim's settings), a resistor
  netlist reproduces the analytic resistor, on the sheet and on a lumped line.
  Skipped otherwise.
"""
import glob
import json
import os

import numpy as np
import pytest

import wavesim_solver as ws
from wavesim_solver.mode_solver import solve_tem_modes

BACKEND = 'numba'


def _coax(nx=36, dx=0.5e-3, nz=60, dz=2e-3):
    g = ws.create_grid(Nx=nx, Ny=nx, Nz=nz, dx=dx, dy=dx, dz=dz)
    ws.set_vacuum(g)
    c = 0.5 * nx * dx
    ws.set_coax(g, cx=c, cy=c, r_inner=3e-3, r_outer=9e-3, eps_r_fill=1.0)
    return g


def _mode(g, k):
    return solve_tem_modes(g, normal='z', position=k * g.dz,
                           compute_params=True)[0]


def _z_ref(g):
    """The reference impedance of a waveguide port on *g*'s coax."""
    port = ws.WaveguidePort(_mode(g, 1))
    port._setup(g)
    return port.reference_impedance


class _Thevenin:
    """An EMF ``vs(t)`` behind ``z`` ohms (``z=None``: the coax's ``Z_ref``)."""

    def __init__(self, vs=None, z=None):
        self.vs = vs or (lambda t: 0.0)
        self.z = z if z is not None else _z_ref(_coax())
        self.k = 0

    def connect(self, resistance, dt):
        self.r = resistance

    def advance(self, v_thevenin, dt):
        t = self.k * dt                 # the time the port's apply() was given
        self.k += 1
        return (self.vs(t) - v_thevenin) / (self.z + self.r)

    def close(self):
        pass


def _waves(port):
    v = np.array(port.voltages)
    zi = port.reference_impedance * np.array(port.currents)
    return 0.5 * (v + zi), 0.5 * (v - zi)


def _line(drive, load, steps):
    """A coax with ``drive`` on z1 and ``load`` on z0, no PML anywhere."""
    g = _coax()
    sim = ws.Simulation(g, cpml=None, pec_faces=('x0', 'x1', 'y0', 'y1'),
                        backend=BACKEND)
    sim.add_boundary(drive(_mode(g, g.Nz - 1)))
    sim.add_boundary(load(_mode(g, 1)))
    for _ in range(steps):
        sim.step()
    return g, sim.boundaries


def test_matched_source_is_a_waveform_launch():
    wf = ws.GaussianPulse.for_fmax(8e9)
    g, (ref, _) = _line(lambda m: ws.WaveguidePort(m, amplitude=1.0, waveform=wf),
                        lambda m: ws.WaveguidePort(m), 200)
    g2, (drv, _) = _line(
        lambda m: ws.WaveguidePort(m, circuit=_Thevenin(lambda t: 2.0 * wf(t))),
        lambda m: ws.WaveguidePort(m), 200)
    scale = np.max(np.abs(ref.voltages))
    assert scale > 0.1
    assert np.max(np.abs(np.array(drv.voltages) - ref.voltages)) < 1e-9 * scale
    assert np.max(np.abs(g2.Ex - g.Ex)) <= 1e-9 * np.max(np.abs(g.Ex))


def test_circuit_and_amplitude_are_exclusive():
    g = _coax()
    with pytest.raises(ValueError):
        ws.WaveguidePort(_mode(g, 1), amplitude=1.0, waveform=lambda t: 0.0,
                     circuit=_Thevenin())


@pytest.mark.slow
@pytest.mark.parametrize("ratio", [3.0, 1.0 / 3.0])
def test_resistor_reflects_its_gamma(ratio):
    wf = ws.GaussianPulse.for_fmax(8e9)
    load = {}

    def make_load(m):
        port = ws.WaveguidePort(m, circuit=_ResistorOfZref(ratio))
        load["port"] = port
        return port

    _line(lambda m: ws.WaveguidePort(m, amplitude=1.0, waveform=wf), make_load,
          int(round(1.6e-9 / _coax().dt)))
    a, b = _waves(load["port"])
    gamma = (ratio - 1.0) / (ratio + 1.0)
    peak = np.argmax(np.abs(b))
    assert np.max(np.abs(b)) == pytest.approx(1.0, abs=0.05)
    assert a[peak + 1] / b[peak] == pytest.approx(gamma, abs=0.05)


def _line_run(port):
    """A point-source-lit cube with *port* on a one-cell z line."""
    dx = 0.5e-3
    g = ws.create_grid(Nx=20, Ny=20, Nz=20, dx=dx, dy=dx, dz=dx)
    ws.set_vacuum(g)
    sim = ws.Simulation(g, backend=BACKEND)
    sim.add_source(ws.PointSource('Ez', 10 * dx, 10 * dx, 10 * dx,
                                  ws.GaussianPulse.for_fmax(60e9)))
    sim.add_source(port)
    for _ in range(150):
        sim.step()
    return np.array(port.voltages), np.array(port.currents)


_LINE = dict(p0=(4.5e-3, 5e-3, 5e-3), p1=(4.5e-3, 5e-3, 5.5e-3))


def test_line_circuit_matches_resistance():
    v_ref, i_ref = _line_run(ws.LineSource(resistance=50.0, **_LINE))
    v, i = _line_run(ws.LineSource(circuit=_Thevenin(z=50.0), **_LINE))
    assert np.max(np.abs(i_ref)) > 0.0
    assert np.max(np.abs(v - v_ref)) <= 1e-12 * np.max(np.abs(v_ref))
    assert np.max(np.abs(i - i_ref)) <= 1e-12 * np.max(np.abs(i_ref))


def test_line_circuit_excludes_drive_and_load():
    for extra in (dict(resistance=50.0), dict(voltage=lambda t: 0.0)):
        with pytest.raises(ValueError):
            ws.LineSource(circuit=_Thevenin(), **_LINE, **extra)


class _ResistorOfZref(_Thevenin):
    """A resistor of ``ratio * Z_ref``."""

    def __init__(self, ratio):
        super().__init__()
        self.z = ratio * self.z


@pytest.mark.slow
def test_short_on_a_fine_mesh_stays_stable():
    """A near-short at ``c*dt/dn ≈ 0.42`` (0.75 mm cells along the line)."""
    g = _coax(nz=80, dz=0.75e-3)
    assert 2.998e8 * g.dt / g.dz > 0.4
    sim = ws.Simulation(g, cpml=None, pec_faces=('x0', 'x1', 'y0', 'y1'),
                        backend=BACKEND)
    sim.add_boundary(ws.WaveguidePort(_mode(g, g.Nz - 1), amplitude=1.0,
                                      waveform=ws.GaussianPulse.for_fmax(8e9)))
    short = ws.WaveguidePort(_mode(g, 1), circuit=_Thevenin(z=1e-6))
    sim.add_boundary(short)
    sim.run(3000)
    v = np.abs(np.array(short.voltages))
    a, b = _waves(short)
    peak = int(np.argmax(np.abs(b)))
    assert a[peak] / b[peak] == pytest.approx(-1.0, abs=0.01)
    assert np.all(np.isfinite(v)) and np.max(v[-500:]) < 1e-4


# --------------------------------------------------------------------------- #
# ngspice: the same circuits as netlists (skipped without PySpice + ngspice).
# --------------------------------------------------------------------------- #

def _ngspice_library():
    path = os.environ.get("NGSPICE_LIBRARY_PATH")
    if path and os.path.isfile(path):
        return path
    for cfg in glob.glob(os.path.join(os.environ.get("APPDATA", ""), "FreeCAD",
                                      "*", "wavesim_settings.json")):
        try:
            with open(cfg, encoding="utf-8") as handle:
                path = json.load(handle).get("ngspice_dll")
        except (OSError, ValueError):
            continue
        if path and os.path.isfile(path):
            return path
    return None


def _need_ngspice():
    pytest.importorskip("PySpice")
    lib = _ngspice_library()
    if lib is None:
        pytest.skip("no ngspice shared library (tools/install_ngspice.py)")
    return lib


@pytest.fixture
def resistor_netlist(tmp_path):
    def make(ohms):
        path = tmp_path / "load.cir"
        path.write_text("* load\nR1 port1p 0 {!r}\n.end\n".format(ohms))
        return str(path)
    return make


@pytest.mark.slow
def test_ngspice_resistor_on_the_sheet(resistor_netlist):
    lib = _need_ngspice()
    wf = ws.GaussianPulse.for_fmax(8e9)
    z_ref = ws.WaveguidePort(_mode(_coax(), 1))
    z_ref._setup(_coax())
    ohms = 3.0 * z_ref.reference_impedance
    steps = 300

    _, (_, fake) = _line(lambda m: ws.WaveguidePort(m, amplitude=1.0, waveform=wf),
                         lambda m: ws.WaveguidePort(m, circuit=_Thevenin(z=ohms)),
                         steps)
    spice = ws.SpiceCircuit(netlist=resistor_netlist(ohms),
                            nodes=("port1p", "0"), library_path=lib)
    try:
        _, (_, real) = _line(
            lambda m: ws.WaveguidePort(m, amplitude=1.0, waveform=wf),
            lambda m: ws.WaveguidePort(m, circuit=spice), steps)
    finally:
        spice.close()
    scale = np.max(np.abs(fake.voltages))
    assert np.max(np.abs(np.array(real.voltages) - fake.voltages)) < 1e-6 * scale


@pytest.mark.slow
def test_ngspice_resistor_on_a_line_matches_line_source(resistor_netlist):
    """The golden equivalence: a resistor netlist on a line injects what
    ``LineSource(resistance=R)`` does."""
    lib = _need_ngspice()
    v_ref, i_ref = _line_run(ws.LineSource(resistance=50.0, **_LINE))
    spice = ws.LineSource(circuit=ws.SpiceCircuit(
        netlist=resistor_netlist(50.0), nodes=("port1p", "0"),
        library_path=lib), **_LINE)
    try:
        v, i = _line_run(spice)
    finally:
        spice.close()
    assert np.max(np.abs(i_ref)) > 0.0
    assert np.max(np.abs(v - v_ref)) < 1e-6 * np.max(np.abs(v_ref))
    assert np.max(np.abs(i - i_ref)) < 1e-6 * np.max(np.abs(i_ref))
