"""Regression gate for :class:`~wavesim_solver.sources.WaveguidePort` — the modal
impedance-sheet boundary that launches and/or terminates a TEM mode on a domain
face, replacing PML for a closed cross-section.

What the tests lock in:

* **Self-calibrating admittance.** The sheet's numerical-admittance correction
  ``s`` is *derived* from the mode via power balance
  (:meth:`~wavesim_solver.mode_solver.TEMMode.numerical_admittance_scale`), not a tuned
  constant. It stays within a few percent of 1 across geometries and there is no
  constant fallback: a mode without ``Z₀`` raises.
* **Absorbs without PML, both faces.** A z1 (high-index) and a z0 (low-index)
  face each terminate the coax TEM at better than −20 dB with *no* PML — the
  ghost-H indexing/sign differ per face and both are exercised.
* **DC-exact.** A dual waveguide-port line (launch at one end, absorb at the other,
  no PML anywhere) leaves no static residual — the property PML cannot provide.
* **Calibrated launch.** ``amplitude=1`` lands ≈1 forward volt on more than
  one geometry.
* **No charge, no self-oscillation.** The staggered-``ê`` kernel deposits no
  divergence, and a passive absorber does not ring (it reads V and sets H; it is
  not a fed-back drive loop).

Everything 3D runs on the numba backend (bit-for-bit identical to numpy, ~10×
faster). Derivation lives in the :class:`~wavesim_solver.sources.WaveguidePort` and
:meth:`~wavesim_solver.mode_solver.TEMMode.numerical_admittance_scale` docstrings.
"""
import numpy as np
import pytest

import wavesim_solver as ws
import wavesim_solver.constants as C
from wavesim_solver.mode_solver import solve_tem_modes

BACKEND = 'numba'


# --------------------------------------------------------------------------- #
# Geometry builders (two distinct closed cross-sections).
# --------------------------------------------------------------------------- #

def _coax(nx=36, dx=0.5e-3, nz=60, dz=2e-3, r_in=3e-3, r_out=9e-3):
    g = ws.create_grid(Nx=nx, Ny=nx, Nz=nz, dx=dx, dy=dx, dz=dz)
    ws.set_vacuum(g)
    c = 0.5 * nx * dx
    ws.set_coax(g, cx=c, cy=c, r_inner=r_in, r_outer=r_out, eps_r_fill=1.0)
    return g, c, r_out - 0.5 * dx


def _stripline(nx=36, dx=0.5e-3, nz=60, dz=2e-3):
    g = ws.create_grid(Nx=nx, Ny=nx, Nz=nz, dx=dx, dy=dx, dz=dz)
    ws.set_vacuum(g)
    c = 0.5 * nx * dx
    w = 0.4 * nx * dx
    ws.set_box(g, c - 0.5 * w, c + 0.5 * w, c - dx, c + dx, 0, nz * dz,
               eps_r=1.0, pec=True)
    return g, c, 0.45 * nx * dx


def _mode(g, k):
    return solve_tem_modes(g, normal='z', position=k * g.dz,
                           compute_params=True)[0]


def _vprobe(sim, g, c, rprobe, kz):
    zc = kz * g.dz
    return sim.add_monitor(ws.VoltageMonitor(
        path=((c, c, zc), (c + rprobe, c, zc))))


def _reflection_db(t_ns, v, tcut):
    inc = np.max(np.abs(v[t_ns < tcut]))
    ref = np.max(np.abs(v[t_ns >= tcut]))
    return 20.0 * np.log10(ref / inc)


# --------------------------------------------------------------------------- #
# Fast: the admittance scale is derived, near 1, geometry-adaptive, no fallback.
# --------------------------------------------------------------------------- #

def test_admittance_scale_is_derived_and_near_unity():
    """``s`` is computed from power balance ``s = 1/(Z₀·G)``, not a constant.

    It sits within a few percent of 1 for two very different cross-sections, and
    is *not* the coax-tuned ``1.10`` of the original prototype (which does not
    generalise). No timestepping needed.
    """
    for build in (_coax, _stripline):
        g, *_ = build()
        m = _mode(g, g.Nz - 1)
        s = m.numerical_admittance_scale(g)
        assert 0.9 < s < 1.1, f"derived admittance scale {s:.3f} out of range"


def test_no_constant_fallback_without_z0():
    """Without Z₀ (compute_params=False) the scale cannot be guessed — it raises,
    rather than silently falling back to a constant fudge."""
    g, *_ = _coax()
    m = solve_tem_modes(g, normal='z', position=(g.Nz - 1) * g.dz,
                        compute_params=False)[0]
    with pytest.raises(ValueError):
        m.numerical_admittance_scale(g)
    port = ws.WaveguidePort(m, amplitude=0.0)      # setup deferred to first apply
    sim = ws.Simulation(g, backend=BACKEND, pec_faces=('x0', 'x1', 'y0', 'y1'))
    sim.add_boundary(port)
    with pytest.raises(ValueError):
        sim.step()


def test_low_face_requires_one_cell_in():
    """A low-index port whose ghost-H plane would fall off the grid (k=0) raises."""
    g, *_ = _coax()
    m = solve_tem_modes(g, normal='z', position=0.0, compute_params=True)[0]
    port = ws.WaveguidePort(m, amplitude=0.0, face='z0')
    with pytest.raises(ValueError):
        port._setup(g)


# --------------------------------------------------------------------------- #
# Slow: both faces absorb the TEM with NO PML.
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_z1_face_absorbs_without_pml():
    """High-index face terminates the coax TEM at < −28 dB, launched from a z0
    port, no PML. The bound locks in the read-back time-shift (sampling V̄ at
    n + h_tau, not the naïve n−½): reverting it lifts reflection back to ~−25 dB."""
    g, c, rp = _coax(nz=50)
    sim = ws.Simulation(g, cpml=None, pec_faces=('x0', 'x1', 'y0', 'y1'),
                        backend=BACKEND)
    sim.add_boundary(ws.WaveguidePort(_mode(g, 1), amplitude=1.0, face='z0',
                                      waveform=ws.GaussianPulse.for_fmax(8e9)))
    sim.add_boundary(ws.WaveguidePort(_mode(g, g.Nz - 1), amplitude=0.0))
    mon = _vprobe(sim, g, c, rp, 25)
    for _ in range(int(round(1.2e-9 / g.dt))):
        sim.step()
    db = _reflection_db(np.array(mon.times) * 1e9, np.array(mon.values), 0.39)
    assert db < -28.0, f"z1 face reflection {db:.1f} dB (want < −28)"


@pytest.mark.slow
def test_dual_port_line_absorbs_and_is_dc_exact():
    """A line terminated by waveguide ports at BOTH ends, NO PML: one launches inward,
    the other absorbs. Reflection < −20 dB and — the property PML lacks — the
    late-time DC residual is essentially zero."""
    def run(f_max, sim_time, kz):
        g, c, rp = _coax(nz=60)
        sim = ws.Simulation(g, cpml=None, pec_faces=('x0', 'x1', 'y0', 'y1'),
                            backend=BACKEND)
        wf = ws.GaussianPulse.for_fmax(f_max)
        sim.add_boundary(ws.WaveguidePort(_mode(g, g.Nz - 1), amplitude=1.0, waveform=wf))
        sim.add_boundary(ws.WaveguidePort(_mode(g, 1), amplitude=0.0))
        mon = _vprobe(sim, g, c, rp, kz)
        for _ in range(int(round(sim_time / g.dt))):
            sim.step()
        return np.array(mon.times) * 1e9, np.array(mon.values)

    t, v = run(8e9, 1.6e-9, 30)
    assert np.max(np.abs(v)) > 0.5, "launch did not reach mid-line"
    assert _reflection_db(t, v, 0.55) < -20.0, "dual-port reflection too high"

    t2, v2 = run(2e9, 4.0e-9, 30)
    pk = np.max(np.abs(v2))
    dc = np.mean(v2[t2 > 0.85 * t2[-1]])
    assert abs(dc) / pk < 5e-3, f"dual waveguide-port line left DC residual {dc/pk*100:.2f}%"


# --------------------------------------------------------------------------- #
# Slow: calibrated launch lands forward volts, on any geometry.
# --------------------------------------------------------------------------- #

def _launched_peak(build):
    """Peak line voltage a downstream monitor reads from an ``amplitude=1``
    launch of a 1 V-peak pulse — 1 if the sheet launches the requested volts."""
    g, c, rp = build()
    cpml = ws.init_cpml(g, d_pml=8, faces=('z1',))
    sim = ws.Simulation(g, cpml=cpml, pec_faces=('x0', 'x1', 'y0', 'y1'),
                        backend=BACKEND)
    sim.add_boundary(ws.WaveguidePort(_mode(g, 1), amplitude=1.0, face='z0',
                                      waveform=ws.GaussianPulse.for_fmax(6e9)))
    mon = _vprobe(sim, g, c, rp, 30)
    for _ in range(int(round(1.6e-9 / g.dt))):
        sim.step()
    return np.max(np.abs(np.array(mon.values)))


@pytest.mark.slow
def test_launch_lands_forward_volts_on_any_geometry():
    """``amplitude=1`` lands ≈1 forward volt, coax and stripline agreeing — the
    launch calibration carries no geometry fudge."""
    r_coax = _launched_peak(_coax)
    r_strip = _launched_peak(_stripline)
    assert r_coax == pytest.approx(1.0, abs=0.06), f"coax launch ratio {r_coax:.3f}"
    assert r_strip == pytest.approx(1.0, abs=0.06), f"stripline launch ratio {r_strip:.3f}"
    assert abs(r_coax - r_strip) < 0.06, (
        f"launch ratio drifts with geometry ({r_coax:.3f} vs {r_strip:.3f})")


# --------------------------------------------------------------------------- #
# Slow: no charge is deposited under a DC-containing pulse.
# --------------------------------------------------------------------------- #

@pytest.mark.slow
def test_absorber_deposits_no_charge():
    """After a DC-heavy run with a z1 absorber, ∇·D in the dielectric gap is at
    round-off — the staggered-ê kernel is divergence-free."""
    g, c, rp = _coax(nz=50)
    sim = ws.Simulation(g, cpml=None, pec_faces=('x0', 'x1', 'y0', 'y1'),
                        backend=BACKEND)
    sim.add_boundary(ws.WaveguidePort(_mode(g, 1), amplitude=1.0, face='z0',
                                      waveform=ws.GaussianPulse.for_fmax(2e9)))
    sim.add_boundary(ws.WaveguidePort(_mode(g, g.Nz - 1), amplitude=0.0))
    for _ in range(int(round(2.0e-9 / g.dt))):
        sim.step()

    Dx = C.EPS0 * g.eps_x * g.Ex
    Dy = C.EPS0 * g.eps_y * g.Ey
    Dz = C.EPS0 * g.eps_z * g.Ez
    div = ((Dx[1:, 1:, 1:] - Dx[:-1, 1:, 1:]) / g.dx
           + (Dy[1:, 1:, 1:] - Dy[1:, :-1, 1:]) / g.dy
           + (Dz[1:, 1:, 1:] - Dz[1:, 1:, :-1]) / g.dz)
    # dielectric gap column between conductors, away from the ends
    nx = g.Nx
    gap = np.abs(div[nx // 2 + 8 - 1, nx // 2 - 1, 15:35])
    peak_grad = np.max(np.abs(Dx)) / g.dx + 1e-30
    assert gap.max() / peak_grad < 1e-6, (
        f"absorber deposited charge: rel ∇·D = {gap.max()/peak_grad:.2e}")


# --------------------------------------------------------------------------- #
# The modal current read-back: I = G·V by construction, matched ⇒ a = 0.
# --------------------------------------------------------------------------- #

def _write_modal_h(g, mode, k, V):
    """Impress ``H = V·Ĥ`` — the pure +z-propagating mode — on H plane ``k``."""
    from wavesim_solver.mode_solver import _plane_to_grid
    _E, H = mode._staggered_port_fields(g)
    for comp, arr2d in H.items():
        a, b = np.nonzero(arr2d)
        if a.size == 0:
            continue
        ii, jj, kk = _plane_to_grid('z', k, a, b)
        getattr(g, comp)[ii, jj, kk] = V * arr2d[a, b]


def test_current_readback_is_conductance_times_voltage():
    """A pure +z mode of ``V`` volts on both H planes around the mode plane
    reads back exactly ``I = ∓G·V``: the Poynting pairing against the same
    open-area quadrature the admittance scale is built from, signed positive
    *into* the domain — so the +z wave counts negative at a z1 face and positive
    at a z0 one. ``Z_ref`` is ``1/(s·G)``, which with a derived ``s`` is the
    mode's ``Z₀`` identically."""
    V0 = 2.5
    for k_mode, inward in ((59, -1.0), (1, +1.0)):
        g, *_ = _coax(nz=60)
        m = _mode(g, k_mode)
        port = ws.WaveguidePort(m, amplitude=0.0)
        for t in (0.0, g.dt):       # I^{n+½} twice: centred, both half-steps equal
            port.apply(g, t)        # writes the ghost sheet; overwrite it below
            _write_modal_h(g, m, port._h_k, V0)
            _write_modal_h(g, m, port._i_k, V0)
            port.apply_post_E(g, t)
        G = port.modal_conductance
        assert G > 0.0
        assert port.currents[-1] == pytest.approx(inward * G * V0, rel=1e-12), (
            f"modal current read-back off at z-index {k_mode}")
        assert port.reference_impedance == pytest.approx(m.impedance, rel=1e-12)
        assert len(port.currents) == len(port.voltages) == len(port.times)


@pytest.mark.slow
def test_port_record_has_no_half_cell_offset():
    """On a line the grid represents exactly, the port record gives S11 ≈ 0 and
    S21 = e^{-jkL} between the two mode planes. Reading the current on one H
    plane only puts it half a cell from ``V``: |S11| ≈ k·dz/4 (0.06 at 6 GHz
    with dz = 2 mm) and an S21 phase error of k·dz/2."""
    g, *_ = _coax(nz=60)
    sim = ws.Simulation(g, cpml=None, pec_faces=('x0', 'x1', 'y0', 'y1'),
                        backend=BACKEND)
    wf = ws.GaussianPulse.for_fmax(8e9)
    k1, k2 = 1, g.Nz - 1
    p1 = ws.WaveguidePort(_mode(g, k1), amplitude=1.0, waveform=wf, face='z0')
    p2 = ws.WaveguidePort(_mode(g, k2), face='z1')
    sim.add_boundary(p1)
    sim.add_boundary(p2)
    for _ in range(int(round(3e-9 / g.dt))):
        sim.step()

    f = np.linspace(0.5e9, 6e9, 23)
    # The grid's own wavenumber for a TEM wave along z (1-D Yee dispersion).
    k = (2 / g.dz) * np.arcsin(g.dz / (C.C0 * g.dt) * np.sin(np.pi * f * g.dt))

    def spectra(p):
        v, i, t = np.array(p.voltages), np.array(p.currents), np.array(p.times)
        e = np.exp(-2j * np.pi * np.outer(f, t))
        zi = p.reference_impedance * i
        return e @ (0.5 * (v + zi)), e @ (0.5 * (v - zi))

    a1, b1 = spectra(p1)
    _, b2 = spectra(p2)
    s11, s21 = b1 / a1, b2 / a1
    phase_err = np.angle(s21 * np.exp(1j * k * (k2 - k1) * g.dz))
    assert np.max(np.abs(s11)) < 0.01, f"|S11| up to {np.max(np.abs(s11)):.4f}"
    assert np.max(np.abs(phase_err)) < 0.01, (
        f"S21 phase off by up to {np.max(np.abs(phase_err)):.4f} rad")


@pytest.mark.slow
def test_wave_amplitudes_separate_at_both_ports():
    """The ``(V, I)`` record decomposes into travelling waves. On the dual-port
    coax the launching end reads incident ``a ≈ 1 V`` (its own drive) with a
    small ``b``; the absorbing end reads ``b`` = the arriving wave with ``a`` at
    the −20 dB reflection floor — i.e. the sheet is matched *against its own*
    ``Z_ref``, which is what an S-matrix referenced here needs."""
    g, c, rp = _coax(nz=60)
    sim = ws.Simulation(g, cpml=None, pec_faces=('x0', 'x1', 'y0', 'y1'),
                        backend=BACKEND)
    wf = ws.GaussianPulse.for_fmax(8e9)
    drive = ws.WaveguidePort(_mode(g, g.Nz - 1), amplitude=1.0, waveform=wf)
    load = ws.WaveguidePort(_mode(g, 1), amplitude=0.0)
    sim.add_boundary(drive)
    sim.add_boundary(load)
    for _ in range(int(round(1.6e-9 / g.dt))):
        sim.step()

    def waves(p):
        v = np.array(p.voltages)
        zi = p.reference_impedance * np.array(p.currents)
        return 0.5 * (v + zi), 0.5 * (v - zi)

    a_d, b_d = waves(drive)
    a_l, b_l = waves(load)
    assert np.max(np.abs(a_d)) == pytest.approx(1.0, abs=0.05), (
        f"launch port incident wave {np.max(np.abs(a_d)):.3f} V (want ≈1)")
    assert np.max(np.abs(b_l)) == pytest.approx(1.0, abs=0.05), (
        f"load port outgoing wave {np.max(np.abs(b_l)):.3f} V (want ≈1)")
    rho = np.max(np.abs(a_l)) / np.max(np.abs(b_l))
    assert rho < 0.1, f"matched load reflects a/b = {rho:.3f} (want < 0.1)"
    assert np.max(np.abs(b_d)) / np.max(np.abs(a_d)) < 0.1


# --------------------------------------------------------------------------- #
# The admittance scale does not track mesh grading.
# --------------------------------------------------------------------------- #

def _graded_axis(n, span, ratio):
    """``n+1`` node coordinates spanning ``span``, widths growing by ``ratio``."""
    w = ratio ** np.arange(n)
    w *= span / w.sum()
    return np.concatenate([[0.0], np.cumsum(w)])


def _graded_coax(ratio, conformal, n_xy=24, n_z=6, a=3.0e-3, b=7.0e-3,
                 half=9.0e-3):
    """Coax on a mesh graded by ``ratio`` per cell on all three axes."""
    from conformal_shapes import coax_fractions
    from wavesim_solver.grid import create_grid_rectilinear
    x = _graded_axis(n_xy, 2 * half, ratio)
    z = _graded_axis(n_z, n_z * 1.0e-3, ratio)
    grid = create_grid_rectilinear(x, x.copy(), z)
    ws.set_vacuum(grid)
    r2 = ((grid.xc[:, None, None] - half) ** 2
          + (grid.yc[None, :, None] - half) ** 2)
    grid.pec_mask = np.broadcast_to((r2 < a ** 2) | (r2 > b ** 2),
                                    (n_xy, n_xy, n_z)).copy()
    if conformal:
        ws.set_material_arrays(grid, grid.eps_x, grid.eps_y, grid.eps_z,
                               grid.mu_x, grid.mu_y, grid.mu_z,
                               **coax_fractions(grid, half, half, a, b))
    return grid


@pytest.mark.parametrize("conformal", [False, True])
@pytest.mark.parametrize("ratio", [1.0, 1.02, 1.05, 1.10])
def test_the_absorber_scale_stays_one_however_the_mesh_is_graded(ratio,
                                                                conformal):
    """``numerical_admittance_scale`` is 1 for a homogeneous fill, always.

    ``s = 1/(Z₀·G)`` is built to cancel: for a homogeneous cross-section ``Z₀``
    and ``G`` are two readings of one energy integral, so ``s`` departs from 1
    only through genuine inhomogeneity — there is none here at any ratio. It
    only cancels if both readings weight an edge by ``A_dual·L_prim``; ``G``
    used two primary widths, which made ``s`` track the *mesh* instead, drifting
    2.4% at r = 1.05 and 4.5% at r = 1.10 with nothing physical behind it.
    """
    grid = _graded_coax(ratio, conformal)
    mode = solve_tem_modes(grid, normal='z', position=grid.z[3],
                           compute_params=True)[0]
    assert mode.numerical_admittance_scale(grid) == pytest.approx(1.0, abs=1e-7)
