"""Boundary-face Gaussian-beam source (:class:`wavesim_solver.sources.GaussianBeam`).

A ``GaussianBeam`` drives a cross-section one PML-depth inside a boundary face,
apodized by a transverse Gaussian ``exp(-r²/w₀²)`` and biased into the domain by
the paired ``H = (n̂ × E)/η`` sheet. Because the sheet is driven with a flat
phase front, the waist w₀ sits at the launch plane. Three things are asserted
here:

* **Convention** — the ordered transverse pair (a, b) per face is right-handed
  with the inward normal, so the magnetic field needs no per-face sign table but
  the same physical polarization takes a *different* ``angle`` on opposite faces.
* **Aperture** — the sheet is a Gaussian, peaking on the beam axis and zeroed
  over the transverse PML slabs, so a DC-containing waveform cannot accumulate
  without bound in the corner where the sheet meets the absorber.
* **Directionality** — the corrected co-indexed H sheet, driven a fraction of a
  step ahead (``τ = dt/2 + p·dn/(2·v_num)``), cancels the backward wave. On a
  clean 2D slab this measures ≈ -96 dB on both a low and a high face, versus
  ≈ -18 dB for the naive same-time pairing and 0 dB (symmetric) for E alone. The
  per-face sign of ``p`` is essential: flipping it collapses the null to ≈ -16 dB.
"""
import numpy as np
import pytest

import wavesim_solver as ws
from wavesim_solver.constants import C0, ETA0
from wavesim_solver.mode_solver import numerical_velocity
from wavesim_solver.sources import GaussianBeam, _FACE_CFG

# A waist far larger than the transverse domain ⇒ a near-uniform sheet, i.e. a
# (finite-aperture) plane wave — used where the test wants a clean TEM launch.
WIDE = 1.0


# ---------------------------------------------------------------------- #
# Face convention: (a, b) is right-handed with the inward normal
# ---------------------------------------------------------------------- #

def _axis_vec(letter):
    return {'x': np.array([1., 0, 0]),
            'y': np.array([0, 1., 0]),
            'z': np.array([0, 0, 1.])}[letter]


@pytest.mark.parametrize('face', sorted(_FACE_CFG))
def test_transverse_pair_is_right_handed_with_propagation(face):
    """a × b must equal the inward propagation direction on every face."""
    cfg = _FACE_CFG[face]
    a, b = _axis_vec(cfg['a']), _axis_vec(cfg['b'])
    n = _axis_vec(cfg['normal']) * (1.0 if cfg['side'] == 'low' else -1.0)
    assert np.allclose(np.cross(a, b), n)


def _driven_peak(grid, gb):
    """{component: value} at the beam-axis (peak-apodization) cell, E and H.

    The Gaussian apodization is common to every sheet, so the component *ratios*
    at this cell are exactly the polarization projection, independent of the
    apodization amplitude there.
    """
    gb._build(grid)
    prof = {**gb._e_full, **gb._h_full}
    e2 = sum(p * p for p in gb._e_full.values())     # total |E|² over the grid
    idx = np.unravel_index(np.argmax(e2), e2.shape)
    return {c: float(p[idx]) for c, p in prof.items()}


def test_angle_zero_drives_the_first_transverse_axis():
    """angle=0 ⇒ E along â; the H partner is E_a/η on the b-axis component."""
    g = ws.create_grid(Nx=16, Ny=16, Nz=16, dx=1e-3, dy=1e-3, dz=1e-3)
    ws.set_vacuum(g)
    gb = GaussianBeam('z0', angle=0.0, waveform=ws.Sinusoid(frequency=10e9),
                      waist=5e-3, d_pml=4)
    d = _driven_peak(g, gb)
    assert d['Ex'] > 0.0                              # a = x on z0, driven
    assert d.get('Ey', 0.0) == pytest.approx(0.0)     # no b-component
    assert d['Hy'] == pytest.approx(d['Ex'] / ETA0)   # H = (n̂ × E)/η on b = y
    assert d.get('Hx', 0.0) == pytest.approx(0.0)


def test_same_polarization_different_angle_on_opposite_faces():
    """A +z-polarized wave is angle=π/2 on x0 (pair y→z) but angle=0 on x1."""
    g = ws.create_grid(Nx=16, Ny=16, Nz=16, dx=1e-3, dy=1e-3, dz=1e-3)
    ws.set_vacuum(g)
    wf = ws.Sinusoid(frequency=10e9)
    on_x0 = _driven_peak(g, GaussianBeam('x0', angle=np.pi / 2, waveform=wf,
                                         waist=5e-3, d_pml=4))
    on_x1 = _driven_peak(g, GaussianBeam('x1', angle=0.0, waveform=wf,
                                         waist=5e-3, d_pml=4))
    for d in (on_x0, on_x1):
        assert d['Ez'] > 0.0                          # E along +z on both faces
        assert d.get('Ey', 0.0) == pytest.approx(0.0)
    assert on_x0['Ez'] == pytest.approx(on_x1['Ez'])  # same peak apodization


def test_unknown_face_is_rejected():
    with pytest.raises(ValueError, match='face must be one of'):
        GaussianBeam('z2', angle=0.0, waveform=ws.Sinusoid(frequency=10e9),
                     waist=5e-3)


def test_nonpositive_waist_is_rejected():
    with pytest.raises(ValueError, match='waist must be positive'):
        GaussianBeam('z0', angle=0.0, waveform=ws.Sinusoid(frequency=10e9),
                     waist=0.0)


# ---------------------------------------------------------------------- #
# Sheet placement and the H time shift
# ---------------------------------------------------------------------- #

def test_e_sheet_lands_on_the_first_interior_cell():
    g = ws.create_grid(Nx=8, Ny=8, Nz=64, dx=1e-3, dy=1e-3, dz=1e-3)
    ws.set_vacuum(g)
    low = GaussianBeam('z0', angle=0.0, waveform=ws.Sinusoid(frequency=10e9),
                       waist=WIDE, d_pml=10)
    high = GaussianBeam('z1', angle=0.0, waveform=ws.Sinusoid(frequency=10e9),
                        waist=WIDE, d_pml=10)
    assert low._plane_index(g) == 10
    assert high._plane_index(g) == 64 - 1 - 10


def test_h_sheet_is_co_indexed_with_e():
    """The beam keeps its H sheet on E's slice."""
    g = ws.create_grid(Nx=8, Ny=8, Nz=64, dx=1e-3, dy=1e-3, dz=1e-3)
    ws.set_vacuum(g)
    gb = GaussianBeam('z0', angle=0.3, waveform=ws.Sinusoid(frequency=10e9),
                      waist=WIDE, d_pml=10)
    gb._build(g)
    k = gb._plane_index(g)
    for prof in gb._e_full.values():
        assert prof[:, :, k].any() and not np.any(np.delete(prof, k, axis=2))
    for prof in gb._h_full.values():
        assert prof[:, :, k].any() and not np.any(np.delete(prof, k, axis=2))


def test_gaussian_aperture_is_zeroed_over_the_pml_and_peaks_on_axis():
    """The sheet is a Gaussian: zero over the transverse PML slabs, unity on the
    beam axis, and 1/e a waist off-axis — the physical apodization that turns the
    flat-phase launch into a beam and keeps DC out of the PML corner."""
    d_pml, waist = 10, 8e-3           # waist = 8 cells at dx = 1 mm
    g = ws.create_grid(Nx=49, Ny=49, Nz=32, dx=1e-3, dy=1e-3, dz=1e-3)
    ws.set_vacuum(g)
    gb = GaussianBeam('z0', angle=0.0, waveform=ws.Sinusoid(frequency=10e9),
                      waist=waist, d_pml=d_pml)
    gb._build(g)
    k = gb._plane_index(g)
    sheet = gb._e_full['Ex'][:, :, k]
    # the outer d_pml cells (the transverse PML slabs) are exactly zero
    assert not sheet[:d_pml, :].any() and not sheet[-d_pml:, :].any()
    assert not sheet[:, :d_pml].any() and not sheet[:, -d_pml:].any()
    # unity on the beam axis (odd N ⇒ centre lands on a node)
    cx, cy = 49 // 2, 49 // 2
    assert sheet[cx, cy] == pytest.approx(1.0)
    # 1/e a waist (8 cells) off-axis along each transverse direction
    assert sheet[cx + 8, cy] == pytest.approx(np.exp(-1.0), rel=1e-6)
    assert sheet[cx, cy + 8] == pytest.approx(np.exp(-1.0), rel=1e-6)


def test_dc_pulse_does_not_run_away_in_the_pml_corner():
    """A unipolar (DC-containing) pulse into all-six PML stays bounded: the
    launch-sheet/transverse-PML corner cell is outside the apodized aperture, so
    it never accumulates the DC bias that previously grew without bound and
    swamped the energy monitor (findings.md Failure B)."""
    g = ws.create_grid(Nx=40, Ny=40, Nz=80, dx=1.5e-3, dy=1.5e-3, dz=1.5e-3)
    ws.set_vacuum(g)
    cpml = ws.init_cpml(g, d_pml=10)
    wf = ws.GaussianPulse.for_fmax(10e9)              # unipolar ⇒ has DC
    sim = ws.Simulation(g, cpml=cpml)
    sim.add_source(GaussianBeam('z0', 0.0, wf, waist=20e-3, d_pml=10))
    corner_peak = 0.0
    for _ in range(400):
        sim.step()
        corner_peak = max(corner_peak, abs(float(g.Ex[39, 1, 10])))
    energy = 0.5 * float(np.sum(g.eps_x * g.Ex**2 + g.eps_y * g.Ey**2 +
                                g.eps_z * g.Ez**2))
    assert corner_peak < 1.0        # the corner cell is masked out of the sheet
    assert energy < 1e4             # no unbounded growth (the bug gave ~1e8)


@pytest.mark.parametrize('face,sign', [('z0', +1.0), ('z1', -1.0)])
def test_time_shift_matches_the_launch_formula(face, sign):
    """τ = dt/2 + p·dn/(2·v_num); p = +1 into +normal, −1 into −normal."""
    g = ws.create_grid(Nx=8, Ny=8, Nz=64, dx=1e-3, dy=1e-3, dz=1e-3)
    ws.set_vacuum(g)
    freq = 15e9
    gb = GaussianBeam(face, angle=0.0, waveform=ws.Sinusoid(frequency=freq),
                      waist=WIDE, d_pml=10)
    gb._build(g)
    k = gb._plane_index(g)
    dn = float(g.dzp[k])
    v_num = numerical_velocity(C0, dn, g.dt, freq)
    assert gb._tau == pytest.approx(g.dt / 2.0 + sign * dn / (2.0 * v_num))
    assert gb.prop_sign == sign


def test_bidirectional_beam_has_no_h_sheet():
    g = ws.create_grid(Nx=8, Ny=8, Nz=64, dx=1e-3, dy=1e-3, dz=1e-3)
    ws.set_vacuum(g)
    gb = GaussianBeam('z0', angle=0.0, waveform=ws.Sinusoid(frequency=10e9),
                      waist=WIDE, d_pml=10, directional=False)
    gb._build(g)
    assert gb._h_full == {}
    assert gb._tau == 0.0


# ---------------------------------------------------------------------- #
# End-to-end directional launch (clean 2D slab)
# ---------------------------------------------------------------------- #

def _backward_rejection(face, *, angle, comp, freq=15e9, N=200, Ny=32,
                        nt=1200, d_pml=12, flip_sign=False, naive=False):
    """dB ratio of the backward to the forward launched amplitude.

    The source sits mid-domain (placed via ``d_pml``) so both sides are clean
    vacuum; the forward/backward probes are 50 cells either way, sampled after
    the wave has filled the window. A wide waist keeps the launch near-uniform
    across y so the null measures directionality, not diffraction. In-plane
    (TE_z) polarization only — the out-of-plane component is degenerate on an
    Nz=1 slice.
    """
    g = ws.create_grid(Nx=N, Ny=Ny, Nz=1, dx=1e-3, dy=1e-3, dz=1e-3)
    ws.set_vacuum(g)
    kmid = N // 2
    place = kmid if face == 'x0' else N - 1 - kmid
    gb = GaussianBeam(face, angle=angle, waveform=ws.Sinusoid(frequency=freq),
                      waist=WIDE, d_pml=place, directional=True)
    cpml = ws.init_cpml(g, d_pml=d_pml, faces=('x0', 'x1'))
    sim = ws.Simulation(g, cpml=cpml, sources=[gb], pec_faces=('y0', 'y1'))
    if flip_sign:
        gb.prop_sign = -gb.prop_sign
    gb._build(g)
    if naive:
        gb._tau = 0.0
    k0 = gb._plane_index(g)
    jc = Ny // 2
    # Forward is +x on a low face, −x on a high face.
    if face == 'x0':
        j_fwd, j_bwd = k0 + 50, k0 - 50
    else:
        j_fwd, j_bwd = k0 - 50, k0 + 50
    fwd = np.zeros(nt)
    bwd = np.zeros(nt)
    for s in range(nt):
        sim.step()
        fwd[s] = getattr(g, comp)[j_fwd, jc, 0]
        bwd[s] = getattr(g, comp)[j_bwd, jc, 0]
    dt = g.dt
    idx = np.arange(nt - 400, nt)
    ref = np.exp(-1j * 2 * np.pi * freq * idx * dt)
    amp = lambda sig: abs(np.sum(sig[idx] * ref))
    return 20.0 * np.log10(amp(bwd) / amp(fwd))


@pytest.mark.slow
@pytest.mark.parametrize('face,angle,comp', [
    ('x0', 0.0, 'Ey'),          # low face,  in-plane E along a = y
    ('x1', np.pi / 2, 'Ey'),    # high face, in-plane E along b = y
])
def test_corrected_launch_rejects_the_backward_wave(face, angle, comp):
    """The corrected pairing nulls the backward wave on both low and high faces.

    Bounds are loose relative to the ≈ -96 dB actually measured — the point is a
    deep, robust null, and that the per-face time-shift sign is what delivers it.
    """
    corrected = _backward_rejection(face, angle=angle, comp=comp)
    naive = _backward_rejection(face, angle=angle, comp=comp, naive=True)
    flipped = _backward_rejection(face, angle=angle, comp=comp, flip_sign=True)
    assert corrected < -40.0, f"{face}: backward rejection only {corrected:.1f} dB"
    assert corrected < naive - 20.0, (
        f"{face}: correction gained only {naive - corrected:.1f} dB "
        f"({naive:.1f} -> {corrected:.1f})")
    assert corrected < flipped - 20.0, (
        f"{face}: wrong-sign shift rejects {flipped:.1f} dB vs {corrected:.1f}")


@pytest.mark.slow
def test_bidirectional_launch_is_symmetric():
    """An E-only sheet has no preferred direction: forward ≈ backward (≈ 0 dB)."""
    g = ws.create_grid(Nx=200, Ny=32, Nz=1, dx=1e-3, dy=1e-3, dz=1e-3)
    ws.set_vacuum(g)
    freq, nt = 15e9, 1200
    gb = GaussianBeam('x0', angle=0.0, waveform=ws.Sinusoid(frequency=freq),
                      waist=WIDE, d_pml=100, directional=False)
    cpml = ws.init_cpml(g, d_pml=12, faces=('x0', 'x1'))
    sim = ws.Simulation(g, cpml=cpml, sources=[gb], pec_faces=('y0', 'y1'))
    fwd = np.zeros(nt)
    bwd = np.zeros(nt)
    for s in range(nt):
        sim.step()
        fwd[s] = g.Ey[150, 16, 0]
        bwd[s] = g.Ey[50, 16, 0]
    idx = np.arange(nt - 400, nt)
    ref = np.exp(-1j * 2 * np.pi * freq * idx * g.dt)
    amp = lambda sig: abs(np.sum(sig[idx] * ref))
    assert 20.0 * np.log10(amp(bwd) / amp(fwd)) == pytest.approx(0.0, abs=1.0)
