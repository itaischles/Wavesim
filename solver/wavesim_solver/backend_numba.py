"""
backend_numba.py — Numba-accelerated, multithreaded drop-in for the hot solver
functions (ROADMAP §3).

Why this exists
---------------
The pure-NumPy curl/CPML updates in update.py / pml.py are vectorised but
*single-threaded*: at representative 3D sizes the solver pegs ~1 of the machine's
cores (<10% utilisation). This module reimplements the four hot functions
(`update_H`, `update_E`, `update_H_pml`, `update_E_pml`) as explicit-loop
`@njit(parallel=True)` kernels that:

  * keep the exact Yee staggering, signs, and physical coefficients of the NumPy
    reference (it remains the validation oracle),
  * mutate the SAME NumPy arrays in place, so the wrappers are signature-compatible
    with their numpy.py / pml.py counterparts and `Simulation(backend='numba')`
    swaps them in transparently,
  * parallelise the O(N³) volume work across all cores with `prange`.

Faithfulness to the NumPy reference
-----------------------------------
Every loop nest below mirrors one NumPy slice assignment from update.py / pml.py,
with the slice bounds turned into explicit `range(...)` limits:

    grid.Hx[:, :-1, :-1] -= coef * (dEz_dy[:, :, :-1] - dEy_dz[:, :-1, :])

becomes a `prange(Nx) × range(Ny-1) × range(Nz-1)` loop computing the same
per-cell expression. A single 3D kernel subsumes the `Nz=1` fast path via an
`if Nz > 1` branch, exactly reproducing which derivative terms the slice form
drops on a 2D slice — so results are bit-identical (no parallel reductions, just
independent per-cell writes).

Lossy dielectrics
-----------------
A grid carrying conductivity dispatches to `_update_E_lossy`, which is the same
stencil with `E = Ca·E + Cb·curl H` in place of `E += (dt/eps0·eps)·curl H` (see
`wavesim_solver.loss`). It gets its own kernel for the same reason `_update_H_conformal`
does — it is the hot loop and the extra reads must not be charged to a lossless
model. The E-side CPML kernel takes a `lossy` flag instead, mirroring how the
conformal case is handled there: only six coefficients change, and duplicating
the slab bookkeeping around them would be the worse trade.

CPML psi state
--------------
The psi arrays use the SAME boundary-slab layout as pml.py (compressed along their
derivative axis to the active PML indices `sel_*`). The kernels advance them in
place — `psi = b*psi + c*dF` — and add the `dt/(MU0·mu)` / `dt/(EPS0·eps)`-scaled
correction onto the field over the same sub-range the NumPy code touches. The psi
recursion runs over the full orthogonal extent (matching NumPy) while the field
correction is restricted to the interior slice, so the carried state matches step
for step.

Parallel-write safety: each `prange` loop is over a full axis that indexes a
DISTINCT field/psi plane per iteration (no two threads write the same cell), so
`parallel=True` is race-free without atomics.
"""

import numpy as np
from numba import njit, prange

from wavesim_solver.grid import FDTDGrid
from wavesim_solver.loss import loss_coefficients
from wavesim_solver.pec import conformal_geometry, conformal_edge_eps
from wavesim_solver.pml import CPMLArrays
from wavesim_solver.constants import MU0, EPS0

# Numba folds module-level globals into the compiled kernels as constants.
_MU0 = MU0
_EPS0 = EPS0

_NJIT = dict(parallel=True, fastmath=False, cache=True)


# ====================================================================== #
# Field updates (curl)
# ====================================================================== #
@njit(**_NJIT)
def _update_H(Ex, Ey, Ez, Hx, Hy, Hz,
              mu_x, mu_y, mu_z, dt, dxp, dyp, dzp, Nx, Ny, Nz):
    # Every H derivative differences an E field sitting on an integer NODE along the
    # differenced axis, so it is divided by the PRIMARY width there, indexed by the
    # loop counter of that axis (dxp[i]/dyp[j]/dzp[k]). Mirrors update.py's
    # dyp[:-1] broadcast: the output cell index equals the diff's lower index. On a
    # uniform grid the arrays are the exact constant spacing, bit-identical to the old
    # scalar divisor.
    if Nz > 1:
        # Hx[:, :-1, :-1] -= coef * (dEz/dy - dEy/dz)
        for i in prange(Nx):
            for j in range(Ny - 1):
                for k in range(Nz - 1):
                    dEz_dy = (Ez[i, j + 1, k] - Ez[i, j, k]) / dyp[j]
                    dEy_dz = (Ey[i, j, k + 1] - Ey[i, j, k]) / dzp[k]
                    Hx[i, j, k] -= (dt / (_MU0 * mu_x[i, j, k])) * (dEz_dy - dEy_dz)

        # Hy[:-1, :, :-1] -= coef * (dEx/dz - dEz/dx)
        for i in prange(Nx - 1):
            for j in range(Ny):
                for k in range(Nz - 1):
                    dEx_dz = (Ex[i, j, k + 1] - Ex[i, j, k]) / dzp[k]
                    dEz_dx = (Ez[i + 1, j, k] - Ez[i, j, k]) / dxp[i]
                    Hy[i, j, k] -= (dt / (_MU0 * mu_y[i, j, k])) * (dEx_dz - dEz_dx)
    else:
        # Nz=1 slice fast path (z-derivatives dropped)
        for i in prange(Nx):
            for j in range(Ny - 1):
                dEz_dy = (Ez[i, j + 1, 0] - Ez[i, j, 0]) / dyp[j]
                Hx[i, j, 0] -= (dt / (_MU0 * mu_x[i, j, 0])) * dEz_dy
        for i in prange(Nx - 1):
            for j in range(Ny):
                dEz_dx = (Ez[i + 1, j, 0] - Ez[i, j, 0]) / dxp[i]
                Hy[i, j, 0] -= (dt / (_MU0 * mu_y[i, j, 0])) * (-dEz_dx)

    # Hz[:-1, :-1, :] -= coef * (dEy/dx - dEx/dy)   (identical for all Nz)
    for i in prange(Nx - 1):
        for j in range(Ny - 1):
            for k in range(Nz):
                dEy_dx = (Ey[i + 1, j, k] - Ey[i, j, k]) / dxp[i]
                dEx_dy = (Ex[i, j + 1, k] - Ex[i, j, k]) / dyp[j]
                Hz[i, j, k] -= (dt / (_MU0 * mu_z[i, j, k])) * (dEy_dx - dEx_dy)


@njit(**_NJIT)
def _update_H_conformal(Ex, Ey, Ez, Hx, Hy, Hz, mu_x, mu_y, mu_z, dt,
                        Lx, Ly, Lz, inv_Ax, inv_Ay, inv_Az, Nx, Ny, Nz):
    """Dey–Mittra Faraday: the same contour, covered parts removed.

    A **separate kernel** rather than a flag inside :func:`_update_H`, because
    this is the hot loop: the conformal form costs six extra array reads per
    face (~20–40% on the H update) and a model with no conductors must not pay
    it. The dispatch happens once, in the :func:`update_H` wrapper.

    ``E·L`` is formed inline instead of materialising the three ``E*L`` arrays
    the NumPy reference builds. Each E value is read by two contours, so that
    trades one extra multiply for three full-volume temporaries — the right way
    round for a bandwidth-bound kernel. The arithmetic grouping is otherwise
    kept identical to :func:`wavesim_solver.update._update_H_conformal` so the two
    agree to the last ULP (``tests/test_conformal_backend.py``).
    """
    if Nz > 1:
        # Hx[:, :-1, :-1] -= coef * inv_Ax * (d(Ez·Lz)/dy - d(Ey·Ly)/dz)
        for i in prange(Nx):
            for j in range(Ny - 1):
                for k in range(Nz - 1):
                    dEzL_y = Ez[i, j + 1, k] * Lz[i, j + 1, k] - Ez[i, j, k] * Lz[i, j, k]
                    dEyL_z = Ey[i, j, k + 1] * Ly[i, j, k + 1] - Ey[i, j, k] * Ly[i, j, k]
                    Hx[i, j, k] -= (dt / (_MU0 * mu_x[i, j, k])
                                    * inv_Ax[i, j, k]) * (dEzL_y - dEyL_z)

        # Hy[:-1, :, :-1] -= coef * inv_Ay * (d(Ex·Lx)/dz - d(Ez·Lz)/dx)
        for i in prange(Nx - 1):
            for j in range(Ny):
                for k in range(Nz - 1):
                    dExL_z = Ex[i, j, k + 1] * Lx[i, j, k + 1] - Ex[i, j, k] * Lx[i, j, k]
                    dEzL_x = Ez[i + 1, j, k] * Lz[i + 1, j, k] - Ez[i, j, k] * Lz[i, j, k]
                    Hy[i, j, k] -= (dt / (_MU0 * mu_y[i, j, k])
                                    * inv_Ay[i, j, k]) * (dExL_z - dEzL_x)
    else:
        for i in prange(Nx):
            for j in range(Ny - 1):
                dEzL_y = Ez[i, j + 1, 0] * Lz[i, j + 1, 0] - Ez[i, j, 0] * Lz[i, j, 0]
                Hx[i, j, 0] -= (dt / (_MU0 * mu_x[i, j, 0])
                                * inv_Ax[i, j, 0]) * dEzL_y
        for i in prange(Nx - 1):
            for j in range(Ny):
                dEzL_x = Ez[i + 1, j, 0] * Lz[i + 1, j, 0] - Ez[i, j, 0] * Lz[i, j, 0]
                Hy[i, j, 0] -= (dt / (_MU0 * mu_y[i, j, 0])
                                * inv_Ay[i, j, 0]) * (-dEzL_x)

    # Hz[:-1, :-1, :] -= coef * inv_Az * (d(Ey·Ly)/dx - d(Ex·Lx)/dy)
    for i in prange(Nx - 1):
        for j in range(Ny - 1):
            for k in range(Nz):
                dEyL_x = Ey[i + 1, j, k] * Ly[i + 1, j, k] - Ey[i, j, k] * Ly[i, j, k]
                dExL_y = Ex[i, j + 1, k] * Lx[i, j + 1, k] - Ex[i, j, k] * Lx[i, j, k]
                Hz[i, j, k] -= (dt / (_MU0 * mu_z[i, j, k])
                                * inv_Az[i, j, k]) * (dEyL_x - dExL_y)


@njit(**_NJIT)
def _update_E(Ex, Ey, Ez, Hx, Hy, Hz,
              eps_x, eps_y, eps_z, dt, dxd, dyd, dzd, Nx, Ny, Nz):
    # Every E derivative differences an H field sitting at a cell CENTRE along the
    # differenced axis, so it is divided by the DUAL width there. The updated cell
    # index is the diff's UPPER index (Hz[j]-Hz[j-1] at cell j), matching
    # update.py's dyd[:-1] broadcast where output index n uses dd[n]: here cell j
    # uses dyd[j-1] = yc[j]-yc[j-1]. Uniform grids keep the exact constant spacing
    # → bit-identical to the scalar divisor.
    if Nz > 1:
        # Ex[:, 1:, 1:] += coef * (dHz/dy - dHy/dz)
        for i in prange(Nx):
            for j in range(1, Ny):
                for k in range(1, Nz):
                    dHz_dy = (Hz[i, j, k] - Hz[i, j - 1, k]) / dyd[j - 1]
                    dHy_dz = (Hy[i, j, k] - Hy[i, j, k - 1]) / dzd[k - 1]
                    Ex[i, j, k] += (dt / (_EPS0 * eps_x[i, j, k])) * (dHz_dy - dHy_dz)

        # Ey[1:, :, 1:] += coef * (dHx/dz - dHz/dx)
        for i in prange(1, Nx):
            for j in range(Ny):
                for k in range(1, Nz):
                    dHx_dz = (Hx[i, j, k] - Hx[i, j, k - 1]) / dzd[k - 1]
                    dHz_dx = (Hz[i, j, k] - Hz[i - 1, j, k]) / dxd[i - 1]
                    Ey[i, j, k] += (dt / (_EPS0 * eps_y[i, j, k])) * (dHx_dz - dHz_dx)
    else:
        # Nz=1 slice fast path
        for i in prange(Nx):
            for j in range(1, Ny):
                dHz_dy = (Hz[i, j, 0] - Hz[i, j - 1, 0]) / dyd[j - 1]
                Ex[i, j, 0] += (dt / (_EPS0 * eps_x[i, j, 0])) * dHz_dy
        for i in prange(1, Nx):
            for j in range(Ny):
                dHz_dx = (Hz[i, j, 0] - Hz[i - 1, j, 0]) / dxd[i - 1]
                Ey[i, j, 0] += (dt / (_EPS0 * eps_y[i, j, 0])) * (-dHz_dx)

    # Ez[1:, 1:, :] += coef * (dHy/dx - dHx/dy)   (identical for all Nz)
    for i in prange(1, Nx):
        for j in range(1, Ny):
            for k in range(Nz):
                dHy_dx = (Hy[i, j, k] - Hy[i - 1, j, k]) / dxd[i - 1]
                dHx_dy = (Hx[i, j, k] - Hx[i, j - 1, k]) / dyd[j - 1]
                Ez[i, j, k] += (dt / (_EPS0 * eps_z[i, j, k])) * (dHy_dx - dHx_dy)


@njit(**_NJIT)
def _update_E_lossy(Ex, Ey, Ez, Hx, Hy, Hz,
                    Ca_x, Cb_x, Ca_y, Cb_y, Ca_z, Cb_z,
                    dxd, dyd, dzd, Nx, Ny, Nz):
    """Ampere with a conduction current: ``E = Ca·E + Cb·curl H``.

    A **separate kernel** rather than a flag inside :func:`_update_E`, for the
    same reason :func:`_update_H_conformal` is separate: this is the hot loop,
    the lossy form costs two extra full-volume array reads per component, and a
    model with no lossy material must not pay it. The dispatch happens once, in
    the :func:`update_E` wrapper.

    Every stencil, divisor and loop bound is character-for-character
    :func:`_update_E`'s; only the two coefficients differ, and they arrive
    precomputed from :mod:`wavesim_solver.loss` (so ``dt``, ``EPS0`` and ``eps`` do not
    appear here at all).
    """
    if Nz > 1:
        # Ex[:, 1:, 1:] = Ca*Ex + Cb * (dHz/dy - dHy/dz)
        for i in prange(Nx):
            for j in range(1, Ny):
                for k in range(1, Nz):
                    dHz_dy = (Hz[i, j, k] - Hz[i, j - 1, k]) / dyd[j - 1]
                    dHy_dz = (Hy[i, j, k] - Hy[i, j, k - 1]) / dzd[k - 1]
                    Ex[i, j, k] = (Ca_x[i, j, k] * Ex[i, j, k]
                                   + Cb_x[i, j, k] * (dHz_dy - dHy_dz))

        # Ey[1:, :, 1:] = Ca*Ey + Cb * (dHx/dz - dHz/dx)
        for i in prange(1, Nx):
            for j in range(Ny):
                for k in range(1, Nz):
                    dHx_dz = (Hx[i, j, k] - Hx[i, j, k - 1]) / dzd[k - 1]
                    dHz_dx = (Hz[i, j, k] - Hz[i - 1, j, k]) / dxd[i - 1]
                    Ey[i, j, k] = (Ca_y[i, j, k] * Ey[i, j, k]
                                   + Cb_y[i, j, k] * (dHx_dz - dHz_dx))
    else:
        # Nz=1 slice fast path
        for i in prange(Nx):
            for j in range(1, Ny):
                dHz_dy = (Hz[i, j, 0] - Hz[i, j - 1, 0]) / dyd[j - 1]
                Ex[i, j, 0] = Ca_x[i, j, 0] * Ex[i, j, 0] + Cb_x[i, j, 0] * dHz_dy
        for i in prange(1, Nx):
            for j in range(Ny):
                dHz_dx = (Hz[i, j, 0] - Hz[i - 1, j, 0]) / dxd[i - 1]
                Ey[i, j, 0] = (Ca_y[i, j, 0] * Ey[i, j, 0]
                               + Cb_y[i, j, 0] * (-dHz_dx))

    # Ez[1:, 1:, :] = Ca*Ez + Cb * (dHy/dx - dHx/dy)   (identical for all Nz)
    for i in prange(1, Nx):
        for j in range(1, Ny):
            for k in range(Nz):
                dHy_dx = (Hy[i, j, k] - Hy[i - 1, j, k]) / dxd[i - 1]
                dHx_dy = (Hx[i, j, k] - Hx[i, j - 1, k]) / dyd[j - 1]
                Ez[i, j, k] = (Ca_z[i, j, k] * Ez[i, j, k]
                               + Cb_z[i, j, k] * (dHy_dx - dHx_dy))


# ====================================================================== #
# CPML corrections
# ====================================================================== #
@njit(**_NJIT)
def _update_H_pml(Ex, Ey, Ez, Hx, Hy, Hz, mu_x, mu_y, mu_z,
                  dt, dxp, dyp, dzp, Nx, Ny, Nz,
                  sx, sy, sz, bxH, cxH, byH, cyH, bzH, czH,
                  psi_Ez_y, psi_Ey_z, psi_Ex_z, psi_Ez_x, psi_Ey_x, psi_Ex_y,
                  conformal, Lx, Ly, Lz, inv_Ax, inv_Ay, inv_Az):
    # dxp/dyp/dzp are the PRIMARY widths sampled at the slab indices (per-slab, in
    # sel_*H order), so they index by the slab counter p — matching update_H's
    # per-cell primary divisor. On a uniform grid they are the constant PML spacing.
    #
    # The (b, c) coefficients, by contrast, are full slabs shaped exactly like the
    # psi they drive — sigma_max is material-aware per cell (see wavesim_solver.pml) — so
    # they are indexed with the same triple as psi, never by p alone.
    #
    # Conformal PEC (see wavesim_solver.pml.update_H_pml): only the SIX derivatives
    # change, from ``(hi - lo)/dp`` to ``(hi·L_hi - lo·L_lo)·inv_A``; the psi
    # recursion, the signs and the dt/(MU0·mu) correction are untouched. Unlike
    # the interior kernel this branches on a flag instead of getting its own
    # copy — the branch is hoisted out of every innermost loop so a staircase
    # run pays nothing for it, and duplicating 100 lines of slab bookkeeping to
    # vary six of them would be the worse trade. When ``conformal`` is False the
    # L / inv_A arguments are empty arrays and are never indexed.
    n_xH = sx.shape[0]
    n_yH = sy.shape[0]
    n_zH = sz.shape[0]

    # ---------- Hx: -psi_Ez_y (y axis), +psi_Ey_z (z axis) ----------
    # psi_Ez_y[i, p, k], j = sy[p]; recursion over full (i, k); correct Hx[:, sy, :-1]
    for i in prange(Nx):
        for p in range(n_yH):
            j = sy[p]
            if conformal:
                for k in range(Nz):
                    dEz_dy = (Ez[i, j + 1, k] * Lz[i, j + 1, k]
                              - Ez[i, j, k] * Lz[i, j, k]) * inv_Ax[i, j, k]
                    psi_Ez_y[i, p, k] = (byH[i, p, k] * psi_Ez_y[i, p, k]
                                         + cyH[i, p, k] * dEz_dy)
                continue
            for k in range(Nz):
                dEz_dy = (Ez[i, j + 1, k] - Ez[i, j, k]) / dyp[p]
                psi_Ez_y[i, p, k] = (byH[i, p, k] * psi_Ez_y[i, p, k]
                                     + cyH[i, p, k] * dEz_dy)
    if Nz > 1:
        for i in prange(Nx):
            for p in range(n_yH):
                j = sy[p]
                for k in range(Nz - 1):
                    Hx[i, j, k] -= (dt / (_MU0 * mu_x[i, j, k])) * psi_Ez_y[i, p, k]
        # psi_Ey_z[i, j, p], k = sz[p]; correct Hx[:, :-1, sz]
        for i in prange(Nx):
            for j in range(Ny):
                if conformal:
                    for p in range(n_zH):
                        k = sz[p]
                        dEy_dz = (Ey[i, j, k + 1] * Ly[i, j, k + 1]
                                  - Ey[i, j, k] * Ly[i, j, k]) * inv_Ax[i, j, k]
                        psi_Ey_z[i, j, p] = (bzH[i, j, p] * psi_Ey_z[i, j, p]
                                             + czH[i, j, p] * dEy_dz)
                    continue
                for p in range(n_zH):
                    k = sz[p]
                    dEy_dz = (Ey[i, j, k + 1] - Ey[i, j, k]) / dzp[p]
                    psi_Ey_z[i, j, p] = (bzH[i, j, p] * psi_Ey_z[i, j, p]
                                         + czH[i, j, p] * dEy_dz)
        for i in prange(Nx):
            for j in range(Ny - 1):
                for p in range(n_zH):
                    k = sz[p]
                    Hx[i, j, k] += (dt / (_MU0 * mu_x[i, j, k])) * psi_Ey_z[i, j, p]
    else:
        for i in prange(Nx):
            for p in range(n_yH):
                j = sy[p]
                Hx[i, j, 0] -= (dt / (_MU0 * mu_x[i, j, 0])) * psi_Ez_y[i, p, 0]

    # ---------- Hy: +psi_Ez_x (x axis), -psi_Ex_z (z axis) ----------
    # psi_Ez_x[p, j, k], i = sx[p]; correct Hy[sx, :, :-1]
    for j in prange(Ny):
        for p in range(n_xH):
            i = sx[p]
            if conformal:
                for k in range(Nz):
                    dEz_dx = (Ez[i + 1, j, k] * Lz[i + 1, j, k]
                              - Ez[i, j, k] * Lz[i, j, k]) * inv_Ay[i, j, k]
                    psi_Ez_x[p, j, k] = (bxH[p, j, k] * psi_Ez_x[p, j, k]
                                         + cxH[p, j, k] * dEz_dx)
                continue
            for k in range(Nz):
                dEz_dx = (Ez[i + 1, j, k] - Ez[i, j, k]) / dxp[p]
                psi_Ez_x[p, j, k] = (bxH[p, j, k] * psi_Ez_x[p, j, k]
                                     + cxH[p, j, k] * dEz_dx)
    if Nz > 1:
        for j in prange(Ny):
            for p in range(n_xH):
                i = sx[p]
                for k in range(Nz - 1):
                    Hy[i, j, k] += (dt / (_MU0 * mu_y[i, j, k])) * psi_Ez_x[p, j, k]
        # psi_Ex_z[i, j, p], k = sz[p]; correct Hy[:-1, :, sz]
        for i in prange(Nx):
            for j in range(Ny):
                if conformal:
                    for p in range(n_zH):
                        k = sz[p]
                        dEx_dz = (Ex[i, j, k + 1] * Lx[i, j, k + 1]
                                  - Ex[i, j, k] * Lx[i, j, k]) * inv_Ay[i, j, k]
                        psi_Ex_z[i, j, p] = (bzH[i, j, p] * psi_Ex_z[i, j, p]
                                             + czH[i, j, p] * dEx_dz)
                    continue
                for p in range(n_zH):
                    k = sz[p]
                    dEx_dz = (Ex[i, j, k + 1] - Ex[i, j, k]) / dzp[p]
                    psi_Ex_z[i, j, p] = (bzH[i, j, p] * psi_Ex_z[i, j, p]
                                         + czH[i, j, p] * dEx_dz)
        for i in prange(Nx - 1):
            for j in range(Ny):
                for p in range(n_zH):
                    k = sz[p]
                    Hy[i, j, k] -= (dt / (_MU0 * mu_y[i, j, k])) * psi_Ex_z[i, j, p]
    else:
        for j in prange(Ny):
            for p in range(n_xH):
                i = sx[p]
                Hy[i, j, 0] += (dt / (_MU0 * mu_y[i, j, 0])) * psi_Ez_x[p, j, 0]

    # ---------- Hz: -psi_Ey_x (x axis), +psi_Ex_y (y axis) ----------
    # psi_Ey_x[p, j, k], i = sx[p]; correct Hz[sx, :-1, :]
    for j in prange(Ny):
        for p in range(n_xH):
            i = sx[p]
            if conformal:
                for k in range(Nz):
                    dEy_dx = (Ey[i + 1, j, k] * Ly[i + 1, j, k]
                              - Ey[i, j, k] * Ly[i, j, k]) * inv_Az[i, j, k]
                    psi_Ey_x[p, j, k] = (bxH[p, j, k] * psi_Ey_x[p, j, k]
                                         + cxH[p, j, k] * dEy_dx)
                continue
            for k in range(Nz):
                dEy_dx = (Ey[i + 1, j, k] - Ey[i, j, k]) / dxp[p]
                psi_Ey_x[p, j, k] = (bxH[p, j, k] * psi_Ey_x[p, j, k]
                                     + cxH[p, j, k] * dEy_dx)
    for j in prange(Ny - 1):
        for p in range(n_xH):
            i = sx[p]
            for k in range(Nz):
                Hz[i, j, k] -= (dt / (_MU0 * mu_z[i, j, k])) * psi_Ey_x[p, j, k]
    # psi_Ex_y[i, p, k], j = sy[p]; correct Hz[:-1, sy, :]
    for i in prange(Nx):
        for p in range(n_yH):
            j = sy[p]
            if conformal:
                for k in range(Nz):
                    dEx_dy = (Ex[i, j + 1, k] * Lx[i, j + 1, k]
                              - Ex[i, j, k] * Lx[i, j, k]) * inv_Az[i, j, k]
                    psi_Ex_y[i, p, k] = (byH[i, p, k] * psi_Ex_y[i, p, k]
                                         + cyH[i, p, k] * dEx_dy)
                continue
            for k in range(Nz):
                dEx_dy = (Ex[i, j + 1, k] - Ex[i, j, k]) / dyp[p]
                psi_Ex_y[i, p, k] = (byH[i, p, k] * psi_Ex_y[i, p, k]
                                     + cyH[i, p, k] * dEx_dy)
    for i in prange(Nx - 1):
        for p in range(n_yH):
            j = sy[p]
            for k in range(Nz):
                Hz[i, j, k] += (dt / (_MU0 * mu_z[i, j, k])) * psi_Ex_y[i, p, k]


@njit(**_NJIT)
def _update_E_pml(Ex, Ey, Ez, Hx, Hy, Hz, eps_x, eps_y, eps_z,
                  dt, dxd, dyd, dzd, Nx, Ny, Nz,
                  sx, sy, sz, bxE, cxE, byE, cyE, bzE, czE,
                  psi_Hz_y, psi_Hy_z, psi_Hx_z, psi_Hz_x, psi_Hy_x, psi_Hx_y,
                  lossy, Cb_x, Cb_y, Cb_z):
    # dxd/dyd/dzd are the DUAL widths sampled at sel_* - 1 (per-slab, in sel_*E
    # order), so they index by the slab counter p — matching update_E's per-cell
    # dual divisor. On a uniform grid they are the constant PML spacing. The
    # (b, c) coefficients are full slabs shaped like their psi and indexed with
    # the same triple — sigma_max is material-aware per cell (see wavesim_solver.pml).
    #
    # Lossy dielectrics (see wavesim_solver.pml.update_E_pml): the psi recursion, the
    # signs and the slab bookkeeping are all untouched; only the SIX correction
    # coefficients change, from dt/(EPS0·eps) to Cb. Like the conformal flag in
    # _update_H_pml this branches instead of getting its own copy — the branch is
    # loop-invariant and hoists out, so a lossless run pays nothing, and
    # duplicating the slab bookkeeping to vary six coefficients would be the
    # worse trade. When ``lossy`` is False the Cb arrays are empty and never
    # indexed.
    n_xE = sx.shape[0]
    n_yE = sy.shape[0]
    n_zE = sz.shape[0]

    # ---------- Ex: +psi_Hz_y (y axis), -psi_Hy_z (z axis) ----------
    # psi_Hz_y[i, p, k], j = sy[p]; correct Ex[:, sy, 1:]
    for i in prange(Nx):
        for p in range(n_yE):
            j = sy[p]
            for k in range(Nz):
                dHz_dy = (Hz[i, j, k] - Hz[i, j - 1, k]) / dyd[p]
                psi_Hz_y[i, p, k] = (byE[i, p, k] * psi_Hz_y[i, p, k]
                                     + cyE[i, p, k] * dHz_dy)
    if Nz > 1:
        for i in prange(Nx):
            for p in range(n_yE):
                j = sy[p]
                if lossy:
                    for k in range(1, Nz):
                        Ex[i, j, k] += Cb_x[i, j, k] * psi_Hz_y[i, p, k]
                    continue
                for k in range(1, Nz):
                    Ex[i, j, k] += (dt / (_EPS0 * eps_x[i, j, k])) * psi_Hz_y[i, p, k]
        # psi_Hy_z[i, j, p], k = sz[p]; correct Ex[:, 1:, sz]
        for i in prange(Nx):
            for j in range(Ny):
                for p in range(n_zE):
                    k = sz[p]
                    dHy_dz = (Hy[i, j, k] - Hy[i, j, k - 1]) / dzd[p]
                    psi_Hy_z[i, j, p] = (bzE[i, j, p] * psi_Hy_z[i, j, p]
                                         + czE[i, j, p] * dHy_dz)
        for i in prange(Nx):
            for j in range(1, Ny):
                if lossy:
                    for p in range(n_zE):
                        k = sz[p]
                        Ex[i, j, k] -= Cb_x[i, j, k] * psi_Hy_z[i, j, p]
                    continue
                for p in range(n_zE):
                    k = sz[p]
                    Ex[i, j, k] -= (dt / (_EPS0 * eps_x[i, j, k])) * psi_Hy_z[i, j, p]
    else:
        for i in prange(Nx):
            for p in range(n_yE):
                j = sy[p]
                if lossy:
                    Ex[i, j, 0] += Cb_x[i, j, 0] * psi_Hz_y[i, p, 0]
                else:
                    Ex[i, j, 0] += (dt / (_EPS0 * eps_x[i, j, 0])) * psi_Hz_y[i, p, 0]

    # ---------- Ey: -psi_Hz_x (x axis), +psi_Hx_z (z axis) ----------
    # psi_Hz_x[p, j, k], i = sx[p]; correct Ey[sx, :, 1:]
    for j in prange(Ny):
        for p in range(n_xE):
            i = sx[p]
            for k in range(Nz):
                dHz_dx = (Hz[i, j, k] - Hz[i - 1, j, k]) / dxd[p]
                psi_Hz_x[p, j, k] = (bxE[p, j, k] * psi_Hz_x[p, j, k]
                                     + cxE[p, j, k] * dHz_dx)
    if Nz > 1:
        for j in prange(Ny):
            for p in range(n_xE):
                i = sx[p]
                if lossy:
                    for k in range(1, Nz):
                        Ey[i, j, k] -= Cb_y[i, j, k] * psi_Hz_x[p, j, k]
                    continue
                for k in range(1, Nz):
                    Ey[i, j, k] -= (dt / (_EPS0 * eps_y[i, j, k])) * psi_Hz_x[p, j, k]
        # psi_Hx_z[i, j, p], k = sz[p]; correct Ey[1:, :, sz]
        for i in prange(Nx):
            for j in range(Ny):
                for p in range(n_zE):
                    k = sz[p]
                    dHx_dz = (Hx[i, j, k] - Hx[i, j, k - 1]) / dzd[p]
                    psi_Hx_z[i, j, p] = (bzE[i, j, p] * psi_Hx_z[i, j, p]
                                         + czE[i, j, p] * dHx_dz)
        for i in prange(1, Nx):
            for j in range(Ny):
                if lossy:
                    for p in range(n_zE):
                        k = sz[p]
                        Ey[i, j, k] += Cb_y[i, j, k] * psi_Hx_z[i, j, p]
                    continue
                for p in range(n_zE):
                    k = sz[p]
                    Ey[i, j, k] += (dt / (_EPS0 * eps_y[i, j, k])) * psi_Hx_z[i, j, p]
    else:
        for j in prange(Ny):
            for p in range(n_xE):
                i = sx[p]
                if lossy:
                    Ey[i, j, 0] -= Cb_y[i, j, 0] * psi_Hz_x[p, j, 0]
                else:
                    Ey[i, j, 0] -= (dt / (_EPS0 * eps_y[i, j, 0])) * psi_Hz_x[p, j, 0]

    # ---------- Ez: +psi_Hy_x (x axis), -psi_Hx_y (y axis) ----------
    # psi_Hy_x[p, j, k], i = sx[p]; correct Ez[sx, 1:, :]
    for j in prange(Ny):
        for p in range(n_xE):
            i = sx[p]
            for k in range(Nz):
                dHy_dx = (Hy[i, j, k] - Hy[i - 1, j, k]) / dxd[p]
                psi_Hy_x[p, j, k] = (bxE[p, j, k] * psi_Hy_x[p, j, k]
                                     + cxE[p, j, k] * dHy_dx)
    for j in prange(1, Ny):
        for p in range(n_xE):
            i = sx[p]
            if lossy:
                for k in range(Nz):
                    Ez[i, j, k] += Cb_z[i, j, k] * psi_Hy_x[p, j, k]
                continue
            for k in range(Nz):
                Ez[i, j, k] += (dt / (_EPS0 * eps_z[i, j, k])) * psi_Hy_x[p, j, k]
    # psi_Hx_y[i, p, k], j = sy[p]; correct Ez[1:, sy, :]
    for i in prange(Nx):
        for p in range(n_yE):
            j = sy[p]
            for k in range(Nz):
                dHx_dy = (Hx[i, j, k] - Hx[i, j - 1, k]) / dyd[p]
                psi_Hx_y[i, p, k] = (byE[i, p, k] * psi_Hx_y[i, p, k]
                                     + cyE[i, p, k] * dHx_dy)
    for i in prange(1, Nx):
        for p in range(n_yE):
            j = sy[p]
            if lossy:
                for k in range(Nz):
                    Ez[i, j, k] -= Cb_z[i, j, k] * psi_Hx_y[i, p, k]
                continue
            for k in range(Nz):
                Ez[i, j, k] -= (dt / (_EPS0 * eps_z[i, j, k])) * psi_Hx_y[i, p, k]


# ====================================================================== #
# Thin wrappers — signature-compatible with update.py / pml.py
# ====================================================================== #
_NO_ARRAY = np.zeros((0, 0, 0))     # placeholder for the unused conformal args


def update_H(grid: FDTDGrid) -> FDTDGrid:
    """Numba-accelerated drop-in for :func:`wavesim_solver.update.update_H`.

    Dispatches to the cut-cell kernel when the grid carries conformal geometry,
    exactly as the NumPy reference does — the two must not diverge, or E and H
    see different conductors and the run is wrong rather than merely inaccurate.
    """
    if grid.is_conformal:
        g = conformal_geometry(grid)
        _update_H_conformal(grid.Ex, grid.Ey, grid.Ez, grid.Hx, grid.Hy, grid.Hz,
                            grid.mu_x, grid.mu_y, grid.mu_z, grid.dt,
                            g.Lx, g.Ly, g.Lz, g.inv_Ax, g.inv_Ay, g.inv_Az,
                            grid.Nx, grid.Ny, grid.Nz)
        return grid
    _update_H(grid.Ex, grid.Ey, grid.Ez, grid.Hx, grid.Hy, grid.Hz,
              grid.mu_x, grid.mu_y, grid.mu_z,
              grid.dt, grid.dxp, grid.dyp, grid.dzp, grid.Nx, grid.Ny, grid.Nz)
    return grid


def update_E(grid: FDTDGrid) -> FDTDGrid:
    """Numba-accelerated drop-in for :func:`wavesim_solver.update.update_E`.

    Dispatches to the two-coefficient kernel when the grid carries conductivity,
    exactly as the NumPy reference does — the two must not diverge, or the same
    model damps differently depending on which backend ran it.
    """
    if grid.is_lossy:
        c = loss_coefficients(grid)
        _update_E_lossy(grid.Ex, grid.Ey, grid.Ez, grid.Hx, grid.Hy, grid.Hz,
                        c.Ca_x, c.Cb_x, c.Ca_y, c.Cb_y, c.Ca_z, c.Cb_z,
                        grid.dxd, grid.dyd, grid.dzd,
                        grid.Nx, grid.Ny, grid.Nz)
        return grid
    _update_E(grid.Ex, grid.Ey, grid.Ez, grid.Hx, grid.Hy, grid.Hz,
              *conformal_edge_eps(grid),
              grid.dt, grid.dxd, grid.dyd, grid.dzd, grid.Nx, grid.Ny, grid.Nz)
    return grid


def _ravel(a):
    """Slab spacing arrays are stored reshaped to broadcast; the kernels want them
    as 1D in slab order, which ravel() recovers (C-order over a singleton -> n ->
    singleton reshape). The (b, c) coefficients are NOT among them: they carry a
    per-cell material scaling and go to the kernels shaped like their psi."""
    return np.ascontiguousarray(a).ravel()


def update_H_pml(grid: FDTDGrid, cpml: CPMLArrays) -> tuple[FDTDGrid, CPMLArrays]:
    """Numba-accelerated drop-in for :func:`wavesim_solver.pml.update_H_pml`."""
    _update_H_pml(
        grid.Ex, grid.Ey, grid.Ez, grid.Hx, grid.Hy, grid.Hz,
        grid.mu_x, grid.mu_y, grid.mu_z,
        grid.dt, _ravel(cpml.dxp_sH), _ravel(cpml.dyp_sH), _ravel(cpml.dzp_sH),
        grid.Nx, grid.Ny, grid.Nz,
        cpml.sel_xH, cpml.sel_yH, cpml.sel_zH,
        cpml.bxH_s, cpml.cxH_s,
        cpml.byH_s, cpml.cyH_s,
        cpml.bzH_s, cpml.czH_s,
        cpml.psi_Ez_y, cpml.psi_Ey_z, cpml.psi_Ex_z,
        cpml.psi_Ez_x, cpml.psi_Ey_x, cpml.psi_Ex_y,
        *_conformal_pml_args(grid))
    return grid, cpml


def _conformal_pml_args(grid: FDTDGrid):
    """``(conformal, Lx, Ly, Lz, inv_Ax, inv_Ay, inv_Az)`` for the PML kernel.

    A conductor may cross the absorbing shell, and staircasing it there while
    the interior is conformal would put a geometry step right at the absorber —
    itself a reflection source. The placeholders keep the kernel's Numba
    signature (and so its cached compilation) identical in both cases.
    """
    if not grid.is_conformal:
        return (False,) + (_NO_ARRAY,) * 6
    g = conformal_geometry(grid)
    return True, g.Lx, g.Ly, g.Lz, g.inv_Ax, g.inv_Ay, g.inv_Az


def update_E_pml(grid: FDTDGrid, cpml: CPMLArrays) -> tuple[FDTDGrid, CPMLArrays]:
    """Numba-accelerated drop-in for :func:`wavesim_solver.pml.update_E_pml`."""
    _update_E_pml(
        grid.Ex, grid.Ey, grid.Ez, grid.Hx, grid.Hy, grid.Hz,
        *conformal_edge_eps(grid),
        grid.dt, _ravel(cpml.dxd_sE), _ravel(cpml.dyd_sE), _ravel(cpml.dzd_sE),
        grid.Nx, grid.Ny, grid.Nz,
        cpml.sel_xE, cpml.sel_yE, cpml.sel_zE,
        cpml.bxE_s, cpml.cxE_s,
        cpml.byE_s, cpml.cyE_s,
        cpml.bzE_s, cpml.czE_s,
        cpml.psi_Hz_y, cpml.psi_Hy_z, cpml.psi_Hx_z,
        cpml.psi_Hz_x, cpml.psi_Hy_x, cpml.psi_Hx_y,
        *_lossy_pml_args(grid))
    return grid, cpml


def _lossy_pml_args(grid: FDTDGrid):
    """``(lossy, Cb_x, Cb_y, Cb_z)`` for the E-side PML kernel.

    A lossy dielectric may run straight into the absorbing shell — a lossy
    substrate terminated by the PML is the ordinary case, not an exotic one — so
    the correction there needs the same Cb the interior uses. The placeholders
    keep the kernel's Numba signature (and so its cached compilation) identical
    in both cases.
    """
    if not grid.is_lossy:
        return (False,) + (_NO_ARRAY,) * 3
    c = loss_coefficients(grid)
    return True, c.Cb_x, c.Cb_y, c.Cb_z
