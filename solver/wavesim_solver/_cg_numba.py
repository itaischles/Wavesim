"""Fused, multithreaded Jacobi-preconditioned CG for the static solvers.

The same algorithm as ``scipy.sparse.linalg.cg`` with a Jacobi
preconditioner: same iterates in exact arithmetic, same stopping test
(``||r|| <= rtol·||b||`` on the recursively updated residual), so the same
iteration count. It is faster for two measured reasons, on the 1.7M-unknown
three-ring inductor (Jacobi-CG, 1391 iterations at rtol 1e-10):

* scipy spends half of each iteration (~45 of 94 ms) allocating fresh
  vectors for ``x + a·p`` and friends. Here the vector updates are fused
  into two in-place passes.
* scipy's sparse matvec is single-threaded. Here it runs on all of numba's
  threads. It is memory-bandwidth bound, so the gain flattens past ~4
  threads (measured 30.9 ms/iteration at 4, 26.3 at 12).

Whole solve: 131 s with scipy, 36.5 s here, the same 1391 iterations to the
same residual.

The operator is ``A + Mgᵀ diag(τ) Mg`` with ``Mg`` a handful of dense-ish
rows kept factored (see ``wavesim_solver.magnetostatics._GaugedOperator``); pass
``Mg=None`` for a plain sparse ``A``.

Imported lazily: numba stays an optional dependency, and callers fall back
to scipy when it is missing.
"""
from __future__ import annotations

import time

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def _csr_matvec(indptr, indices, data, x, y):
    for i in prange(indptr.size - 1):
        s = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            s += data[k] * x[indices[k]]
        y[i] = s


@njit(cache=True)
def _lowrank_add(gptr, gidx, gval, tau, x, y):
    """``y += Mgᵀ diag(τ) Mg x`` for a CSR ``Mg`` with few rows."""
    for g in range(gptr.size - 1):
        s = 0.0
        for k in range(gptr[g], gptr[g + 1]):
            s += gval[k] * x[gidx[k]]
        s *= tau[g]
        for k in range(gptr[g], gptr[g + 1]):
            y[gidx[k]] += gval[k] * s


@njit(parallel=True, cache=True)
def _update_x_r_z(x, r, z, p, q, alpha, dinv):
    """``x += α p``, ``r −= α q``, ``z = r / d``; returns ``(r·z, r·r)``."""
    rz = 0.0
    rr = 0.0
    for i in prange(x.size):
        x[i] += alpha * p[i]
        ri = r[i] - alpha * q[i]
        r[i] = ri
        zi = dinv[i] * ri
        z[i] = zi
        rz += ri * zi
        rr += ri * ri
    return rz, rr


@njit(parallel=True, cache=True)
def _update_p(p, z, beta):
    for i in prange(p.size):
        p[i] = z[i] + beta * p[i]


@njit(parallel=True, cache=True)
def _dot(a, b):
    s = 0.0
    for i in prange(a.size):
        s += a[i] * b[i]
    return s


def jacobi_cg(A, b, rtol, maxiter=None, Mg=None, tau=None, diagonal=None,
              progress=None, progress_interval=0.5):
    """Solve ``(A + Mgᵀ diag(τ) Mg) x = b``; returns ``(x, iterations)``.

    ``diagonal`` is the operator's diagonal (the Jacobi preconditioner),
    defaulting to ``A``'s. ``maxiter`` defaults to ``10·n`` as in scipy.
    ``progress(fraction)`` follows the convention of
    ``wavesim_solver.electrostatics._linear_solve``: the log10 distance covered from
    ``||b||`` to ``rtol·||b||``, never stepping back, at most every
    ``progress_interval`` seconds. Raises ``RuntimeError`` on
    non-convergence, as that function does.
    """
    A = A.tocsr()
    b = np.ascontiguousarray(b, dtype=np.float64)
    n = b.size
    if maxiter is None:
        maxiter = 10 * n
    d = A.diagonal() if diagonal is None else np.asarray(diagonal, np.float64)
    dinv = 1.0 / d
    if Mg is not None and Mg.shape[0]:
        Mg = Mg.tocsr()
        g_ptr, g_idx, g_val = Mg.indptr, Mg.indices, Mg.data
        tau = np.ascontiguousarray(tau, dtype=np.float64)
    else:
        g_ptr = None

    if progress is not None:
        progress(0.0)
    x = np.zeros(n)
    b_norm = float(np.sqrt(_dot(b, b)))
    if b_norm == 0.0:
        return x, 0
    r = b.copy()
    z = dinv * r
    p = z.copy()
    q = np.empty(n)
    rz = _dot(r, z)
    target = rtol * b_norm
    span = -np.log10(rtol) if 0.0 < rtol < 1.0 else 0.0
    best, last = 0.0, time.perf_counter()

    for it in range(1, maxiter + 1):
        _csr_matvec(A.indptr, A.indices, A.data, p, q)
        if g_ptr is not None:
            _lowrank_add(g_ptr, g_idx, g_val, tau, p, q)
        pq = _dot(p, q)
        if not pq > 0.0:
            raise RuntimeError(
                f"conjugate gradients broke down at iteration {it} "
                f"(pᵀAp = {pq:g}); the operator is not positive definite")
        rz_new, rr = _update_x_r_z(x, r, z, p, q, rz / pq, dinv)
        r_norm = np.sqrt(rr)
        if r_norm <= target:
            return x, it
        if progress is not None and span > 0.0:
            now = time.perf_counter()
            if now - last >= progress_interval:
                last = now
                frac = min(1.0, max(0.0, np.log10(b_norm / r_norm) / span))
                if frac > best:
                    best = frac
                    progress(frac)
        _update_p(p, z, rz_new / rz)
        rz = rz_new
    raise RuntimeError(
        f"conjugate gradients did not converge in {maxiter} iterations "
        f"(requested rtol={rtol:g}). Raise maxiter, relax rtol, or use "
        f"method='direct' if the problem is small enough.")
