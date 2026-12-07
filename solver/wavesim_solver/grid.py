"""
grid.py — FDTDGrid dataclass and construction helpers.

The FDTDGrid is the central state object passed to every function in the
FDTD engine. All field and material data live here.

Design decisions:
- All arrays are full 3D: shape (Nx, Ny, Nz), even for Nz=1 slices.
- dt is always computed from the full 3D CFL condition (correct for Nz>1 too).
- Material arrays are split into x/y/z components to support future
  anisotropic materials.

Non-uniform (rectilinear) grid
------------------------------------------------------------------------------
The grid is now **rectilinear**: cell widths may vary per-axis, per-index. The
geometric source of truth is the node-coordinate array per axis (``x``/``y``/``z``,
strictly increasing, length ``N+1`` for ``N`` cells) — this is where the future
snapping / mesh generator will write.

From the coordinates we precompute two 1-D spacing arrays per axis:

- **primary widths** ``dxp[i] = x[i+1] - x[i]``  (length ``N``) — the denominator
  for every ``update_H`` derivative, because every E field the H curl differences
  sits on an integer *node* along the differenced axis (``Ez[i,j,k]`` is at
  ``y[j]``). Equivalently: the Faraday contour of an H face is bounded by nodes,
  so its sides are primary widths and its area is ``dxp[i]·dyp[j]``.
- **dual widths** ``dxd[i] = (dxp[i] + dxp[i+1]) / 2``  (length ``N``, the last
  entry replicates ``dxp[-1]`` as boundary padding, and is never read) — the
  denominator for every ``update_E`` derivative, because every H field the E curl
  differences sits at a cell *centre* (``Hz[i,j,k]`` is at ``yc[j]``, so
  ``Hz[j] - Hz[j-1]`` spans ``yc[j] - yc[j-1] = dyd[j-1]``).

These two were originally assigned the other way round. Uniform grids hide the
difference exactly (``dxp == dxd`` to the last ULP), but on a graded mesh the
inverted pairing costs an order of accuracy: measured on a smoothly graded 1D
cavity, interior truncation error converged at order 0.96 and the lowest
eigenfrequency at 1.03, against 2.00 for both with the pairing above. A stability
check does not catch it — the leapfrog amplification matrix has ``max|λ| = 1`` for
either pairing, since both conserve energy under *some* diagonal inner product.
See ``tests/test_grid_spacing_order.py``.

Center (half-node) coordinates ``xc[i] = (x[i] + x[i+1]) / 2`` are stored for
index lookups and the PML.

**Uniform grids reproduce today's results bit-for-bit.** ``create_grid`` builds
the spacing arrays as exact constants (``np.full(N, ds)``) rather than by
subtracting node coordinates, so ``dxp == dxd == ds`` to the last ULP and dt /
the update coefficients are byte-identical to the pre-rehaul scalar path. The
scalar ``dx``/``dy``/``dz`` fields are retained for backward compatibility: on a
uniform grid they equal the spacing exactly; on a non-uniform grid they hold the
*minimum* width per axis and must **not** be used for per-cell math — use the
spacing arrays / :meth:`FDTDGrid.cell_volume` instead.
"""

from dataclasses import dataclass, field
import numpy as np
from wavesim_solver.constants import C0

# Conservative 3D CFL stability factor (Taflove eq. 4.78).
_CFL = 0.99


@dataclass
class FDTDGrid:
    # ------------------------------------------------------------------ #
    # Field arrays — shape (Nx, Ny, Nz) always
    # ------------------------------------------------------------------ #
    Ex: np.ndarray
    Ey: np.ndarray
    Ez: np.ndarray
    Hx: np.ndarray
    Hy: np.ndarray
    Hz: np.ndarray

    # ------------------------------------------------------------------ #
    # Material arrays — shape (Nx, Ny, Nz)
    # Stored as separate x/y/z tensors for future anisotropic support.
    # eps_x is the permittivity seen by Ex, etc.
    # ------------------------------------------------------------------ #
    eps_x: np.ndarray   # relative permittivity seen by Ex
    eps_y: np.ndarray
    eps_z: np.ndarray
    mu_x: np.ndarray    # relative permeability seen by Hx
    mu_y: np.ndarray
    mu_z: np.ndarray

    # ------------------------------------------------------------------ #
    # Grid spacing (metres) — scalar, retained for backward compatibility.
    # Uniform grid: equals the (constant) spacing exactly.
    # Non-uniform grid: the MINIMUM width per axis — do not use for per-cell
    # math; use the spacing arrays (dxp/dxd …) or cell_volume() instead.
    # ------------------------------------------------------------------ #
    dx: float
    dy: float
    dz: float
    dt: float           # Computed from CFL condition — do not set manually

    # ------------------------------------------------------------------ #
    # Domain size (stored for convenience — derived from array shapes)
    # ------------------------------------------------------------------ #
    Nx: int
    Ny: int
    Nz: int

    # ------------------------------------------------------------------ #
    # Node coordinates (metres) — strictly increasing, length N+1 per axis.
    # Geometric source of truth; the future snapping/mesh generator writes here.
    # ------------------------------------------------------------------ #
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray

    # ------------------------------------------------------------------ #
    # Per-axis spacing arrays (metres), length N per axis. Broadcast-ready for
    # the hot loops (NumPy oracle indexes with [None,:,None]; the Numba kernel
    # indexes by loop counter).
    #   dxp/dyp/dzp : primary widths  — denominators for update_H
    #   dxd/dyd/dzd : dual widths      — denominators for update_E
    # (as the module docstring derives; these two labels were swapped here.)
    # ------------------------------------------------------------------ #
    dxp: np.ndarray
    dyp: np.ndarray
    dzp: np.ndarray
    dxd: np.ndarray
    dyd: np.ndarray
    dzd: np.ndarray

    # ------------------------------------------------------------------ #
    # Cell-center (half-node) coordinates (metres), length N per axis.
    # ------------------------------------------------------------------ #
    xc: np.ndarray
    yc: np.ndarray
    zc: np.ndarray

    # ------------------------------------------------------------------ #
    # Electric conductivity (S/m) — shape (Nx, Ny, Nz), same staggering as eps.
    # ``sigma_x`` is the conductivity seen by Ex, etc.
    #
    # ``None`` (the default) means lossless, and is not the same thing as an
    # all-zero array: it selects the one-coefficient E update, which cannot
    # differ from the pre-loss solver because it is the same code. (All-zero
    # arrays take the lossy path and give bit-identical results anyway — see
    # :mod:`wavesim_solver.loss` — but they cost three array reads per E component.)
    #
    # All three are set together or not at all. Lossy DIELECTRICS only: a good
    # conductor belongs in ``pec_mask``, and where the two overlap PEC wins,
    # since ``apply_pec_mask`` zeroes E after the update either way.
    # ------------------------------------------------------------------ #
    sigma_x: np.ndarray = field(default=None)
    sigma_y: np.ndarray = field(default=None)
    sigma_z: np.ndarray = field(default=None)

    # ------------------------------------------------------------------ #
    # PEC body mask — shape (Nx, Ny, Nz), dtype bool
    # True = cell is a perfect electric conductor.
    # E components inside PEC cells are zeroed after every E update.
    # Set by pec.py geometry helpers or directly by the future CAD importer.
    # ------------------------------------------------------------------ #
    pec_mask: np.ndarray = field(default=None)

    # ------------------------------------------------------------------ #
    # Named PEC parts — shape (Nx, Ny, Nz), dtype int32
    #
    # ``pec_id[i,j,k]`` is the part number owning that conductor cell, or 0 for
    # "unnamed metal". ``pec_names`` maps part name → part number (numbering
    # starts at 1; 0 is reserved and never appears as a value).
    #
    # This is a *labelling of* ``pec_mask``, not a second geometry: every cell
    # with ``pec_id > 0`` is also True in ``pec_mask``, and the FDTD solver never
    # reads either of these — to the field update a named part and anonymous
    # metal are the same perfect conductor. They exist so a *different* solver
    # can address one conductor at a time, which is what the electrostatic
    # solver needs in order to hold "the signal trace" at 5 V.
    #
    # Naming rather than connected-component numbering, because the FreeCAD
    # workbench is the primary caller and a CAD solid already has a stable name;
    # component labels renumber themselves whenever the mesh or the geometry
    # shifts. It also makes one class of user error detectable: two *distinct*
    # named parts that turn out to be electrically touching cannot both be held
    # at their own potential, and only names can tell that apart from one part
    # that was always a single connected body.
    #
    # Both are ``None`` (the default) until the first part is named, so a model
    # that never uses parts carries no extra state. See :mod:`wavesim_solver.parts`.
    # ------------------------------------------------------------------ #
    pec_id: np.ndarray = field(default=None)
    pec_names: dict = field(default=None)

    # ------------------------------------------------------------------ #
    # Conformal (Dey–Mittra) PEC — shape (Nx, Ny, Nz), dimensionless ∈ [0,1]
    #
    # ``pec_edge_open_x[i,j,k]`` is the fraction of the Yee E-edge ``Ex[i,j,k]``
    # (node (i,j,k) → (i+1,j,k)) that is NOT inside a conductor; likewise _y/_z.
    # ``pec_face_open_z[i,j,k]`` is the fraction of the Yee H-face ``Hz[i,j,k]``
    # (nodes (i..i+1, j..j+1) at node-plane k) that is not inside a conductor;
    # likewise _x/_y. Component naming follows eps_*/mu_*: ``_x`` is what Ex /
    # Hx sees.
    #
    # Fractions, not metres: the solver multiplies by its own dxp/dyp/dzp, so
    # the geometry has exactly one owner and the convention survives a
    # non-uniform grid. See wavesim_solver.pec.conformal_geometry.
    #
    # All six are set together or not at all. ``None`` (the default) selects the
    # legacy staircase path, which is bit-identical to the pre-conformal solver.
    # ``pec_mask`` remains the fully-covered test and is unaffected.
    # ------------------------------------------------------------------ #
    pec_edge_open_x: np.ndarray = field(default=None)
    pec_edge_open_y: np.ndarray = field(default=None)
    pec_edge_open_z: np.ndarray = field(default=None)
    pec_face_open_x: np.ndarray = field(default=None)
    pec_face_open_y: np.ndarray = field(default=None)
    pec_face_open_z: np.ndarray = field(default=None)

    # ------------------------------------------------------------------ #
    # Small-cut area threshold (Dey–Mittra's own stability remedy).
    #
    # ``dt/(μ·A_open)`` diverges as a cut cell shrinks, so an H face whose open
    # *fraction* falls below this has its area clamped to ``threshold·A_full``.
    # The clamp is not free: it weakens the H update on every clamped face,
    # which acts as extra inductance along a conductor. On an air coax at 0.4
    # the TEM wave ran 1.2% / 0.7% / 0.57% slow at 0.5 / 0.33 / 0.22 mm cells,
    # against ~0.04% at 0.1. So the default is low, and the stability the
    # clamp no longer buys is bought with a shorter timestep instead:
    # :class:`~wavesim_solver.simulation.Simulation` measures the scheme and
    # shortens ``dt`` until it is stable (typically to 0.7–0.85 of the CFL
    # value at 0.1; see :func:`wavesim_solver.stability.ensure_stable_timestep`).
    # The real fix is to merge sliver cells into their neighbours (BCK), which
    # needs neither the clamp nor a shorter step; not implemented yet.
    #
    # Clamping, NOT killing the face. Freezing H on a sliver face leaves the four
    # edges of its contour still carrying E (they are shared with neighbouring
    # faces that are not slivers, so they cannot simply be zeroed), and that E/H
    # mismatch is exactly what the homogeneous-fill invariant catches: it read
    # +5.8% at 0.4 and +24.0% at 0.5 on the reference coax, against +0.2% for
    # clamping. Both cure the instability; only clamping keeps the geometry
    # consistent.
    #
    # A fraction rather than an area, so the rule is the same on a graded mesh.
    # Set 0.0 to disable clamping (then only a shorter timestep can stabilise
    # the smallest cuts).
    # ------------------------------------------------------------------ #
    conformal_area_threshold: float = 0.1

    # ------------------------------------------------------------------ #
    # Simulation time
    # ------------------------------------------------------------------ #
    time_step: int = 0

    # ------------------------------------------------------------------ #
    # Conformal PEC predicate
    # ------------------------------------------------------------------ #
    @property
    def is_conformal(self) -> bool:
        """True when conformal PEC fraction arrays are present.

        The single place the conformal/staircase branch is decided, so callers
        never have to remember which of the six arrays to test.
        """
        return self.pec_face_open_x is not None

    # ------------------------------------------------------------------ #
    # Lossy-dielectric predicate
    # ------------------------------------------------------------------ #
    @property
    def is_lossy(self) -> bool:
        """True when electric-conductivity arrays are present.

        The single place the lossy/lossless branch is decided, mirroring
        :attr:`is_conformal`. See :mod:`wavesim_solver.loss`.
        """
        return self.sigma_x is not None

    # ------------------------------------------------------------------ #
    # Coordinate conversion — metres -> cell index
    # ------------------------------------------------------------------ #
    # Every public API speaks metres; these helpers are the single place
    # physical positions are snapped to the Yee grid. Sources, monitors, and
    # viz all route through them so the rounding convention is consistent.
    #
    # On a uniform grid the searchsorted nearest-node lookup below reproduces
    # the old ``round(pos/ds)`` result; on a non-uniform grid it snaps to the
    # nearest actual node coordinate.
    # ------------------------------------------------------------------ #
    def _coords(self, axis: str) -> np.ndarray:
        coords = {'x': self.x, 'y': self.y, 'z': self.z}.get(axis)
        if coords is None:
            raise ValueError(f"axis must be 'x', 'y' or 'z', got {axis!r}")
        return coords

    def axis_index(self, axis: str, pos: float) -> int:
        """Nearest node index along ``axis`` ('x'/'y'/'z') for ``pos`` (metres)."""
        return _nearest_index(self._coords(axis), pos)

    def position_to_index(self, x: float, y: float, z: float) -> tuple:
        """Nearest node index ``(i, j, k)`` for a physical ``(x, y, z)`` in metres."""
        return (_nearest_index(self.x, x),
                _nearest_index(self.y, y),
                _nearest_index(self.z, z))

    def cell_volume(self) -> np.ndarray:
        """Per-cell volume (Nx, Ny, Nz) — outer product of the dual widths.

        Used by the energy monitor and port code so integrals weight
        each cell by its true local volume. Reduces to the constant
        ``dx*dy*dz`` on a uniform grid.
        """
        return (self.dxd[:, None, None]
                * self.dyd[None, :, None]
                * self.dzd[None, None, :])

    def node_dual_widths(self, axis: str) -> np.ndarray:
        """Dual-cell width centred on each **node** of ``axis`` (length N).

        ``dxd`` is indexed from the low cell centre — ``dxd[i] = xc[i+1] − xc[i]``
        — so the dual cell straddling node ``n`` is ``dxd[n-1]``, not ``dxd[n]``.
        This returns that re-indexing, which is exactly the divisor ``update_E``
        applies to the H difference landing on node ``n`` (see the ``dd[:-1]``
        broadcast there). Anything that has to reason about a *dual* quantity at
        an E edge — the Ampere face area a lumped port injects through, a discrete
        Gauss-law flux — wants this array and not ``dxd``; using ``dxp`` instead
        is the same value on a uniform grid and half a cell out of step on a
        graded one.

        Two edge indices have no interior dual cell:

        * ``n = 0`` gets the boundary-truncated half width ``dp[0]/2``. Those
          edges are frozen — ``update_E`` never writes them — so the value only
          has to be geometrically honest, never consistent with an update.
        * a degenerate axis (``N == 1``, the thin axis of a 2D-in-3D run) gets
          the full cell width: the run is invariant along it, so the whole
          thickness is the dual extent.
        """
        dp = {'x': self.dxp, 'y': self.dyp, 'z': self.dzp}[axis]
        dd = {'x': self.dxd, 'y': self.dyd, 'z': self.dzd}[axis]
        if dp.size == 1:
            return dp.copy()
        out = np.empty_like(dd)
        out[1:] = dd[:-1]           # update_E's own divisor at node n
        out[0] = 0.5 * dp[0]        # truncated half cell at the low boundary
        return out


def _nearest_index(coords: np.ndarray, pos: float) -> int:
    """Index of the node in ``coords`` (increasing) closest to ``pos``.

    On a uniform axis this equals ``round(pos/ds)`` for in-domain positions.
    Ties break toward the lower index; out-of-range positions clamp to the ends.
    """
    n = len(coords)
    idx = int(np.searchsorted(coords, pos))
    if idx <= 0:
        return 0
    if idx >= n:
        return n - 1
    # coords[idx-1] <= pos <= coords[idx]; pick the closer node.
    if (coords[idx] - pos) < (pos - coords[idx - 1]):
        return idx
    return idx - 1


# ---------------------------------------------------------------------------- #
# Axis builders
# ---------------------------------------------------------------------------- #
def _axis_uniform(N: int, ds: float):
    """(coords, primary, dual, centers) for a uniform axis of ``N`` cells.

    Spacing arrays are exact constants (not node-coordinate differences) so a
    uniform grid reproduces the pre-rehaul scalar results bit-for-bit.
    """
    coords = np.arange(N + 1, dtype=np.float64) * ds
    primary = np.full(N, ds, dtype=np.float64)
    dual = np.full(N, ds, dtype=np.float64)
    centers = (np.arange(N, dtype=np.float64) + 0.5) * ds
    return coords, primary, dual, centers


def _axis_nonuniform(coords):
    """(coords, primary, dual, centers) for arbitrary increasing node coords."""
    coords = np.ascontiguousarray(coords, dtype=np.float64)
    if coords.ndim != 1 or coords.size < 2:
        raise ValueError("coordinate array must be 1-D with at least 2 nodes")
    primary = np.diff(coords)
    if not np.all(primary > 0):
        raise ValueError("node coordinates must be strictly increasing")
    dual = np.empty_like(primary)
    dual[:-1] = 0.5 * (primary[:-1] + primary[1:])
    dual[-1] = primary[-1]                    # replicate last cell width (padding)
    centers = 0.5 * (coords[:-1] + coords[1:])
    return coords, primary, dual, centers


def _cfl_dt(dxp, dyp, dzp) -> float:
    """3D CFL timestep from the *minimum* spacing on each axis (Taflove 4.78)."""
    return _CFL / (C0 * np.sqrt(1.0 / dxp.min()**2
                                + 1.0 / dyp.min()**2
                                + 1.0 / dzp.min()**2))


def _assemble_grid(ax, ay, az, dtype) -> FDTDGrid:
    """Build an FDTDGrid from three ``_axis_*`` tuples (coords, dp, dd, centers)."""
    (x, dxp, dxd, xc) = ax
    (y, dyp, dyd, yc) = ay
    (z, dzp, dzd, zc) = az
    Nx, Ny, Nz = dxp.size, dyp.size, dzp.size

    dt = _cfl_dt(dxp, dyp, dzp)

    shape = (Nx, Ny, Nz)
    zeros = lambda: np.zeros(shape, dtype=dtype)
    ones = lambda: np.ones(shape, dtype=dtype)

    return FDTDGrid(
        # Fields — initialised to zero
        Ex=zeros(), Ey=zeros(), Ez=zeros(),
        Hx=zeros(), Hy=zeros(), Hz=zeros(),

        # Materials — initialised to vacuum (eps_r = mu_r = 1)
        eps_x=ones(), eps_y=ones(), eps_z=ones(),
        mu_x=ones(),  mu_y=ones(),  mu_z=ones(),

        # Scalar spacing — min width per axis (== the constant on a uniform grid)
        dx=float(dxp.min()), dy=float(dyp.min()), dz=float(dzp.min()), dt=dt,

        # Domain size
        Nx=Nx, Ny=Ny, Nz=Nz,

        # Node coordinates (geometric source of truth)
        x=x, y=y, z=z,

        # Per-axis spacing arrays
        dxp=dxp, dyp=dyp, dzp=dzp,
        dxd=dxd, dyd=dyd, dzd=dzd,

        # Cell-center coordinates
        xc=xc, yc=yc, zc=zc,

        # PEC mask starts as None (no interior conductors)
        pec_mask=None,

        time_step=0,
    )


def create_grid(Nx: int, Ny: int, Nz: int,
                dx: float, dy: float = None, dz: float = None,
                dtype=np.float64) -> FDTDGrid:
    """
    Allocate a **uniform** grid with all fields and materials initialised to
    zero/vacuum.

    This is the backward-compatible entry point: pass scalar spacings and the
    grid builds constant coordinate + spacing arrays that reproduce the
    pre-rehaul results bit-for-bit. For a non-uniform (rectilinear) grid use
    :func:`create_grid_rectilinear`.

    Parameters
    ----------
    Nx, Ny, Nz : int
        Number of cells along each axis. Use Nz=1 for 2D-in-3D operation.
    dx : float
        Cell size in x (metres). If dy/dz are omitted they default to dx
        (uniform cubic cells).
    dtype : numpy dtype, optional
        Storage dtype for all field and material arrays (default
        ``np.float64``). ``np.float32`` halves memory traffic; the NumPy/Numba
        backends run correctly in either precision but are validated in
        float64.
        :func:`wavesim_solver.pml.init_cpml` follows this dtype automatically.

    Returns
    -------
    FDTDGrid
        Fully initialised grid. All fields are zero; all materials are vacuum
        (eps_r = mu_r = 1); dt is set from the 3D CFL condition.

    Notes
    -----
    dt is computed from the conservative 3D CFL condition:
        dt = CFL / (c * sqrt(1/dx² + 1/dy² + 1/dz²))
    with CFL = 0.99.
    """
    if dy is None:
        dy = dx
    if dz is None:
        dz = dx

    return _assemble_grid(
        _axis_uniform(Nx, dx),
        _axis_uniform(Ny, dy),
        _axis_uniform(Nz, dz),
        dtype,
    )


def create_grid_rectilinear(x, y, z, dtype=np.float64) -> FDTDGrid:
    """
    Allocate a **non-uniform (rectilinear)** grid from per-axis node coordinates.

    Parameters
    ----------
    x, y, z : 1-D array-like
        Strictly increasing node coordinates in metres. An axis with ``N+1``
        nodes has ``N`` cells; for a 2D-in-3D slice pass e.g. ``z=[0, dz]``
        (two nodes → one cell).
    dtype : numpy dtype, optional
        Storage dtype for the field/material arrays (see :func:`create_grid`).
        Coordinate/spacing arrays are always float64 (geometry).

    Returns
    -------
    FDTDGrid
        Fully initialised grid. Primary/dual spacing arrays are derived from the
        coordinates (2nd-order for smooth grading, 1st-order at abrupt jumps).
        A recommended max grading ratio between adjacent cells is ~1.5–2×.

    Notes
    -----
    dt uses the CFL condition reduced over the *minimum* spacing per axis, so a
    locally refined region sets the stable timestep for the whole domain.
    """
    return _assemble_grid(
        _axis_nonuniform(x),
        _axis_nonuniform(y),
        _axis_nonuniform(z),
        dtype,
    )
