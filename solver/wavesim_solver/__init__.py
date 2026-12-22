"""
wavesim_solver — a small, readable FDTD electromagnetics engine.

This top-level package re-exports the public API so a script needs only::

    import wavesim_solver as ws

    grid = ws.create_grid(Nx=200, Ny=200, Nz=1, dx=0.5e-3)
    grid = ws.set_vacuum(grid)
    cpml = ws.init_cpml(grid, d_pml=10)

    sim = ws.Simulation(grid, cpml=cpml)
    sim.add_source(ws.PointSource('Ez', 50e-3, 50e-3, 0.0, ws.GaussianPulse.for_fmax(10e9)))
    snap = sim.add_monitor(ws.SnapshotMonitor('Ez', position=0.0, every_N_steps=20))
    sim.run(2000)

instead of a dozen ``from wavesim_solver.<module> import ...`` lines. The individual
modules remain importable directly (``from wavesim_solver.grid import create_grid``);
this namespace is purely additive.

The eagerly imported names below are all numpy-only, so ``import wavesim_solver`` stays
cheap. The plotting helpers in :mod:`wavesim_solver.viz` pull in matplotlib, so they are
exposed lazily (PEP 562 ``__getattr__``) — ``ws.plot_field_snapshot`` works on
first use without forcing a matplotlib import on every ``import wavesim_solver`` (e.g.
for headless solver/benchmark runs).
"""

from importlib import import_module

# --- numpy-only core: safe to import eagerly --------------------------------- #
from wavesim_solver.constants import C0, EPS0, MU0, ETA0
from wavesim_solver.grid import FDTDGrid, create_grid, create_grid_rectilinear
from wavesim_solver.materials import (
    set_vacuum, set_dielectric, set_material_arrays,
    set_box, set_cylinder, set_coax,
)
from wavesim_solver.subpixel import (
    reduce_fine_eps, smooth_from_function, smooth_shape_region,
)
from wavesim_solver.loss import (
    LossCoefficients, build_loss_coefficients, loss_coefficients,
)
from wavesim_solver.pml import (
    CPMLArrays, init_cpml, update_H_pml, update_E_pml, ALL_FACES,
)
from wavesim_solver.pec import (apply_pec_faces, apply_pec_mask,
                         ConformalGeometry, conformal_geometry, count_cut_cells)
from wavesim_solver.parts import (
    Conductor, list_conductors, describe_conductors, name_pec_region,
    part_id, part_mask, unnamed_pec_mask, check_shorts,
    pec_node_mask, conductor_bodies, body_parts,
)
from wavesim_solver.electrostatics import (
    Electrostatics, ElectrostaticSolution,
    CapacitanceMatrix, capacitance_matrix,
)
from wavesim_solver.magnetostatics import (
    Magnetostatics, MagnetostaticSolution,
    InductanceMatrix, inductance_matrix,
)
from wavesim_solver.stability import (
    StabilityProbe, probe_growth, max_stable_dt, stability_margin,
    safe_area_threshold, ensure_stable_threshold, ensure_stable_timestep,
)
from wavesim_solver.lumped import LumpedNetwork
from wavesim_solver.circuit import (
    SpiceCircuit, ChainCircuit, ChainTerminal, LinearNetwork,
    CHAIN_BACKENDS, build_chain_circuit,
)
from wavesim_solver.netlist import (
    Netlist, parse_netlist, parse_netlist_file, parse_value,
)
from wavesim_solver.sources import (
    Waveform, GaussianPulse, Sinusoid,
    Source, PointSource, ArraySource, PlaneSource, GaussianBeam,
    LineSource, WaveguidePort, VolumeSource,
)
from wavesim_solver.monitors import (
    FieldProbe, SnapshotMonitor, PoyntingMonitor, EnergyMonitor,
    DissipationMonitor, VoltageMonitor, CurrentMonitor, circular_path,
    ObliqueSnapshotMonitor, ObliquePoyntingMonitor, prepare_oblique,
    record_field, record_snapshot, record_poynting, record_energy,
    record_dissipation, record_voltage, record_current,
    record_oblique_snapshot, record_oblique_poynting,
)
from wavesim_solver.plane import PlaneLattice, plane_frame, plane_lattice
from wavesim_solver.spectrum import (
    Spectrum, spectrum, transfer_function, impedance, admittance, usable_band,
)
from wavesim_solver.update import update_H, update_E
from wavesim_solver.simulation import Simulation
from wavesim_solver.chain import Chain
from wavesim_solver.mode_solver import TEMMode, solve_tem_modes

__version__ = "0.3.0"

# --- lazy (matplotlib-backed) viz helpers ------------------------------------ #
# Mapped to their module so ``ws.<name>`` resolves on first access without
# importing matplotlib at package-import time.
_LAZY = {
    name: "wavesim_solver.viz" for name in (
        "plot_grid_xy", "plot_materials_xy",
        "plot_field_snapshot", "animate_snapshots",
        "plot_poynting", "animate_poynting", "plot_monitor_time_series",
        "plot_voltage_current",
        "plot_spectrum", "plot_bode", "plot_impedance_parts",
        "plot_field_slices_3d", "animate_field_slices_3d", "plot_energy",
        "plot_tem_mode",
        "plot_electrostatic_slice",
    )
}


def __getattr__(name):
    """Lazily resolve viz helpers (and the ``viz``/``particles`` submodules)."""
    if name in ("viz", "particles"):
        return import_module(f"wavesim_solver.{name}")
    module = _LAZY.get(name)
    if module is not None:
        return getattr(import_module(module), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_LAZY) + ["viz", "particles"])


__all__ = [
    # constants
    "C0", "EPS0", "MU0", "ETA0",
    # grid
    "FDTDGrid", "create_grid", "create_grid_rectilinear",
    # materials
    "set_vacuum", "set_dielectric", "set_material_arrays",
    "set_box", "set_cylinder", "set_coax",
    # subpixel smoothing
    "reduce_fine_eps", "smooth_from_function", "smooth_shape_region",
    # lossy dielectrics
    "LossCoefficients", "build_loss_coefficients", "loss_coefficients",
    # pml
    "CPMLArrays", "init_cpml", "update_H_pml", "update_E_pml", "ALL_FACES",
    # pec
    "apply_pec_faces", "apply_pec_mask",
    "ConformalGeometry", "conformal_geometry", "count_cut_cells",
    # named PEC parts
    "Conductor", "list_conductors", "describe_conductors", "name_pec_region",
    "part_id", "part_mask", "unnamed_pec_mask", "check_shorts",
    "pec_node_mask", "conductor_bodies", "body_parts",
    # electrostatics
    "Electrostatics", "ElectrostaticSolution",
    "CapacitanceMatrix", "capacitance_matrix",
    # magnetostatics
    "Magnetostatics", "MagnetostaticSolution",
    "InductanceMatrix", "inductance_matrix",
    # stability (conformal small-cut, plan S7)
    "StabilityProbe", "probe_growth", "max_stable_dt", "stability_margin",
    "safe_area_threshold", "ensure_stable_threshold", "ensure_stable_timestep",
    # sources
    "Waveform", "GaussianPulse", "Sinusoid",
    "Source", "PointSource", "ArraySource", "PlaneSource", "GaussianBeam",
    "LineSource", "WaveguidePort", "VolumeSource",
    # lumped R/L/C loads, external circuits
    "LumpedNetwork", "SpiceCircuit",
    # chained simulations: multi-port circuits and their netlists
    "ChainCircuit", "ChainTerminal", "LinearNetwork", "CHAIN_BACKENDS",
    "build_chain_circuit", "Netlist", "parse_netlist", "parse_netlist_file",
    "parse_value", "Chain",
    # monitors
    "FieldProbe", "SnapshotMonitor", "PoyntingMonitor", "EnergyMonitor",
    "DissipationMonitor", "VoltageMonitor", "CurrentMonitor", "circular_path",
    "record_field", "record_snapshot", "record_poynting", "record_energy",
    "record_dissipation", "record_voltage", "record_current",
    "ObliqueSnapshotMonitor", "ObliquePoyntingMonitor", "prepare_oblique",
    "record_oblique_snapshot", "record_oblique_poynting",
    "PlaneLattice", "plane_frame", "plane_lattice",
    # spectra / network quantities
    "Spectrum", "spectrum", "transfer_function", "impedance", "admittance",
    "usable_band",
    # update
    "update_H", "update_E",
    # simulation
    "Simulation",
    # mode solver
    "TEMMode", "solve_tem_modes",
    # viz (lazy)
    *_LAZY,
]
