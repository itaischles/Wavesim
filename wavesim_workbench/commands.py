# -*- coding: utf-8 -*-
"""Wavesim workbench commands and the simulation document-object model.

This is the plumbing every later session builds on:

* :class:`SimulationContainer` is the ``Proxy`` for the top-level "Simulation"
  group -- an ``App::DocumentObjectGroupPython`` that holds the whole FDTD setup
  (Materials, Sources, Monitors child groups) and persists inside the ``.FCStd``.
* :func:`active_simulation` finds that container in a document; later commands'
  ``IsActive`` use it to stay greyed out until a simulation exists.
* :class:`CommandNewSimulation` creates the container and is the only command
  enabled while no simulation exists.

Importing this module registers the commands with ``Gui.addCommand`` (when a GUI
is available). Command classes follow the ``GetResources``/``Activated``/
``IsActive`` pattern used by ``CommandWavesimSettings`` in ``wavesim_workbench.settings``.
"""

import os

import FreeCAD

from wavesim_workbench import expressions, units
from wavesim_workbench.paths import RESOURCES_DIR


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

# The 24x24 SVG icon set (grouped by colour: blue setup, amber sources,
# teal monitors).
_ICONS_DIR = os.path.join(RESOURCES_DIR, "icons")
_SIM_ICON = os.path.join(_ICONS_DIR, "sim_new.svg")
# Tree/view-provider icon for the Simulation object (the "New Simulation"
# toolbar command keeps _SIM_ICON).
_SIM_TREE_ICON = os.path.join(_ICONS_DIR, "simulation.svg")
_RUN_ICON = os.path.join(_ICONS_DIR, "run.svg")
_REFRESH_RESULTS_ICON = os.path.join(_ICONS_DIR, "results_refresh.svg")

# Marker property stamped on the container. Identifying the simulation by a
# stored property (rather than by ``Proxy`` type) keeps :func:`active_simulation`
# working even before FreeCAD has re-attached the Python proxy on reload.
_TYPE_PROP = "WavesimType"
_SIM_TYPE = "Simulation"

# Child groups created inside every simulation container.
_CHILD_GROUPS = ("Materials", "Sources", "Monitors")


# --------------------------------------------------------------------------- #
# Document-object model
# --------------------------------------------------------------------------- #

class SimulationContainer:
    """``Proxy`` for the top-level Simulation group object.

    Minimal for now -- it stamps the marker property and carries a ``Type`` tag.
    Later sessions hang grid/domain/boundary state off the same container.
    """

    def __init__(self, obj):
        self.Type = _SIM_TYPE
        obj.Proxy = self
        if not hasattr(obj, _TYPE_PROP):
            obj.addProperty(
                "App::PropertyString",
                _TYPE_PROP,
                "Wavesim",
                "Marks this group as the Wavesim simulation container",
            )
            setattr(obj, _TYPE_PROP, _SIM_TYPE)
            # Read-only in the property editor: it is an identity marker.
            obj.setEditorMode(_TYPE_PROP, 1)

        # Display units for time and frequency. The solver always works in SI
        # base units; these only control what the user sees and types. Edited
        # through the Simulation task panel (double-click the Simulation object).
        if not hasattr(obj, "TimeUnit"):
            obj.addProperty(
                "App::PropertyEnumeration", "TimeUnit", "Units",
                "Display unit for time values (converted to seconds for the "
                "solver)",
            )
            obj.TimeUnit = units.time_unit_labels()
            obj.TimeUnit = units.DEFAULT_TIME_UNIT
        if not hasattr(obj, "FrequencyUnit"):
            obj.addProperty(
                "App::PropertyEnumeration", "FrequencyUnit", "Units",
                "Display unit for frequency values (converted to hertz for the "
                "solver)",
            )
            obj.FrequencyUnit = units.freq_unit_labels()
            obj.FrequencyUnit = units.DEFAULT_FREQ_UNIT

        # Maximum simulation time, stored in SI seconds. Normally edited through
        # the Simulation task panel in the display time unit; the number of time
        # steps is derived from this and the CFL step.
        if not hasattr(obj, "MaxTime"):
            obj.addProperty(
                "App::PropertyFloat", "MaxTime", "Run",
                "Maximum simulation time, in SECONDS (the Simulation panel "
                "shows it in the display time unit; an expression bound here "
                "is evaluated in seconds)",
            )
            obj.MaxTime = 2.0e-9

        # Maximum frequency of interest, stored in SI hertz. Drives the default
        # grid cell size (c / (fmax * cells-per-wavelength * sqrt(eps*mu))).
        if not hasattr(obj, "MaxFrequency"):
            obj.addProperty(
                "App::PropertyFloat", "MaxFrequency", "Run",
                "Maximum frequency of interest, in HERTZ (the Simulation panel "
                "shows it in the display frequency unit; an expression bound "
                "here is evaluated in hertz). Drives the default cell size.",
            )
            obj.MaxFrequency = 1.0e9  # 1 GHz

        # Both stay editable in the property editor so a VarSet parameter can
        # drive them through an expression -- see wavesim_workbench/expressions.py.
        expressions.allow_expressions(obj, "MaxTime", "MaxFrequency")

        # Subpixel smoothing of dielectric interfaces: when on, the voxeliser
        # anti-staircases each dielectric body's boundary cells with an
        # anisotropic effective permittivity (Kottke/Meep averaging) instead of
        # snapping to whole cells -- ~2nd-order accuracy and smooth variation of
        # results with geometry. On by default; edited via the Simulation panel.
        if not hasattr(obj, "SubpixelSmoothing"):
            obj.addProperty(
                "App::PropertyBool", "SubpixelSmoothing", "Run",
                "Anti-staircase dielectric interfaces with an anisotropic "
                "effective permittivity (subpixel smoothing). PEC is unaffected.",
            )
            obj.SubpixelSmoothing = True

        _ensure_conformal_props(obj)
        _ensure_solver_mode_props(obj)

    def onDocumentRestored(self, obj):
        # Re-assert the back-reference after a reload.
        obj.Proxy = self
        self.Type = getattr(self, "Type", _SIM_TYPE)
        _ensure_conformal_props(obj)
        _ensure_solver_mode_props(obj)

    def execute(self, obj):
        # Pure container; nothing to recompute.
        pass

    # FreeCAD 1.x serializes the proxy via dumps/loads; the __getstate__/
    # __setstate__ aliases keep older builds happy. Returning a dict keeps the
    # proxy reconstructable without external state.
    def dumps(self):
        return {"Type": getattr(self, "Type", _SIM_TYPE)}

    def loads(self, state):
        if isinstance(state, dict):
            self.Type = state.get("Type", _SIM_TYPE)
        return None

    __getstate__ = dumps
    __setstate__ = loads


def active_simulation(doc):
    """Return the Simulation container in *doc*, or ``None`` if none exists.

    Matches on the stored marker property so it works regardless of whether the
    Python proxy has been re-attached yet.
    """
    if doc is None:
        return None
    for obj in doc.Objects:
        if getattr(obj, _TYPE_PROP, None) == _SIM_TYPE:
            return obj
    return None


def max_frequency_hz(sim):
    """Return the Simulation container's maximum frequency in hertz.

    Falls back to the 1 GHz default when *sim* is missing the property.
    """
    if sim is None:
        return 1.0e9
    return float(getattr(sim, "MaxFrequency", 1.0e9))


# Small-cut area threshold handed to the solver with conformal PEC. Matches
# ``wavesim_solver.grid.FDTDGrid.conformal_area_threshold``; see below for why it is
# not a panel control.
CONFORMAL_AREA_THRESHOLD = 0.1


def _ensure_conformal_props(obj):
    """Add the conformal-PEC properties to *obj* if it does not carry them.

    Idempotent, and called from ``__init__``, ``onDocumentRestored`` and the task
    panel. ``ConformalPEC`` starts on.

    ``ConformalAreaThreshold`` deliberately gets **no panel row**. It is now only
    a *starting* value for the solver's own stability probe, so a spin box in the
    main panel would ask every user to have an opinion about something that
    settles itself; leaving it in the property editor puts it where someone
    deliberately trading accuracy against clamping will find it and nowhere else.
    """
    if not hasattr(obj, "ConformalPEC"):
        obj.addProperty(
            "App::PropertyBool", "ConformalPEC", "Run",
            "Treat PEC conductors as conformal (Dey-Mittra) cut cells instead "
            "of staircased whole cells: the solver integrates each partly "
            "covered Yee face over its open area. Fixes the O(h) impedance "
            "error and the parasitic higher-order mode a staircased conductor "
            "launches at a waveguide port. Dielectrics are unaffected.",
        )
        obj.ConformalPEC = True
    if not hasattr(obj, "ConformalAreaThreshold"):
        obj.addProperty(
            "App::PropertyFloat", "ConformalAreaThreshold", "Run",
            "Conformal PEC only: the smallest open area fraction an H face may "
            "have before it is clamped, which is what keeps a sliver cut cell "
            "from destabilising the run. Clamping costs accuracy (waves along "
            "a clamped conductor run slow), so the default is low and the "
            "solver shortens the time step instead until the run is stable, "
            "reporting what it used in the run summary. Raising it here trades "
            "accuracy for a longer time step.",
        )
        obj.ConformalAreaThreshold = CONFORMAL_AREA_THRESHOLD


def conformal_pec(sim):
    """``(enabled, area_threshold)`` for *sim* -- the conformal PEC settings."""
    if sim is None:
        return False, CONFORMAL_AREA_THRESHOLD
    threshold = float(getattr(sim, "ConformalAreaThreshold",
                              CONFORMAL_AREA_THRESHOLD))
    if not 0.0 <= threshold < 1.0:
        threshold = CONFORMAL_AREA_THRESHOLD
    return bool(getattr(sim, "ConformalPEC", True)), threshold


# --------------------------------------------------------------------------- #
# Solver mode: full-wave FDTD vs. electrostatics
# --------------------------------------------------------------------------- #

# job.json ``mode`` tokens. Absent means ``MODE_FDTD``, the time-stepping path.
MODE_FDTD = "fdtd"
MODE_ELECTROSTATIC = "electrostatic"
MODE_MAGNETOSTATIC = "magnetostatic"
MODE_PARTICLES = "particles"

# Units an electrostatic run's PROGRESS lines count in: thousandths of the run.
# Must match ``ES_PROGRESS_STEPS`` in runner.py.
ES_PROGRESS_STEPS = 1000

# What the property editor and the panel show, in enumeration order. The stored
# value is the label -- a plain string a user can read in the property editor --
# and :func:`solver_mode` is the one place it becomes a job token.
MODE_LABELS = ["Full wave (FDTD)", "Electrostatic", "Magnetostatic",
               "Particle tracking"]
_MODE_TOKENS = dict(zip(MODE_LABELS, (MODE_FDTD, MODE_ELECTROSTATIC,
                                      MODE_MAGNETOSTATIC, MODE_PARTICLES)))


_SOLVER_MODE_DOC = (
    "What to solve. 'Full wave (FDTD)' time-steps Maxwell's equations; "
    "'Electrostatic' solves div(eps grad phi) = 0 once, with each PEC body held "
    "at the potential set on it, and reports the fields, the conductor charges "
    "and the capacitance matrix; 'Magnetostatic' solves curl(nu curl A) = J "
    "once, driven by Set Current loops and DC Current Ports, and reports the "
    "fields, the port resistances and the inductance matrix; 'Particle "
    "tracking' solves the electrostatic field (and the magnetic field of any "
    "Set Current loops) and tracks a steady beam from the Particle Sources "
    "through it, with its own space charge, reporting the trajectories and the "
    "current and power each electrode collects."
)


def _ensure_solver_mode_props(obj):
    """Add the solver-mode properties to *obj* if it does not carry them.

    Idempotent; called from ``__init__``, ``onDocumentRestored`` and the task
    panel, so a document saved before electrostatics existed picks them up and
    reads as full-wave -- which is what it was.

    A document saved while the enumeration was shorter keeps its stored
    *value* but would keep offering only the old *choices*: an enumeration's
    list is saved with the document, so adding a label to ``MODE_LABELS``
    reaches new documents only. The list is therefore re-written whenever it
    differs, restoring the selection afterwards.
    """
    if not hasattr(obj, "SolverMode"):
        obj.addProperty(
            "App::PropertyEnumeration", "SolverMode", "Run",
            _SOLVER_MODE_DOC,
        )
        obj.SolverMode = MODE_LABELS
        obj.SolverMode = MODE_LABELS[0]
    else:
        try:
            choices = list(obj.getEnumerationsOfProperty("SolverMode") or [])
        except Exception:                                      # noqa: BLE001
            choices = list(MODE_LABELS)
        if choices != MODE_LABELS:
            current = str(obj.SolverMode)
            obj.SolverMode = MODE_LABELS
            obj.SolverMode = (current if current in MODE_LABELS
                              else MODE_LABELS[0])
            try:
                obj.setDocumentationOfProperty("SolverMode", _SOLVER_MODE_DOC)
            except Exception:                                  # noqa: BLE001
                pass
    if not hasattr(obj, "ExtractInductance"):
        obj.addProperty(
            "App::PropertyBool", "ExtractInductance", "Run",
            "Magnetostatic mode only: extract the inductance matrix by driving "
            "each current source in turn at 1 A. With two or more sources the "
            "run takes one solve per source instead of one in all, so it is "
            "worth clearing for a large model whose fields are all that is "
            "wanted.",
        )
        obj.ExtractInductance = True
    if not hasattr(obj, "ExtractCapacitance"):
        obj.addProperty(
            "App::PropertyBool", "ExtractCapacitance", "Run",
            "Electrostatic mode only: extract the capacitance matrix by "
            "energising each conductor in turn. Costs one extra solve per "
            "conductor, so it is worth clearing for a large model whose "
            "potentials are all that is wanted.",
        )
        obj.ExtractCapacitance = True
    if not hasattr(obj, "UnsetConductorMode"):
        obj.addProperty(
            "App::PropertyEnumeration", "UnsetConductorMode", "Run",
            "Electrostatic mode: what happens to a PEC body that is neither "
            "held at a potential nor touching one that is. 'Grounded' pins it "
            "at 0 V, holding whatever charge that takes; 'Floating' leaves its "
            "potential to the solve and holds it at zero net charge instead. "
            "The two are easy to blur and are not the same conductor.",
        )
        obj.UnsetConductorMode = UNSET_LABELS
        obj.UnsetConductorMode = UNSET_LABELS[0]


# What an unset conductor does, for a document that says nothing: grounded, which
# is what every electrostatic run did before floating bodies existed.
UNSET_GROUND = "ground"
UNSET_FLOAT = "float"
UNSET_LABELS = ["Grounded (0 V)", "Floating (0 C)"]
_UNSET_TOKENS = dict(zip(UNSET_LABELS, (UNSET_GROUND, UNSET_FLOAT)))


def unset_conductor_mode(sim):
    """``UNSET_GROUND`` or ``UNSET_FLOAT`` for *sim*'s un-set PEC bodies."""
    if sim is None:
        return UNSET_GROUND
    return _UNSET_TOKENS.get(str(getattr(sim, "UnsetConductorMode", "")),
                             UNSET_GROUND)


def solver_mode(sim):
    """The job ``mode`` token (``MODE_FDTD``, ``MODE_ELECTROSTATIC``, ...) of *sim*.

    A document with no ``SolverMode`` (or an unrecognised one) is full-wave:
    that is what every simulation was before the property existed.
    """
    if sim is None:
        return MODE_FDTD
    return _MODE_TOKENS.get(str(getattr(sim, "SolverMode", "")), MODE_FDTD)


def is_electrostatic(sim):
    """True when *sim* solves the electrostatic problem.

    Particle tracking counts: it solves the same electrostatic field first, so
    potentials, the electrostatic boundary conditions and the phi/E/D snapshots
    all apply to it unchanged. Use :func:`is_particle_tracking` where the two
    differ.
    """
    return solver_mode(sim) in (MODE_ELECTROSTATIC, MODE_PARTICLES)


def is_magnetostatic(sim):
    """True when *sim* is set to solve magnetostatics rather than time-step."""
    return solver_mode(sim) == MODE_MAGNETOSTATIC


def is_particle_tracking(sim):
    """True when *sim* tracks a steady particle beam through static fields."""
    return solver_mode(sim) == MODE_PARTICLES


def takes_current_loops(sim):
    """True when *sim*'s run uses Set Current loops.

    Magnetostatics, which they drive, and particle tracking, which takes their
    magnetic field as an external field on the beam.
    """
    return solver_mode(sim) in (MODE_MAGNETOSTATIC, MODE_PARTICLES)


def is_static(sim):
    """True when *sim* solves a static problem: there is no time axis.

    The question most mode checks actually ask. A static run of any kind has
    no absorber, sizes its cells from the geometry rather than a wavelength,
    hides the max frequency, and has nothing for a source, port or beam to
    drive. Use :func:`is_electrostatic` / :func:`is_magnetostatic` only where the
    answer depends on *which* static problem it is -- potentials and phi/E/D on
    one side, currents and A/B/H/J on the other, each with its own boundary
    set and its own matrix.
    """
    return solver_mode(sim) in (MODE_ELECTROSTATIC, MODE_MAGNETOSTATIC,
                                MODE_PARTICLES)


def fdtd_only_active(doc=None):
    """``IsActive`` for a command that only means something in a full-wave run.

    Sources, ports and beams all drive a time axis, and a static run (either
    kind) has none -- the static job builders' warnings say as much before the
    solve and the runner ignores them. Greying the buttons says it earlier, at the
    point where one would be added, and does it the way FreeCAD says to: a
    disabled command stays visible, so the toolbar does not change shape as the
    solver mode is switched.
    """
    sim = active_simulation(FreeCAD.ActiveDocument if doc is None else doc)
    return sim is not None and not is_static(sim)


def extract_capacitance(sim):
    """True when an electrostatic run should also extract the C matrix."""
    return bool(getattr(sim, "ExtractCapacitance", True))


def extract_inductance(sim):
    """True when a magnetostatic run should also extract the L matrix."""
    return bool(getattr(sim, "ExtractInductance", True))


def apply_simulation_settings(sim, time_unit=None, frequency_unit=None,
                              max_time_s=None, max_frequency_hz=None,
                              subpixel=None, conformal_pec=None,
                              solver_mode_label=None, extract_cap=None,
                              extract_ind=None,
                              previous_max_frequency_hz=None):
    """Write the simulation-wide settings the Simulation panel edits.

    The single write path shared by the Simulation task panel and the scripting
    API. ``None`` leaves a setting alone. A property driven by an expression is
    never written (the expression owns it). When the max frequency or the solver
    mode changes, the Domain's cell size is re-derived from its new driver, as
    the panel always did. *previous_max_frequency_hz* is the value to compare
    against when the caller already changed the frequency (e.g. by binding an
    expression). The caller owns the transaction and the recompute.
    """
    from wavesim_workbench import domain as domain_mod

    domain = domain_mod.find_domain(sim)
    orig_max_freq = float(getattr(sim, "MaxFrequency", 0.0)) \
        if previous_max_frequency_hz is None \
        else float(previous_max_frequency_hz)
    _ensure_solver_mode_props(sim)
    orig_mode = str(getattr(sim, "SolverMode", MODE_LABELS[0]))
    if time_unit is not None:
        sim.TimeUnit = time_unit
    if frequency_unit is not None:
        sim.FrequencyUnit = frequency_unit
    if max_time_s is not None and not expressions.is_bound(sim, "MaxTime"):
        sim.MaxTime = float(max_time_s)
    if subpixel is not None:
        if not hasattr(sim, "SubpixelSmoothing"):
            sim.addProperty(
                "App::PropertyBool", "SubpixelSmoothing", "Run",
                "Anti-staircase dielectric interfaces with an anisotropic "
                "effective permittivity (subpixel smoothing). PEC is "
                "unaffected.",
            )
        sim.SubpixelSmoothing = bool(subpixel)
    _ensure_conformal_props(sim)
    if conformal_pec is not None:
        sim.ConformalPEC = bool(conformal_pec)
    if solver_mode_label is not None:
        sim.SolverMode = solver_mode_label
    if extract_cap is not None:
        sim.ExtractCapacitance = bool(extract_cap)
    if extract_ind is not None:
        sim.ExtractInductance = bool(extract_ind)
    if max_frequency_hz is not None \
            and not expressions.is_bound(sim, "MaxFrequency"):
        sim.MaxFrequency = float(max_frequency_hz)
    new_max_freq = float(getattr(sim, "MaxFrequency", 0.0))
    # The default cell size is derived, so when its driver changes re-derive
    # the Domain's cell sizes -- the mesh display and derived counts update
    # immediately without opening the Domain panel. Two things can change it:
    # the max frequency (full wave) and the solver mode itself, which swaps the
    # driver from the wavelength to the geometry. Left alone otherwise, so
    # custom cell sizes survive an unrelated edit (e.g. a display unit).
    freq_changed = abs(new_max_freq - orig_max_freq) > 1.0e-6
    mode_changed = str(getattr(sim, "SolverMode", "")) != orig_mode
    if domain is not None and (freq_changed or mode_changed):
        size_m = domain_mod.suggested_cell_size_m(sim, domain=domain)
        if size_m is not None:
            size_mm = "{} mm".format(size_m * 1000.0)
            domain.Dx = domain.Dy = domain.Dz = size_mm
    # The mode is a property of the *Simulation*, so writing it leaves the
    # Domain untouched and the recompute would skip it -- and the Domain is what
    # reads the mode to decide its absorber shell and its wavelength caps.
    if domain is not None and mode_changed:
        domain.touch()
    return freq_changed, mode_changed


# --------------------------------------------------------------------------- #
# GUI: view provider + commands
# --------------------------------------------------------------------------- #

try:
    import FreeCADGui as Gui

    _GUI_AVAILABLE = True
except Exception as exc:  # console mode / no Qt
    FreeCAD.Console.PrintWarning(
        "Wavesim: commands GUI not registered ({}: {})\n".format(
            type(exc).__name__, exc
        )
    )
    _GUI_AVAILABLE = False


if _GUI_AVAILABLE:

    class SimulationViewProvider:
        """View provider for the Simulation container.

        Tree icon plus a double-click editor for the simulation-wide settings
        (currently the time and frequency display units).
        """

        def __init__(self, vobj):
            vobj.Proxy = self

        def attach(self, vobj):
            self.ViewObject = vobj
            self.Object = vobj.Object

        def getIcon(self):
            return _SIM_TREE_ICON

        def setEdit(self, vobj, mode=0):
            _open_simulation_panel(vobj.Object)
            return True

        def doubleClicked(self, vobj):
            _open_simulation_panel(vobj.Object)
            return True

        def dumps(self):
            return None

        def loads(self, state):
            return None

        __getstate__ = dumps
        __setstate__ = loads

    class TaskSimulationPanel:
        """Task-tab panel for the simulation-wide settings.

        Holds the time/frequency display units and the maximum simulation time.
        The solver always runs in SI base units; the unit dropdowns only change
        what is shown (and typed) throughout the workbench, while the max time is
        stored in seconds. The number of time steps is derived from the max time
        and the CFL step (set by the grid cell sizes) and shown live.
        """

        def __init__(self, obj):
            try:
                from PySide import QtWidgets
            except ImportError:
                from PySide import QtGui as QtWidgets
            from wavesim_workbench import domain as domain_mod

            self.obj = obj
            self._domain = domain_mod.find_domain(obj)

            form = QtWidgets.QWidget()
            form.setWindowTitle("Wavesim Simulation")
            layout = QtWidgets.QFormLayout(form)

            self._time = QtWidgets.QComboBox()
            self._time.addItems(units.time_unit_labels())
            self._time.setCurrentText(units.get_time_unit(obj))

            self._freq = QtWidgets.QComboBox()
            self._freq.addItems(units.freq_unit_labels())
            self._freq.setCurrentText(units.get_frequency_unit(obj))

            # Maximum simulation time, shown in the selected time unit (a fixed
            # display-only suffix here). The current unit is tracked so changing
            # the dropdown re-expresses the same physical time.
            self._time_unit = self._time.currentText()
            self._max_time = QtWidgets.QDoubleSpinBox()
            self._max_time.setRange(0.0, 1.0e12)
            self._max_time.setDecimals(6)
            self._max_time.setSuffix(" " + self._time_unit)
            self._max_time.setSingleStep(1.0)
            self._max_time.setValue(
                units.time_from_si(
                    float(getattr(obj, "MaxTime", 0.0)), self._time_unit
                )
            )

            # Maximum frequency of interest, shown in the selected frequency
            # unit. Tracked like the max time so changing the dropdown
            # re-expresses the same physical frequency.
            self._freq_unit = self._freq.currentText()
            self._max_freq = QtWidgets.QDoubleSpinBox()
            self._max_freq.setRange(0.0, 1.0e12)
            self._max_freq.setDecimals(6)
            self._max_freq.setSuffix(" " + self._freq_unit)
            self._max_freq.setSingleStep(1.0)
            self._orig_max_freq = float(getattr(obj, "MaxFrequency", 1.0e9))
            self._max_freq.setValue(
                units.freq_from_si(self._orig_max_freq, self._freq_unit)
            )

            self._steps = QtWidgets.QLabel()

            # What to solve. Electrostatics reuses the same geometry, grid and
            # materials but no time loop, so the rows that only describe a
            # time-stepping run are hidden rather than left to mislead.
            _ensure_solver_mode_props(obj)
            self._mode = QtWidgets.QComboBox()
            self._mode.addItems(MODE_LABELS)
            self._mode.setCurrentText(
                str(getattr(obj, "SolverMode", MODE_LABELS[0]))
            )
            # Tracked because switching mode switches which driver the Domain
            # sizes its cell from -- a wavelength or the geometry -- so the cell
            # has to be re-derived on the way out, exactly as a frequency edit
            # does. See accept().
            self._orig_mode = self._mode.currentText()
            self._mode.setToolTip(
                "Full wave: time-step Maxwell's equations (sources, ports, "
                "monitors).\n"
                "Electrostatic: solve for the potential once, with each PEC "
                "body held at the potential set on it. Sources, ports and "
                "time-series monitors are ignored; a snapshot monitor draws "
                "phi, E or D on its plane.\n"
                "Magnetostatic: solve for the magnetic field once, driven by "
                "Set Current loops and DC Current Ports. PEC expels the flux; a "
                "conductor with a conductivity carries DC current. A snapshot "
                "monitor draws A, B, H or J on its plane.\n"
                "Particle tracking: solve the electrostatic field (and the "
                "magnetic field of Set Current loops), then track a steady "
                "beam from the Particle Sources through it, with its own "
                "space charge."
            )

            self._capacitance = QtWidgets.QCheckBox(
                "Extract the capacitance matrix"
            )
            self._capacitance.setChecked(
                bool(getattr(obj, "ExtractCapacitance", True))
            )
            self._capacitance.setToolTip(
                "Energise each conductor in turn at 1 V with the rest grounded "
                "and read a column of the Maxwell capacitance matrix off the "
                "resulting charges. One extra solve per conductor."
            )

            self._inductance = QtWidgets.QCheckBox(
                "Extract the inductance matrix"
            )
            self._inductance.setChecked(
                bool(getattr(obj, "ExtractInductance", True))
            )
            self._inductance.setToolTip(
                "Drive each current source in turn at 1 A with the rest open "
                "and read a column of the inductance matrix off the flux each "
                "one links. With one source this costs nothing; with several, "
                "one solve per source instead of one in all, and the field "
                "shown is their sum at the sources' own currents. A Set "
                "Current loop's "
                "own entry (its self-inductance) depends on the mesh -- it is "
                "a wire a fraction of a cell thick -- so only its mutual "
                "inductances are meaningful."
            )

            # Subpixel smoothing of dielectric interfaces (on for a new
            # simulation).
            self._subpixel = QtWidgets.QCheckBox(
                "Subpixel smoothing of dielectric interfaces"
            )
            self._subpixel.setChecked(
                bool(getattr(obj, "SubpixelSmoothing", True))
            )
            self._subpixel.setToolTip(
                "Anti-staircase off-grid dielectric boundaries with an "
                "anisotropic effective permittivity, restoring ~2nd-order "
                "accuracy and smooth variation of results with geometry. PEC "
                "conductors are unaffected."
            )

            # Conformal (cut-cell) PEC. On for a new simulation.
            self._conformal = QtWidgets.QCheckBox(
                "Conformal (cut-cell) PEC conductors"
            )
            self._conformal.setChecked(bool(getattr(obj, "ConformalPEC", True)))
            self._conformal.setToolTip(
                "Let the solver integrate each partly covered Yee face over its "
                "open area instead of staircasing conductors to whole cells. "
                "Fixes the first-order impedance error and the parasitic "
                "higher-order mode a staircased conductor launches at a modal "
                "port; a waveguide port's Z0 is then the conformal one.\n\n"
                "Costs voxelisation time (conductor surfaces are fine-sampled) "
                "and, where the smallest cuts need it, a shorter time step: the "
                "solver measures the grid and reports the step it used in the "
                "run summary. Faces the conductor barely clips are clamped, "
                "which weakens H there."
            )

            # A property driven by an expression is re-evaluated on every
            # recompute, so anything typed here would be thrown away silently.
            # Grey the row out and name the expression instead.
            expressions.lock_bound_widget(self._max_time, obj, "MaxTime")
            expressions.lock_bound_widget(self._max_freq, obj, "MaxFrequency")

            layout.addRow("Solve:", self._mode)
            layout.addRow("Time unit:", self._time)
            layout.addRow("Frequency unit:", self._freq)
            layout.addRow("Max simulation time:", self._max_time)
            layout.addRow("Max frequency:", self._max_freq)
            layout.addRow("Time steps:", self._steps)
            layout.addRow(self._capacitance)
            layout.addRow(self._inductance)
            from wavesim_workbench import particles as particles_mod
            self._particles = particles_mod.SettingsBox(obj)
            layout.addRow(self._particles.widget)
            layout.addRow(self._subpixel)
            layout.addRow(self._conformal)

            info = QtWidgets.QLabel("")
            info.setWordWrap(True)
            layout.addRow(info)
            self._info = info
            self._layout = layout

            self._time.currentTextChanged.connect(self._on_time_unit_changed)
            self._freq.currentTextChanged.connect(self._on_freq_unit_changed)
            self._max_time.valueChanged.connect(self._update_steps)
            self._mode.currentTextChanged.connect(self._on_mode_changed)
            self._update_steps()
            self._on_mode_changed(self._mode.currentText())

            self.form = form

        def _set_row_visible(self, widget, visible):
            """Show/hide a form row (its field widget and its label)."""
            widget.setVisible(visible)
            label = self._layout.labelForField(widget)
            if label is not None:
                label.setVisible(visible)

        def _on_mode_changed(self, label):
            """Show only the rows the chosen solver actually uses.

            Max frequency goes with the time rows. It used to stay on as the
            Domain's meshing knob, but a static solve has no wavelength to count
            cells against, so asking for a frequency was asking the user to
            invent one; the Domain now sizes an electrostatic mesh from the
            geometry instead (``domain.feature_cell_size_m``). The frequency
            unit follows it -- nothing else in an electrostatic run displays a
            frequency.
            """
            token = _MODE_TOKENS.get(str(label))
            electrostatic = token == MODE_ELECTROSTATIC
            static = token in (MODE_ELECTROSTATIC, MODE_MAGNETOSTATIC,
                               MODE_PARTICLES)
            for widget in (self._time, self._max_time, self._steps,
                           self._freq, self._max_freq):
                self._set_row_visible(widget, not static)
            self._set_row_visible(self._capacitance, electrostatic)
            self._set_row_visible(self._inductance,
                                  token == MODE_MAGNETOSTATIC)
            self._set_row_visible(self._particles.widget,
                                  token == MODE_PARTICLES)
            if token == MODE_PARTICLES:
                self._info.setText(
                    "Particle tracking: solves the electrostatic field of the "
                    "PEC bodies at their potentials (Set Potential), adds the "
                    "magnetic field of any Set Current loops, and tracks a "
                    "steady beam from the Particle Sources through it until it "
                    "hits an electrode or leaves the domain. With space charge "
                    "the beam and the field are iterated until they agree. The "
                    "results are the trajectories (drawn in the 3D view, "
                    "coloured by energy), the current and power each electrode "
                    "collects, and the crossings of each Particle Monitor. "
                    "Boundary conditions are the electrostatic ones on the "
                    "Domain.")
            elif token == MODE_MAGNETOSTATIC:
                self._info.setText(
                    "Magnetostatic: solves curl(nu curl A) = J once on the "
                    "same grid, driven by Set Current loops and DC Current Ports. "
                    "A PEC body expels the flux (the high-frequency limit, "
                    "external inductance only); a material with a conductivity "
                    "carries DC current through its body, so the field enters "
                    "it. Full-wave sources, ports and time-series monitors are "
                    "ignored; a snapshot monitor draws A, B, H or J on its "
                    "plane, and a Current Monitor reads the loop integral of H. "
                    "There is no max frequency: the Domain sizes its cell from "
                    "the geometry, as in electrostatics. Boundary conditions "
                    "are per-face on the Domain: Flux wall (B normal = 0, a "
                    "perfectly conducting wall) or Symmetry (H tangential = 0)."
                )
            elif electrostatic:
                self._info.setText(
                    "Electrostatic: solves div(eps grad phi) = 0 once on the "
                    "same grid, holding every PEC body at the potential set on "
                    "it (open a PEC material to set them). Sources, ports and "
                    "time-series monitors are ignored; a snapshot monitor draws "
                    "phi, E or D on its plane. There is no max frequency: the "
                    "Domain sizes its cell from the geometry here, counting "
                    "cells across the model's thinnest feature. Boundary "
                    "conditions are per-face on the Domain: Ground (phi = 0) or "
                    "Symmetry (no normal field)."
                )
            else:
                self._info.setText(
                    "The simulation runs until the maximum time is reached. The "
                    "number of time steps is computed from the CFL time step "
                    "(set by the grid cell sizes). Units are display-only; "
                    "values are converted to seconds / hertz for the solver."
                )

        def _on_time_unit_changed(self, new_unit):
            """Re-express the max-time value when the time unit dropdown changes."""
            si = units.time_to_si(self._max_time.value(), self._time_unit)
            self._time_unit = new_unit
            self._max_time.setSuffix(" " + new_unit)
            blocked = self._max_time.blockSignals(True)
            self._max_time.setValue(units.time_from_si(si, new_unit))
            self._max_time.blockSignals(blocked)
            self._update_steps()

        def _on_freq_unit_changed(self, new_unit):
            """Re-express the max-frequency value when the freq dropdown changes."""
            si = units.freq_to_si(self._max_freq.value(), self._freq_unit)
            self._freq_unit = new_unit
            self._max_freq.setSuffix(" " + new_unit)
            blocked = self._max_freq.blockSignals(True)
            self._max_freq.setValue(units.freq_from_si(si, new_unit))
            self._max_freq.blockSignals(blocked)

        def _update_steps(self, *_):
            from wavesim_workbench import domain as domain_mod

            si = units.time_to_si(self._max_time.value(), self._time_unit)
            steps = domain_mod.time_steps_for(self._domain, si)
            if steps > 0:
                self._steps.setText("{:,}".format(steps))
            else:
                self._steps.setText("(set a max time and grid cell size)")

        def accept(self):
            doc = self.obj.Document
            doc.openTransaction("Wavesim: Edit Simulation")
            # Shared with the scripting API: expression-bound properties are
            # skipped and the Domain cell size re-derived when its driver
            # (max frequency / solver mode) changes.
            apply_simulation_settings(
                self.obj,
                time_unit=self._time.currentText(),
                frequency_unit=self._freq.currentText(),
                max_time_s=units.time_to_si(
                    self._max_time.value(), self._time_unit),
                max_frequency_hz=units.freq_to_si(
                    self._max_freq.value(), self._freq_unit),
                subpixel=self._subpixel.isChecked(),
                conformal_pec=self._conformal.isChecked(),
                solver_mode_label=self._mode.currentText(),
                extract_cap=self._capacitance.isChecked(),
                extract_ind=self._inductance.isChecked(),
            )
            from wavesim_workbench import particles as particles_mod
            particles_mod.write_settings(self.obj, **self._particles.values())
            doc.commitTransaction()
            doc.recompute()
            Gui.Control.closeDialog()
            return True

        def reject(self):
            Gui.Control.closeDialog()
            return True

        def getStandardButtons(self):
            try:
                from PySide import QtWidgets as _w
            except ImportError:
                from PySide import QtGui as _w
            buttons = _w.QDialogButtonBox.Ok | _w.QDialogButtonBox.Cancel
            return int(getattr(buttons, "value", buttons))

    def _open_simulation_panel(obj):
        """Open (or replace) the simulation task panel bound to *obj*."""
        Gui.Control.closeDialog()
        Gui.Control.showDialog(TaskSimulationPanel(obj))

    class CommandNewSimulation:
        """Create the top-level Simulation container and its child groups."""

        def GetResources(self):
            return {
                "Pixmap": _SIM_ICON,
                "MenuText": "New Simulation",
                "ToolTip": "Create a Wavesim simulation container in the active "
                "document",
            }

        def Activated(self):
            doc = FreeCAD.ActiveDocument
            if doc is None:
                doc = FreeCAD.newDocument()

            if active_simulation(doc) is not None:
                FreeCAD.Console.PrintWarning(
                    "Wavesim: this document already has a Simulation.\n"
                )
                return

            # One creation path: the scripting API builds the container, its
            # Domain, child groups and default materials (and recomputes).
            from wavesim_workbench import api_simulation
            api_simulation.new_simulation(doc)
            FreeCAD.Console.PrintMessage("Wavesim: created Simulation.\n")

        def IsActive(self):
            # Enabled only while the active document has no simulation yet
            # (or there is no document, in which case Activated creates one).
            doc = FreeCAD.ActiveDocument
            return doc is None or active_simulation(doc) is None

    Gui.addCommand("Wavesim_NewSimulation", CommandNewSimulation())

    class CommandRun:
        """Run the document's simulation through the conda bridge.

        Voxelises the document's geometry, materials, sources and monitors into
        a job + material arrays in a working directory under the configured
        results folder, runs the conda-side ``runner.py`` out of process with a
        progress dialog, then builds the Results tree and reports the summary.
        A document with no material assigned falls back to a minimal vacuum-box
        job, which is the oldest path here and now only a demo.
        """

        def GetResources(self):
            return {
                "Pixmap": _RUN_ICON,
                "MenuText": "Run Simulation",
                "ToolTip": "Run the simulation out-of-process via the Wavesim "
                "solver and load the results",
            }

        def Activated(self):
            # Imported lazily so a failure here cannot abort command registration
            # at workbench Initialize time.
            from wavesim_workbench import job as job_mod
            from wavesim_workbench import run as run_mod
            from wavesim_workbench import voxelize as vox_mod
            from wavesim_workbench import settings
            try:
                from PySide import QtWidgets
            except ImportError:
                from PySide import QtGui as QtWidgets

            doc = FreeCAD.ActiveDocument
            # This document's results folder is reused run after run, so give the
            # user a chance to rescue the previous results before voxelisation
            # (the slow part) starts.
            workdir = job_mod.workdir_for(doc, prefix="run")
            if not run_mod.confirm_overwrite(
                workdir, parent=Gui.getMainWindow(), title="Wavesim Run"
            ):
                return

            # Build from real geometry when materials are assigned; otherwise
            # fall back to the built-in demo vacuum box. Materials without
            # a grid is a user error -- refuse rather than guess a cell size.
            # Voxelisation runs on the GUI thread and can be slow on fine grids;
            # show a cancelable progress dialog while it sweeps the geometry.
            vox_dialog, vox_cb = run_mod.voxelization_progress(
                Gui.getMainWindow(), "Wavesim Run", "Voxelizing geometry..."
            )
            try:
                spec, arrays = vox_mod.build_job_from_document(
                    doc, progress=vox_cb
                )
            except vox_mod.VoxelizationCancelled:
                vox_dialog.close()
                FreeCAD.Console.PrintWarning("Wavesim: run cancelled.\n")
                return
            except vox_mod.GridRequiredError as exc:
                vox_dialog.close()
                QtWidgets.QMessageBox.warning(
                    Gui.getMainWindow(), "Wavesim Run", str(exc)
                )
                return
            vox_dialog.close()
            if spec is None:
                spec = job_mod.build_demo_job()
                FreeCAD.Console.PrintWarning(
                    "Wavesim: no materials assigned; running the demo box.\n"
                )

            workdir = job_mod.prepare_workdir(doc, prefix="run")
            job_mod.write_job(workdir, spec)
            if arrays is not None:
                vox_mod.write_materials(workdir, arrays)

            FreeCAD.Console.PrintMessage(
                "Wavesim: running job in {}\n".format(workdir)
            )
            # A static mode: one solve, no time steps, no partial results.
            static = spec.get("mode") in (MODE_ELECTROSTATIC,
                                          MODE_MAGNETOSTATIC, MODE_PARTICLES)

            # The default: the solver in its own console window, FreeCAD free
            # meanwhile. The Results tree is built when the run ends -- unless
            # the document was closed in the meantime, or its Simulation
            # deleted, in which case the results stay on disk only.
            if (settings.get_run_window() == "console"
                    and run_mod.console_runs_supported()):
                doc_name = doc.Name

                def on_done(summary):
                    run_doc = FreeCAD.listDocuments().get(doc_name)
                    if run_doc is None:
                        FreeCAD.Console.PrintWarning(
                            "Wavesim: the document was closed during the "
                            "run; its results are in {}\n".format(workdir))
                        return
                    from wavesim_workbench import results as results_mod
                    sim = active_simulation(run_doc)
                    if sim is not None:
                        results_mod.build_results(run_doc, sim, workdir,
                                                  summary)
                    _show_run_summary(summary, workdir)

                # Refresh Results' answer: the same tree, from the run so far.
                def on_partial(summary, folder):
                    run_doc = FreeCAD.listDocuments().get(doc_name)
                    if run_doc is None:
                        return
                    from wavesim_workbench import results as results_mod
                    sim = active_simulation(run_doc)
                    if sim is not None:
                        results_mod.build_results(run_doc, sim, folder,
                                                  summary)

                run_mod.start_console_run(
                    workdir, on_done, parent=Gui.getMainWindow(),
                    title="Wavesim - {}".format(doc.Label),
                    percent=static,
                    # A static solve has no "so far" to show.
                    on_partial=None if static else on_partial,
                )
                return

            # A static job has no time steps to count: the runner reports how
            # far each solve's residual has fallen toward its tolerance instead,
            # in thousandths of the whole run, so the dialog shows a percentage
            # rather than a step count.
            if static:
                summary = run_mod.run_job(
                    workdir, ES_PROGRESS_STEPS, parent=Gui.getMainWindow(),
                    message=("Tracking particles..."
                             if spec.get("mode") == MODE_PARTICLES
                             else "Solving electrostatics..."), percent=True,
                )
            else:
                summary = run_mod.run_job(
                    workdir, spec["steps"], parent=Gui.getMainWindow()
                )
            if summary is not None:
                from wavesim_workbench import results as results_mod
                sim = active_simulation(doc)
                if sim is not None:
                    results_mod.build_results(doc, sim, workdir, summary)
                _show_run_summary(summary, workdir)

        def IsActive(self):
            # Enabled only once a simulation container exists in the document,
            # and not while that document's console run is still going -- a
            # second run would clear the folder the first is writing into.
            doc = FreeCAD.ActiveDocument
            if active_simulation(doc) is None:
                return False
            from wavesim_workbench import run as run_mod
            if run_mod.console_run_active():
                from wavesim_workbench import job as job_mod
                return not run_mod.console_run_active(
                    job_mod.workdir_for(doc, prefix="run"))
            return True

    class CommandRefreshResults:
        """Load a running simulation's results so far into the Results tree.

        Asks the console run for what its monitors have recorded up to now; the
        tree is rebuilt from that when the solver has written it, marked partial,
        and replaced by the whole run's when it finishes. Time-domain results
        only: the impedances and spectra need the whole record.
        """

        def GetResources(self):
            return {
                "Pixmap": _REFRESH_RESULTS_ICON,
                "MenuText": "Refresh Results",
                "ToolTip": "Show the results of the running simulation so far "
                "in the Results tree (the run goes on)",
            }

        def Activated(self):
            from wavesim_workbench import job as job_mod
            from wavesim_workbench import run as run_mod
            run_mod.request_partial_results(
                job_mod.workdir_for(FreeCAD.ActiveDocument, prefix="run"))

        def IsActive(self):
            # Only while this document's time-domain console run is going, and
            # not while an earlier request is still being answered.
            from wavesim_workbench import run as run_mod
            if not run_mod.console_run_active():
                return False
            doc = FreeCAD.ActiveDocument
            if active_simulation(doc) is None:
                return False
            from wavesim_workbench import job as job_mod
            return run_mod.partial_results_available(
                job_mod.workdir_for(doc, prefix="run"))

    def _show_run_summary(summary, workdir):
        """Pop a short info dialog with the grid dims, CFL dt and timing."""
        try:
            from PySide import QtWidgets
        except ImportError:
            from PySide import QtGui as QtWidgets
        grid_line = "Grid: {}x{}x{} cells".format(
            summary.get("Nx", "?"), summary.get("Ny", "?"), summary.get("Nz", "?"),
        )
        es = summary.get("electrostatic")
        ms = summary.get("magnetostatic")
        pt = summary.get("particles")
        if pt:
            lines = [grid_line,
                     "Species: {}".format(", ".join(sorted({
                         (e.get("species") or {}).get("name", "?")
                         for e in pt.get("emitters") or []})) or "?"),
                     "Emitted: {:.6g} A in {} trajectories".format(
                         float(pt.get("emitted_current", 0.0)),
                         pt.get("n_trajectories", 0))]
            power = pt.get("power_by_target") or {}
            for name, amps in sorted((pt.get("current_by_target") or {})
                                     .items()):
                lines.append("  {}: {:.6g} A, {:.6g} W".format(
                    name, float(amps), float(power.get(name, 0.0))))
            if pt.get("n_unfinished"):
                lines.append("Unfinished (trapped or stalled): {} "
                             "trajectories, {:.4g} A".format(
                                 pt["n_unfinished"],
                                 float(pt.get("unfinished_current", 0.0))))
            if pt.get("space_charge"):
                lines.append("Space charge: {} after {} iterations".format(
                    "converged" if pt.get("converged") else "NOT converged",
                    pt.get("iterations", 0)))
            lines.append("Wall time: {:.2f} s".format(
                summary.get("wall_time_s", 0.0)))
        elif ms:
            lines = [grid_line]
            for name, src in sorted((ms.get("sources") or {}).items()):
                text = "  {}: {:.4g} A".format(
                    name, float(src.get("current", 0.0)))
                if src.get("voltage") is not None:
                    text = "  {}: {:.4g} V drives {:.4g} A".format(
                        name, float(src["voltage"]),
                        float(src.get("current", 0.0)))
                if src.get("resistance") is not None:
                    text += ", R = {:.4g} ohm".format(
                        float(src["resistance"]))
                lines.append(text)
            lines.append("Field energy: {:.6g} J".format(
                ms.get("energy", 0.0)))
            if ms.get("inductance"):
                lines.append("Inductance matrix: {} sources".format(
                    len(ms["inductance"].get("names", []))))
            elif ms.get("inductance_skipped"):
                lines.append("No inductance matrix -- {}".format(
                    ms["inductance_skipped"]))
            lines.append("Wall time: {:.2f} s".format(
                summary.get("wall_time_s", 0.0)))
        elif es:
            lines = [grid_line]
            charges = es.get("charges") or {}
            potentials = es.get("potentials") or {}
            for name in sorted(set(charges) | set(potentials)):
                lines.append("  {}: {:g} V, {:.4g} C".format(
                    name, float(potentials.get(name, 0.0)),
                    float(charges.get(name, 0.0))))
            lines.append("Field energy: {:.6g} J".format(es.get("energy", 0.0)))
            if es.get("capacitance"):
                lines.append("Capacitance matrix: {} conductors".format(
                    len(es["capacitance"].get("names", []))))
            elif es.get("capacitance_skipped"):
                lines.append("No capacitance matrix — {}".format(
                    es["capacitance_skipped"]))
            lines.append("Wall time: {:.2f} s".format(
                summary.get("wall_time_s", 0.0)))
        else:
            lines = [
                grid_line,
                "Time step dt: {:.4e} s".format(summary.get("dt", float("nan"))),
                "Steps: {}  (sim time {:.3e} s)".format(
                    summary.get("steps", "?"),
                    summary.get("sim_time_s", float("nan")),
                ),
                "Wall time: {:.2f} s".format(summary.get("wall_time_s", 0.0)),
            ]
        if "dielectric_cells" in summary:
            lines.append("Dielectric cells: {}".format(summary["dielectric_cells"]))
        if "pec_cells" in summary:
            lines.append("PEC cells: {}".format(summary["pec_cells"]))
        lines.append("\nOutput: {}".format(workdir))
        QtWidgets.QMessageBox.information(
            Gui.getMainWindow(), "Wavesim Run Complete", "\n".join(lines)
        )

    Gui.addCommand("Wavesim_Run", CommandRun())
    Gui.addCommand("Wavesim_RefreshResults", CommandRefreshResults())

    # Importing these modules registers their commands. Done last so
    # active_simulation / the child-group constants are fully defined before they
    # import from this module.
    from wavesim_workbench import materials  # noqa: F401  (registers Wavesim_AssignMaterial)
    from wavesim_workbench import domain  # noqa: F401  (registers the Domain object/VP)
    from wavesim_workbench import refine  # noqa: F401  (registers Wavesim_RefineBody)
    from wavesim_workbench import potentials  # noqa: F401  (registers Wavesim_SetPotential)
    from wavesim_workbench import current_loop  # noqa: F401  (registers Wavesim_SetCurrent)
    from wavesim_workbench import current_port  # noqa: F401  (registers Wavesim_AddCurrentPort)
    from wavesim_workbench import source  # noqa: F401  (registers Wavesim_AddSource)
    from wavesim_workbench import waveguide_port  # noqa: F401  (registers Wavesim_AddWaveguidePort)
    from wavesim_workbench import gaussian_beam  # noqa: F401  (registers Wavesim_AddGaussianBeam)
    from wavesim_workbench import lumped_port  # noqa: F401  (registers Wavesim_AddLumpedPort)
    from wavesim_workbench import monitors  # noqa: F401  (registers the monitor commands)
    from wavesim_workbench import particles  # noqa: F401  (registers the particle commands)
    from wavesim_workbench import results  # noqa: F401  (registers result proxies/VPs)
    from wavesim_workbench import crosssection  # noqa: F401  (registers the cross-section commands)
