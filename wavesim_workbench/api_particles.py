# -*- coding: utf-8 -*-
"""Scripting API: particle tracking (sources, monitors, run settings).

The functions behind *Add Particle Source*, *Add Particle Monitor* and the
*Particle tracking* group of the Simulation panel. They apply to a simulation
in particle tracking mode (``set_solver_mode(mode="particles")``), which solves
the electrostatic field of the conductors' potentials (``set_potential``) and
the magnetic field of any Set Current loops, then tracks a steady beam.
"""

from wavesim_workbench import api_common as c
from wavesim_workbench.api_common import ApiError, api_function

__all__ = [
    "add_particle_source", "set_particle_source", "add_particle_monitor",
    "set_particle_monitor", "set_particle_settings",
]

_MODELS = {
    "fixed": 0, "fixed current": 0, "current": 0,
    "space_charge_limited": 1, "space-charge limited": 1, "scl": 1,
    "child_langmuir": 1, "child-langmuir": 1,
    "thermionic": 2,
    "fowler_nordheim": 3, "fowler-nordheim": 3, "field emission": 3,
    "field_emission": 3, "fn": 3,
}


def _require_mode(sim):
    from wavesim_workbench import commands

    if not commands.is_particle_tracking(sim):
        raise ApiError("Particle sources, monitors and settings apply to a "
                       "particle tracking simulation; switch the solver mode "
                       "to 'particles' first.")


def _model_label(model):
    from wavesim_workbench import particles as pm

    idx = _MODELS.get(str(model).strip().lower())
    if idx is None:
        raise ApiError("Invalid emission model {!r}; use 'fixed', "
                       "'space_charge_limited', 'thermionic' or "
                       "'fowler_nordheim'.".format(model))
    return pm.MODEL_LABELS[idx]


def _faces(doc, faces):
    """``[(body, [subnames])]`` from the API's face references."""
    if faces is None:
        return None
    if isinstance(faces, (str, dict)):
        faces = [faces]
    out = {}
    for ref in faces:
        if isinstance(ref, str):
            if ":" not in ref:
                raise ApiError("A face reference is 'Body:Face3' (or "
                               "{{'body': .., 'select': {{..}}}}), got "
                               "{!r}.".format(ref))
            body_ref, sub = ref.rsplit(":", 1)
            body = c.find_object(doc, body_ref.strip(), "body")
            subs = [sub.strip()]
        elif isinstance(ref, dict):
            body = c.find_object(doc, ref.get("body"), "body")
            selector = ref.get("select")
            if selector is None:
                raise ApiError("A face reference dict needs 'body' and "
                               "'select' (a face selector).")
            subs = [name for name, _s in c.select_subshapes(
                body.Shape, selector, kind="face")]
        else:
            raise ApiError("Invalid face reference {!r}.".format(ref))
        for sub in subs:
            if not sub.startswith("Face"):
                raise ApiError("{!r} is not a face.".format(sub))
            try:
                body.Shape.getElement(sub)
            except Exception:
                raise ApiError("{} has no {}.".format(body.Label, sub)) \
                    from None
        if not subs:
            raise ApiError("The selector matched no face of {}.".format(
                body.Label))
        entry = out.setdefault(body.Name, (body, []))
        entry[1].extend(s for s in subs if s not in entry[1])
    return list(out.values())


def _apply_source(obj, species, ion_charge_state, ion_mass_amu, model,
                  current, temperature, work_function, field_enhancement,
                  start_energy, start_points_per_cell, cone_half_angle,
                  cone_rings, reverse):
    from wavesim_workbench import particles as pm

    if species is not None:
        obj.Species = c.enum_choice(species, pm.SPECIES_LABELS, "species")
    if ion_charge_state is not None:
        obj.IonChargeState = int(ion_charge_state)
    if ion_mass_amu is not None:
        if float(ion_mass_amu) <= 0.0:
            raise ApiError("ion_mass_amu must be positive.")
        obj.IonMassAmu = float(ion_mass_amu)

    if start_points_per_cell is not None:
        try:
            positive = float(start_points_per_cell) > 0.0
        except (TypeError, ValueError):
            positive = False
        if not positive:
            raise ApiError("start_points_per_cell must be a positive number, "
                           "got {!r}.".format(start_points_per_cell))
    if model is not None:
        obj.EmissionModel = _model_label(model)
    for prop, value in (("Current", current),
                        ("Temperature", temperature),
                        ("WorkFunction", work_function),
                        ("FieldEnhancement", field_enhancement),
                        ("StartEnergy", start_energy),
                        ("StartPointsPerCell", start_points_per_cell),
                        ("ConeHalfAngle", cone_half_angle)):
        if value is None:
            continue
        try:
            setattr(obj, prop, float(value))
        except (TypeError, ValueError):
            raise ApiError("{} must be a number, got {!r}.".format(
                prop, value)) from None
    if cone_rings is not None:
        obj.ConeRings = max(int(cone_rings), 0)
    if reverse is not None:
        obj.Reverse = bool(reverse)
    pm.sync_model_editor_modes(obj)


def _source_result(obj):
    from wavesim_workbench import particles as pm

    nodes = pm.grid_nodes_mm(obj)
    return {
        "source": obj.Label,
        "faces": ["{}:{}".format(b.Label, s) for b, subs in obj.Faces
                  for s in subs],
        "species": pm.species_spec(obj)["name"],
        "model": pm.emission_model(obj),
        "area_mm2": sum(f.Area for _b, _s, f in pm.source_faces(obj)),
        "start_points_per_cell": float(obj.StartPointsPerCell),
        "start_points": (None if nodes is None
                         else pm.estimated_start_points(obj, nodes)),
    }


@api_function("particles")
def add_particle_source(sim=None, *, faces, species="electron",
                        ion_charge_state=None, ion_mass_amu=None,
                        model="fixed", current=None,
                        temperature=None, work_function=None,
                        field_enhancement=None, start_energy=None,
                        start_points_per_cell=None, cone_half_angle=None,
                        cone_rings=None, reverse=None, label=None):
    """Emit particles from faces of the model (*Add Particle Source*).

    A face of a PEC body emits along its outward normal (``reverse`` turns it
    round). Particles start just outside the voxelised metal.

    :param faces: ``"Body:Face3"`` strings, or ``{"body": "Cathode",
        "select": {"normal": "+z"}}`` dicts using the face selectors of
        :func:`select_subshapes`; a list of either.
    :param species: ``"electron"``, ``"proton"`` or ``"ion"`` (then
        ``ion_charge_state`` in elementary charges, default 1, and
        ``ion_mass_amu``, default 1). Sources of different species can share
        a run.
    :param model: ``"fixed"`` (the given ``current``), ``"space_charge_limited"``
        (Child-Langmuir: as much as the field in front of the face allows),
        ``"thermionic"`` (Richardson-Dushman with Schottky lowering, capped
        at the space-charge limit; needs ``temperature`` and
        ``work_function``) or ``"fowler_nordheim"`` (field emission; needs
        ``work_function`` and ``field_enhancement``).
    :param current: fixed model -- total current in A, shared by area.
    :param temperature: thermionic -- cathode temperature in K.
    :param work_function: thermionic / field emission -- in eV.
    :param field_enhancement: field emission -- beta.
    :param start_energy: kinetic energy at emission, eV (default 0.1).
    :param start_points_per_cell: trajectories starting per square of the
        local grid cell (its smallest side) of emitting surface (default 1),
        spread evenly over the faces.
    :param cone_half_angle, cone_rings: spread each start point over a cone
        of directions (degrees; rings of directions, 0 = along the normal).
    :returns: ``{"source", "faces", "species", "model", "area_mm2",
        "start_points_per_cell", "start_points"}``; ``start_points`` is an
        estimate from the face areas and the grid (``None`` before the grid
        is sized).

    Example::

        add_particle_source(faces={"body": "Cathode", "select":
                                   {"normal": "+z"}},
                            model="space_charge_limited")
    """
    from wavesim_workbench import particles as pm

    sim = c.get_sim(sim)
    doc = sim.Document
    _require_mode(sim)
    face_list = _faces(doc, faces)
    if not face_list:
        raise ApiError("A particle source needs at least one face.")
    if label is not None:
        label = c.check_new_label(doc, label, "particle source")
    with c.transaction(doc, "Wavesim: Add Particle Source"):
        obj = pm.create_source(doc, sim, face_list)
        _apply_source(obj, species, ion_charge_state, ion_mass_amu, model,
                      current, temperature, work_function, field_enhancement,
                      start_energy, start_points_per_cell, cone_half_angle,
                      cone_rings, reverse)
        if label is not None:
            c.set_label(obj, label)
        else:
            obj.Label = pm.auto_source_label(obj)
        doc.recompute()
    return _source_result(obj)


@api_function("particles")
def set_particle_source(source, *, faces=None, species=None,
                        ion_charge_state=None, ion_mass_amu=None, model=None,
                        current=None,
                        temperature=None, work_function=None,
                        field_enhancement=None, start_energy=None,
                        start_points_per_cell=None, cone_half_angle=None,
                        cone_rings=None, reverse=None):
    """Change a Particle Source; ``None`` leaves a setting as it is.

    Arguments as for :func:`add_particle_source`.
    """
    from wavesim_workbench import labels as labels_mod
    from wavesim_workbench import particles as pm

    obj = c.find_object(None, source, "particle source")
    if not pm.is_particle_source(obj):
        raise ApiError("{!r} is not a particle source.".format(obj.Label))
    doc = obj.Document
    face_list = _faces(doc, faces)
    old_auto = pm.auto_source_label(obj)
    with c.transaction(doc, "Wavesim: Edit Particle Source"):
        if face_list is not None:
            obj.Faces = face_list
        _apply_source(obj, species, ion_charge_state, ion_mass_amu, model,
                      current, temperature, work_function, field_enhancement,
                      start_energy, start_points_per_cell, cone_half_angle,
                      cone_rings, reverse)
        labels_mod.retitle(obj, old_auto, pm.auto_source_label(obj))
        doc.recompute()
    return _source_result(obj)


def _monitor_result(obj):
    return {"monitor": obj.Label,
            "center_mm": [obj.Center.x, obj.Center.y, obj.Center.z],
            "normal": [obj.Normal.x, obj.Normal.y, obj.Normal.z],
            "radius_mm": float(obj.Radius.Value)}


@api_function("particles")
def add_particle_monitor(sim=None, *, center=None, normal="z", radius=0.0,
                         label=None):
    """Record the particles crossing a plane (*Add Particle Monitor*).

    :param center: a point of the plane ``[x, y, z]`` (mm or quantities);
        default the domain centre.
    :param normal: ``"x"|"y"|"z"`` (signed) or ``[x, y, z]``; crossings
        along it count as positive current.
    :param radius: limit the plane to a disc of this radius around
        ``center`` (0 = the whole plane).
    :returns: ``{"monitor", "center_mm", "normal", "radius_mm"}``.
    """
    from wavesim_workbench import particles as pm

    sim = c.get_sim(sim)
    doc = sim.Document
    _require_mode(sim)
    if label is not None:
        label = c.check_new_label(doc, label, "particle monitor")
    with c.transaction(doc, "Wavesim: Add Particle Monitor"):
        obj = pm.create_monitor(doc, sim)
        if center is not None:
            obj.Center = c.vector_mm(center, "center")
        obj.Normal = c.axis_vector(normal, "normal")
        obj.Radius = c.quantity_value(radius, "length", what="radius")
        if label is not None:
            c.set_label(obj, label)
        doc.recompute()
    return _monitor_result(obj)


@api_function("particles")
def set_particle_monitor(monitor, *, center=None, normal=None, radius=None):
    """Move or resize a Particle Monitor; ``None`` leaves a setting alone."""
    from wavesim_workbench import particles as pm

    obj = c.find_object(None, monitor, "particle monitor")
    if not pm.is_particle_monitor(obj):
        raise ApiError("{!r} is not a particle monitor.".format(obj.Label))
    doc = obj.Document
    with c.transaction(doc, "Wavesim: Edit Particle Monitor"):
        if center is not None:
            obj.Center = c.vector_mm(center, "center")
        if normal is not None:
            obj.Normal = c.axis_vector(normal, "normal")
        if radius is not None:
            obj.Radius = c.quantity_value(radius, "length", what="radius")
        doc.recompute()
    return _monitor_result(obj)


@api_function("particles")
def set_particle_settings(sim=None, *, space_charge=None,
                          beam_magnetic_field=None, relaxation=None,
                          tolerance=None, max_iterations=None,
                          step_cell_fraction=None,
                          recorded_trajectories=None):
    """Set how a particle tracking run tracks (the Simulation panel's group).

    ``None`` leaves a setting as it is.

    :param space_charge: iterate the beam and its own field to agreement
        (Gun iteration); off tracks once through the electrodes' field.
    :param beam_magnetic_field: with space charge, include the beam
        current's own magnetic field (matters for fast beams).
    :param relaxation: fraction of each iteration's change taken (0..1].
    :param tolerance: convergence on charge and emitted current.
    :param max_iterations: iteration limit.
    :param step_cell_fraction: largest step as a fraction of the cell.
    :param recorded_trajectories: how many trajectories are kept for display.
    :returns: every particle-tracking setting of the simulation.
    """
    from wavesim_workbench import particles as pm

    sim = c.get_sim(sim)
    doc = sim.Document
    values = {
        "SpaceCharge": None if space_charge is None else bool(space_charge),
        "BeamMagneticField": None if beam_magnetic_field is None
        else bool(beam_magnetic_field),
        "Relaxation": None if relaxation is None else float(relaxation),
        "ConvergenceTolerance": None if tolerance is None else float(tolerance),
        "MaxIterations": None if max_iterations is None
        else int(max_iterations),
        "StepCellFraction": None if step_cell_fraction is None
        else float(step_cell_fraction),
        "RecordedTrajectories": None if recorded_trajectories is None
        else int(recorded_trajectories),
    }
    if values["Relaxation"] is not None and not 0.0 < values["Relaxation"] <= 1.0:
        raise ApiError("relaxation must be in (0, 1].")
    with c.transaction(doc, "Wavesim: Particle Settings"):
        pm.write_settings(sim, **values)
    return {name: c.to_jsonable(getattr(sim, name))
            for name, *_rest in pm._SETTINGS}
