---
name: build-model
description: 'Build the approved Wavesim model geometry in the live FreeCAD window with PARAMS-bound dimensions: plan the build order, create primitives, extruded polygons, booleans, arrays, mirrors, fillets/chamfers, STEP imports; check validity and overlaps, measure against PARAMS, show screenshots, get user confirmation. Use after the specification is approved, or when geometry must be changed or rebuilt.'
---

# Build the model

## When to use
- The specification is approved (Change Log says so).
- A spec change requires new or modified geometry.

Precondition: `read_specs` shows the approval in `## Change Log`. If not, go
back to `spec-definition` — never build an unapproved spec.

## Rules
- Every dimension/position is a `"=PARAM"` expression from PARAMS.md. If a
  needed parameter is missing, add it first (`set_param` with unit, description,
  group `Model`) and update SPECS `## Geometry` if it changes intent.
- Not bindable: fillet radius, chamfer size, extruded-polygon vertices,
  `transform` offsets. Prefer bindable alternatives (box/wedge/cylinder/cone +
  booleans, `position=[...]` with expressions, `bind_param` on the resulting
  property). If the feature really needs a non-bindable value, issue the
  *Missing tool* report (see the agent definition) and offer the workaround
  "use the parameter's current value, not live-bound; re-create the feature if
  the parameter changes" — use it only if the user accepts, and record that in
  SPECS `## Geometry`.
- Unique, meaningful labels (`Inner`, `Shield`, `Dielectric`, `Substrate`,
  `Ground`, `Patch`, `Feed`). Booleans hide their inputs; the result is what gets
  a material.
- Fix problems by changing PARAMS (`set_param`) or by deleting and re-creating
  the affected objects (`delete_object`, then create) — **never** by unbinding
  values or hard-coding numbers (`unbind_param` only on the user's explicit
  request, after warning that the value then no longer follows PARAMS.md).
- Something not buildable with the tools → *Missing tool* report (see the agent
  definition), continue with the rest.

## Procedure
1. `read_specs`, `read_params`, `list_objects` (what exists already).
2. **Plan** — show a short numbered build plan: each object, tool, key PARAMS,
   and the boolean/array steps. Mention any non-bindable values. Proceed unless
   the user objects (the spec is already approved).
3. **Build** in plan order with the geometry tools:
   `create_box`, `create_cylinder`, `create_sphere`, `create_cone`,
   `create_torus`, `create_wedge`, `create_extruded_polygon`, `boolean`
   (`fuse`/`cut`/`common`), `mirror`, `linear_array`, `polar_array`, `fillet`,
   `chamfer`, `import_step` (file must already be in the project, e.g.
   `imports/x.step` — ask the user to copy it there), `rename_object`.
   For a property that a create tool cannot bind directly (e.g. an imported
   part's `Placement.Base.z`), use `bind_param(object, property, "=EXPR")`.
   After each logical group (e.g. "conductors done"), `screenshot("iso")` and show
   it. Remind the user once that they can watch FreeCAD live and use Ctrl+Z.
4. **Check**:
   - `check_geometry` → every object valid; `overlaps` empty (or intended — e.g.
     a conductor inside a dielectric must be cut out of it, otherwise the
     material is ambiguous). Fix overlaps with `boolean(op="cut")`.
   - `measure` key bodies; compare bbox/volume with the PARAMS values (state the
     expected value and the measured one, both with units).
   - `list_bindings` → confirm the dimensions are bound to the intended names.
5. **Screenshots**: `screenshot("iso")` plus the most informative orthogonal
   views (`front`, `top`, `right`…); for internal structure use
   `cross_section(plane=..., offset="=...")`, screenshot, then
   `cross_section(on=false)`. Use `set_visibility` to hide covering objects if
   needed (view only).
6. `save_project`.
7. Ask the user to **confirm the model** (they can also inspect it in FreeCAD).
   On requested changes: update SPECS/PARAMS (log in Change Log) and repeat the
   affected steps.

## Exit condition
User confirms the geometry; `check_geometry` ok; model saved.

## Next
`setup-simulation`.
