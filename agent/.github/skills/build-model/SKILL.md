---
name: build-model
description: 'Build or modify Wavesim model geometry in the live FreeCAD window, step by step during the specification conversation, with PARAMS-bound dimensions: create primitives, extruded polygons, booleans, arrays, mirrors, fillets/chamfers, STEP imports; check validity and overlaps, measure against PARAMS, show screenshots for visual feedback. Use whenever a geometric part has been specified (or proposed) and should be drawn, changed or rebuilt, and for the final model check before approval.'
---

# Build the model (step by step)

## When to use
- Inside the specification loop (`spec-definition`): a geometric part is
  concrete enough to draw and the user agreed to see it.
- A dimension or part changes (also after setup or runs).
- The final model check before the spec + model approval.

Building does **not** wait for a fully approved specification — the model and
the spec converge together. What it does need: the part's intent written in
SPECS `## Geometry` and its dimensions in PARAMS **before** the tool call.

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

## Procedure (one build step = one part or a small group of parts)
1. `read_params`, `list_objects` (what exists already).
2. **Plan the step** — one or two lines: objects, tools, key PARAMS, booleans.
   Mention any non-bindable values. For a large model, show the overall build
   order once at the start of the loop; then build part by part.
3. **Build** with the geometry tools:
   `create_box`, `create_cylinder`, `create_sphere`, `create_cone`,
   `create_torus`, `create_wedge`, `create_extruded_polygon`, `boolean`
   (`fuse`/`cut`/`common`), `mirror`, `linear_array`, `polar_array`, `fillet`,
   `chamfer`, `import_step` (file must already be in the project, e.g.
   `imports/x.step` — ask the user to copy it there), `rename_object`.
   For a property that a create tool cannot bind directly (e.g. an imported
   part's `Placement.Base.z`), use `bind_param(object, property, "=EXPR")`.
   Remind the user once that they can watch FreeCAD live and use Ctrl+Z.
4. **Check the step**: `check_geometry` → every object valid; `overlaps` empty
   or intended (a conductor inside a dielectric must be cut out of it,
   otherwise the material is ambiguous — fix with `boolean(op="cut")`).
5. **Show it**: `screenshot` (`iso`, plus the most informative orthogonal view
   for this part); for internal structure `cross_section(plane=...,
   offset="=...")`, screenshot, then `cross_section(on=false)`. Use
   `set_visibility` to hide covering objects if needed (view only). Ask what to
   change; changes go back to SPECS/PARAMS first (`spec-definition`), then the
   model follows (`set_param` for a dimension; delete + re-create for a
   different shape).

## Final model check (before the spec + model approval)
- `check_geometry` on the whole model.
- `measure` key bodies; compare bbox/volume with the PARAMS values (state
  expected and measured, both with units).
- `list_bindings` → dimensions are bound to the intended names.
- `screenshot("iso")` plus orthogonal views (`front`, `top`, `right`…).
- `save_project`.

## Exit condition
Per step: the part is built, valid and shown. Overall: the final model check
passes and the user approves spec + model (recorded by `spec-definition`).

## Next
Back to `spec-definition` (next item); after the approval, `setup-simulation`.
