# PARAMS.md format

`PARAMS.md` is the **source of truth for every number** in a project. The agent
writes it with `write_params` / `set_param`; the MCP server parses and validates
it (no `eval` anywhere), then pushes the resolved values into a FreeCAD
spreadsheet named `Params`. Model properties follow the file through expressions
on `Params.<NAME>` (`bind_param`, or any geometry/setup argument written as
`"=EXPR"`).

## Example

```markdown
# PARAMS — smoke_coax

## Model
INNER_D  = 6 [mm]               # inner conductor diameter
OUTER_RI = 7 [mm]               # shield inner radius
SHIELD_T = 1 [mm]               # shield wall thickness
SHIELD_RO = OUTER_RI + SHIELD_T [mm]   # expression of other params

## Materials
EPS_SUB  = 4.4 [-]              # FR4 relative permittivity
SUB_NAME = "FR4" [-]            # quoted string

## Excitation
F_CENTER = 2.4 [GHz]            # carrier
F_MOD    = 50 [mHz]             # millihertz -- units are case-sensitive

## Simulation
MAX_NUM_CELLS = 1e6 [-]         # hard cap on grid size (checked by validate_setup)
T_MAX         = 2 [ns]          # simulated time

## Sweep
INNER_D = [5, 6, 7] [mm]
```

## Rules

* **Title:** `# PARAMS — <project_slug>` (em dash, en dash or `-`). The slug must
  match the project.
* **Groups:** `## Model`, `## Materials`, `## Excitation`, `## Ports`,
  `## Monitors`, `## Simulation`, `## Sweep` — no others. A new project's template
  has every heading and `MAX_NUM_CELLS = 1e6 [-]`.
* **Lines:** `NAME = value [unit]  # description`. Blank lines are allowed; any
  other line is an error (with its line number).
* **Names:** `UPPER_SNAKE_CASE`, unique across all groups (the Sweep group only
  references existing names). **No unit suffix** in the name: `LENGTH_MM`,
  `F_GHZ`, `T_NS`, `ANGLE_DEG`, `R_OHM`, ... are rejected. Single-letter
  suffixes other than `_M` are allowed (`PORT_A`, `MODE_H`).
* **Description:** required (after `#`) for every definition; optional on Sweep
  lines.
* **Unit:** required, in square brackets, **case-sensitive**, from the whitelist
  below. Unknown unit → error with suggestions (`'Mhz'` → did you mean `MHz` or
  `mHz`?). Use `[-]` for dimensionless numbers and strings.
* **Values:**
  * a number (`3`, `1e6`, `-2.5E-3`) in the declared unit;
  * a quoted string (`"FR4"`), unit `[-]`;
  * an expression over other parameter names with `+ - * /`, parentheses, unary
    minus and plain numbers (`CYLINDER_DIAMETER/2`, `(A + B) * 0.5`).
* **Expression semantics:** a name carries its dimension; plain numbers inside an
  expression are dimensionless. `+`/`-` need equal dimensions; `*`/`/` combine
  them (so `L*W` is an area, `R*C` a time, `V/R` a current). The result must have
  the dimension of the declared unit (the unit then only states the dimension).
  An expression with no names at all is a constant in the declared unit
  (`2*3 [mm]` = 6 mm). Unknown names, cycles (`A = B`, `B = A`), division by zero
  and dimension mismatches (`L + F`, a frequency declared `[mm]`) are errors.
* **Sweep:** `NAME = [v1, v2, ...] [unit]` — explicit lists only; the parameter
  must be defined above, numeric, and the unit of the same dimension. Point
  folders are named `<NAME>=<value><unit>` (e.g. `INNER_D=5mm`).

## Units (whitelist)

| Dimension | Units | Storage unit (Params sheet / FreeCAD) |
|---|---|---|
| length | `m mm um nm cm` | mm |
| frequency | `Hz kHz MHz GHz THz mHz` | Hz |
| time | `s ms us ns ps fs` | s |
| conductivity | `S/m` | S/m |
| resistance | `ohm kohm Mohm mohm` | ohm |
| capacitance | `F mF uF nF pF fF` | F |
| inductance | `H mH uH nH pH` | H |
| voltage | `V mV kV` | V |
| current | `A mA uA` | A |
| angle | `deg rad` | deg |
| dimensionless | `-` | – |

Internally values are SI (angles in degrees). In FreeCAD's `Params` sheet each
value is stored **in the storage unit** as a plain number, because that is what a
unitless expression yields in a FreeCAD property (a `Length` property reads mm, an
`Angle` deg, Wavesim's float properties Hz/s/...).

## Sync to FreeCAD

`write_params`, `set_param` and `sync_params` validate the whole file (nothing is
written on error), then call the workbench's `sync_params_to_spreadsheet`:

* rows `A: name, B: value (alias = NAME), C: storage unit, D: description` (plus a
  hidden column E remembering the last synced value);
* **drift**: a cell edited by hand in FreeCAD differs from what the last sync
  wrote → it is overwritten (the file wins) and reported;
* **unknown_references**: properties bound to names that no longer exist (kept in
  the sheet while bound, reported until fixed);
* **unused**: parameters no binding uses (informational);
* the document is recomputed and objects that fail are reported.

## Binding

* Geometry and setup arguments accept `"=EXPR"`; the property gets the FreeCAD
  expression with every name prefixed `Params.` (`"=INNER_D/2"` →
  `Params.INNER_D / 2`).
* `bind_param(object, property, "=EXPR")` binds any property, including vector
  components (`Position.x`) and placements (`Placement.Base.z`).
* The server checks the expression's dimension against the argument/property
  (`create_box(length="=F_CENTER")` is refused: a frequency is not a length).

## Fingerprints

Every run stores the resolved values (storage units) in `fingerprint.json`; any
change of a value (or of the model/setup hashes) makes the run stale and it is
archived automatically. See [PROJECT_LAYOUT.md](PROJECT_LAYOUT.md).
