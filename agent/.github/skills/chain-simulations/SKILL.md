---
name: chain-simulations
description: 'Join several Wavesim simulations into one run through a circuit (a chain): mark ports as chain interfaces, create the chain document, add the member .FCStd files, wire interfaces (and R/L/C between them), validate, run with start_chain_run and load the results. Use when the user wants separately modelled parts (a connector and a cable, a filter and its feed, a T-junction and its arms) simulated together, or to put passive circuit elements between models.'
---

# Chain several simulations

## When to use
- Two or more parts are modelled as separate simulations and must be solved
  together, coupled at ports.
- R, L or C elements belong *between* two models (not inside one).

Not for: a single model (use a normal run), sources or nonlinear parts in the
interconnect (the built-in circuit solver reads wires, R, L and C only; the
SPICE backend for the interconnect is a future addition).

## Steps
1. **Interfaces, in each member project.** Add the joining ports with
   `add_lumped_port(..., drive="chain", interface="<name>")` or
   `add_waveguide_port(..., drive_mode="chain", interface="<name>")`. Run on
   its own, a lumped chain port is open and a waveguide chain port is a
   matched absorber, so each member still runs alone. Save each member.
2. **The chain.** `new_chain()` makes its own document; then
   `add_chain_member(file=...)` per member (`.FCStd` path). The reply lists
   each member's interfaces as `[name, kind]`.
3. **Wiring.** `connect_interfaces(a="<member>.<interface>", b=...)` joins
   `+` to `+` and `-` to `-` (`swap=True` crosses them). Connecting a third
   interface to either joins it to the same nodes. Add elements with
   `add_chain_element(line="R1 n1 0 50")`, using node names from
   `list_chain()["nodes"]`. A user netlist file is
   `set_chain_circuit(source="file", file=..., port_nodes={...})`.
4. **Check.** `validate_chain()`: every terminal must be wired; the run uses
   the smallest member time step (note the warning when members differ a lot:
   the coarse member then takes many more steps). Show `chain_netlist()` to
   the user before running. Set the simulated time with
   `set_chain_circuit(max_time="2 ns")` (0 = the longest member's).
5. **Run.** `start_chain_run(run_name)`; poll `get_progress(run_id)`;
   `load_results(run_id)` fills the chain document's Results (each
   interface's V/I, plotted like a lumped port's, and saved node voltages)
   and each open member document's own Results.

## Physics notes for the user
- A lumped interface bridges its cell's gap capacitance, as any lumped port
  does; a waveguide interface carries the TEM mode only, so place it where
  the line is uniform (a few cross-section sizes away from junctions or bends).
- Waveguide-to-waveguide connections between equal lines hand the wave over
  with no reflection beyond the ports' own (~-30 dB) and no added delay.
- One member may not hold both a lumped and a waveguide port of the same
  connected circuit group; the chain refuses it with an explanation.