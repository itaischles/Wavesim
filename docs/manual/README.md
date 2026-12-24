# Wavesim manual

Electromagnetic simulation from FreeCAD geometry.

<p align="center"><img src="images/toolbar-groups.png" width="700" alt="The Wavesim toolbar, in its five groups"></p>

This manual is written for a physicist. It assumes knowledge of (among
others) Maxwell's equations, complex impedance and Fourier transforms, and
explains the numerical methods as far as is required to judge a result.
Start with [Chapter 1](01-introduction.md), or go straight to the worked
examples of [Chapter 4](04-quick-start.md).

## Contents

1. [Introduction](01-introduction.md)
2. [Installation and setup](02-installation-and-setup.md)
3. [Concepts and the document tree](03-concepts.md)
4. [Quick start: three worked examples](04-quick-start.md)
5. [Command reference](05-command-reference.md)
6. [The domain and the mesh](06-domain-and-mesh.md)
7. [Materials](07-materials.md)
8. [Full-wave (FDTD) simulations](08-full-wave.md)
9. [Electrostatic simulations](09-electrostatic.md)
10. [Magnetostatic simulations](10-magnetostatic.md)
11. [Particle tracking](11-particle-tracking.md)
12. [Results and post-processing](12-results.md)
13. [How the workbench uses the solver](13-workbench-and-solver.md)
14. [Chaining simulations](14-chaining.md)

Appendices

- A. [Advanced features](a-advanced-features.md)
- B. [Files a run writes](b-run-files.md)
- C. [Scripting and the Agent bridge](c-scripting-and-agent-bridge.md)

The [examples](examples/) folder holds the finished documents of the three
worked examples in Chapter 4: `manual_coax.FCStd`, `manual_capacitor.FCStd`
and `manual_inductor.FCStd`, and of the electron gun of Chapter 11,
`manual_gun.FCStd`.

## Conventions

- <kbd>Run Simulation</kbd>: a button, on a toolbar or in a panel.
- `Max frequency:`: a row, field or value in a panel, or a message.
- **Note** boxes headed *The physics (skippable)* explain the numerical
  method and can be skipped without losing the thread.
- **Caution** boxes mark common mistakes that give a wrong answer without an
  error.
