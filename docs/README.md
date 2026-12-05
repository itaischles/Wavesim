# Documentation map

All Wavesim documentation lives here, in one folder per component. Each
component's `README.md` stays in its own folder as its front page.

## Workbench (`workbench/`)

- [Scripting API](workbench/API_INVENTORY.md): every GUI command and its
  scripting equivalent
- [Agent bridge](workbench/AGENT_BRIDGE.md): the local XML-RPC server the AI
  agent uses

## Solver (`solver/`)

- [Solver overview](../solver/README.md): the `wavesim_solver` package and its
  examples
- [Setup](solver/HOW_TO_SET_UP.md): the solver Python environment

## AI agent (`agent/`)

- [Agent overview](../agent/README.md): installation and configuration
- [Using the agent](agent/USING_THE_AGENT.md): user guide
- [Architecture](agent/ARCHITECTURE.md): components, threads and security
- [Tools](agent/TOOLS.md): every MCP tool (generated)
- [Missing tools](agent/MISSING_TOOLS.md): known gaps
- [PARAMS.md format](agent/PARAMS_FORMAT.md),
  [project layout](agent/PROJECT_LAYOUT.md) and
  [output formats](agent/OUTPUT_FORMATS.md)
- [Acceptance test log](agent/AGENT_TEST_LOG.md)

## User manual (`manual/`)

- [Wavesim manual](manual/README.md): one Markdown file per chapter, covering
  the numerical methods, worked examples and, in an appendix, the scripting
  API, Agent bridge and exporter. It uses the package and folder names of
  version 0.3.
- [Example documents](manual/examples/) for the manual's worked examples

## Repository-wide

- [Contributing](../CONTRIBUTING.md): components, interfaces and testing
- [Changelog](../CHANGELOG.md)
