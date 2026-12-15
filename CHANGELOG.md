# Changelog

All notable changes to this project are listed here. The project follows
[Semantic Versioning](https://semver.org/).

## 0.1.0 (unreleased)

First release.

- One engine for PSPLIB RCPSP (`.sm`) and MRCPSP (`.mm`) instances: parser for both
  formats (any number of renewable, non-renewable and doubly constrained resources),
  solution-file parser, `Instance` with CSR precedence data, CPM data and lower bounds.
- Discrete-event `Simulator` in numba: START and WAIT (skip to the next completion)
  in the parallel scheme, serial schedule generation, automatic skips and forced
  moves, `clone()` / `snapshot()` / `restore()`, whole-episode rollouts.
- Exact non-renewable feasibility check (dynamic programme) with a bound fallback.
- Preprocessing: non-executable and inefficient modes, redundant non-renewable
  resources, schedules mapped back to the original instance.
- `SchedulingEnv` / `VecSchedulingEnv` with a Gym-like API and size-independent graph
  observations, `collate()` batching and `to_padded()`; placeholder reward hook.
- CPM / total float per task, static or from the current state.
- Duration samplers for stochastic durations.
- Priority-rule heuristics with multi-pass biased random sampling.
- `InstancePool` with parameter-group splits; dataset download with checksums.
- `psplib-sim` command line: `download`, `benchmark` (incl. `--profile`), `info`.
