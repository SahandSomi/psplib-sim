# psplib-sim

A fast simulation engine and reinforcement-learning environment for the
[PSPLIB](https://www.om-db.wi.tum.de/psplib/) project scheduling benchmarks:

* **RCPSP** (single mode, `.sm`: j30, j60, j90, j120) and **MRCPSP** (multi-mode with
  non-renewable resources, `.mm`: c15, c21, j10–j30, m1–m5, n0–n3, r1–r5) in **one
  engine**. RCPSP is treated as the special case with one mode per job and no
  non-renewable resources.
* A **Gym-like API** (`reset` / `step`) whose observations and actions **do not depend
  on the project size**: one policy (GNN, attention model, …) works for 12 or 122
  jobs and for any number of resources. Padding helpers are there for fixed-size models.
* An explicit **WAIT (skip to the next completion)** action, so every active schedule,
  including an optimal one, can be built, plus a serial schedule-generation scheme.
* Optional **CPM and total float** (ES, EF, LS, LF, TF) for every task, static or
  from the current state.
* **Speed**: the whole per-step logic runs in numba on flat arrays (binary heap
  event queue, sparse sets, counters over CSR graphs). An engine step costs about
  5–15 µs from Python, a full j30 rollout inside numba about 25–35 µs, and `clone()`
  is one `memcpy`, which suits MCTS and other search methods.
* Exact **non-renewable feasibility** masking (a dynamic programme), PSPLIB-standard
  **preprocessing**, an optional **stochastic duration** hook, priority-rule
  **heuristics** and a **benchmark CLI**.

The reward is deliberately a **placeholder** (always `0.0`); everything a reward needs
is passed to a one-function hook (see Rewards below).

> PSPLIB data is **not** included. `psplib-sim download` fetches it from the PSPLIB
> website into a per-user folder (see Data below).

## Install

```bash
pip install psplib-sim            # numpy + numba
pip install "psplib-sim[plot]"    # + matplotlib for Gantt charts
```

Python 3.10 or newer. The first run after installing compiles the numba kernels, which
takes about 20–30 seconds; they are cached on disk afterwards, so later runs start in
under a second (`psplib_sim.warmup()` triggers the compilation explicitly).

## Data

```bash
psplib-sim download --all              # every RCPSP and MRCPSP set + solution files (~90 MB)
psplib-sim download --set sm:j30       # one set ("sm:j30", "mm:j30", "c15", "j120", ...)
psplib-sim info                        # versions, data folder, downloaded sets
```

or from Python: `psplib_sim.download("sm:j30")`. Files go to `$PSPLIB_SIM_DATA` if set,
else `%LOCALAPPDATA%\psplib_sim` (Windows) or `~/.cache/psplib_sim` (elsewhere):
`raw/` archives, `<sm|mm>/<set>/` instance files, `solutions/` (optimal, best known
and lower-bound values) and a `manifest.json` with SHA-256 sums. Set names that exist in
both formats (`j30`) need the prefix: `sm:j30` or `mm:j30`.

Notes on the PSPLIB files:

* `mm:j30` contains 88 instances without any feasible mode assignment; the exact
  non-renewable check identifies exactly these 88 (they have no solution values).
* Some multi-mode archives lack a few instances that the solution files list
  (for example `mm:m2` has 481 of 551); those rows carry the PSPLIB placeholder 16384.
* `j30lb.mm` holds only a header, so `mm:j30` has upper bounds but no lower bounds.

## Quick start

```python
import numpy as np
import psplib_sim as ps

env = ps.SchedulingEnv(["sm:j30", "mm:j10"], seed=0)  # RCPSP and MRCPSP mixed
obs, info = env.reset()
rng = np.random.default_rng(0)
while True:
    action = int(rng.choice(obs.legal_actions))  # your policy here
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
print(info["makespan"], info.get("best_known"), info["schedule"].validate().ok)
```

No data downloaded yet? `ps.toy_instance("toy_sm")` / `"toy_mm"` are small bundled
instances, and `ps.SchedulingEnv([ps.toy_instance("toy_mm")])` works offline.

## The environment

```python
env = ps.SchedulingEnv(
    instances,  # set spec(s), folder, glob, file, Instance(s) or InstancePool
    scheme="parallel",  # "parallel": clock + WAIT; "serial": serial SGS
    preprocess=True,  # remove non-executable / dominated modes, redundant resources
    nr_check="auto",  # non-renewable masking: "auto" | "exact" | "bound" | "none"
    reward_fn=ps.placeholder_reward,
    cpm=True,  # dynamic ES/EF/LS/LF/TF in job features and info["cpm"]
    cpm_basis="min",  # durations of unstarted multi-mode jobs: "min" | "max" | "mean"
    duration_sampler=None,  # e.g. ps.TriangularFactor() for stochastic durations
    auto_skip=True,  # skip ahead when nothing can start
    auto_forced=False,  # also apply moves that are the only legal one
    max_steps=None,  # truncate after this many decisions
    obs_level="graph",  # "mask" skips features (fast rollouts)
    sampling="random",  # "random" | "shuffle" | "ordered" over the pool
    seed=0,
)
obs, info = env.reset(seed=None, instance=None)  # instance: Instance, path or pool index
obs, reward, terminated, truncated, info = env.step(action)
```

### Actions

There is no fixed `Discrete(n)`. An action is the **index of a mode node**: "start
this mode of its job now". `WAIT = n_modes` (one past the last mode, `env.WAIT`,
`obs.wait_action`). `obs.action_mask[n_modes + 1]` tells what is legal and
`obs.legal_actions` lists it; an illegal action raises `IllegalActionError`.
`env.step((job, mode_number))` (0-based job, 1-based mode as in the file) and
`env.step("wait")` also work.

**Parallel scheme (default).** The clock `t` only takes values where something
changes. START begins a job at `t` if it is eligible (all predecessors finished), its
mode fits the free renewable capacity and the non-renewable budget can still be met.
**WAIT** jumps to the next completion time; it is legal whenever a job is running,
**even when jobs could start**, and jobs passed over stay eligible. Every job of an
active schedule starts at 0 or at a completion time, so START/WAIT can reach every
active schedule, including an optimal one. With `auto_skip=True` the clock moves on by
itself when nothing can start, so the agent is only asked when it has a choice.

**Serial scheme.** Each START places the job in that mode at its earliest
precedence- and resource-feasible time (serial schedule generation). There is no
clock, so WAIT is never legal. The schedules reached are again all active schedules.

`info["dt"]` is the time advanced by a step, including automatic moves (clock in the
parallel scheme, makespan increase in the serial one). The `dt` values of an episode
add up to the makespan. At the end `info` holds `makespan`, `schedule` (on the original
instance and mode numbers), `lb`, `gap_lb` and, for PSPLIB sets, `best_known`,
`optimal` and `gap`. `dead_end` is true only if a non-exact non-renewable check let an
episode run into a state where the budget cannot be met.

### Observations (size independent)

An `Observation` is a heterogeneous graph in plain numpy:

| array | shape | content |
|---|---|---|
| `job_x` | `[n_jobs, 12 (+5 with cpm)]` | status one-hot, progress, remaining time / LB, graph ratios, startable now; with `cpm`: ES, EF, LS, LF relative to `t` and total float, all / LB |
| `mode_x` | `[n_modes, 10]` | duration / LB, legal now, budget still feasible, chosen, demand / capacity ratios, fits now |
| `resource_x` | `[K + L, 5]` | type, free capacity or budget left / capacity, pending demand, load or slack |
| `global_x` | `[7]` | t / LB, fractions finished / started / eligible, WAIT allowed, scheme, fraction of legal modes |
| `action_mask` | `[n_modes + 1]` | legal actions, last entry WAIT |
| `graph` | `StaticGraph` | precedence edges, mode→job map, mode→resource edges weighted by demand / capacity (built once per instance, also in `info["graph"]` at reset) |

Feature names are in `psplib_sim.observation` (`JOB_FEATURES`, `MODE_FEATURES`, ...).
All features are ratios, so they mean the same in every set. For models:

```python
batch = ps.collate([obs_a, obs_b, obs_c])  # PyG-style: stacked nodes, offset edges, *_batch vectors
g, action = batch.split_action(flat_index)  # back to (graph, env action)
p = obs.to_padded(max_jobs=122, max_modes_per_job=3, max_resources=6)  # fixed-size arrays + masks
env.step(p.to_env_action(padded_index))
```

`VecSchedulingEnv(instances, n_envs=8)` steps several environments with auto-reset
(the final observation and info are in `info["final_observation"]` /
`info["final_info"]`).

### CPM and total float

```python
r = ps.compute_cpm(instance, mode_basis="min")  # static: r.es, r.ef, r.ls, r.lf, r.tf, r.length
r.critical_jobs  # TF == 0, ordered by ES
env.cpm()  # from the current state of an env (sim.cpm() for a Simulator)
```

The dynamic version keeps the actual start (and finish) of started jobs, does not let
unstarted jobs start before the clock, and uses `mode_basis` durations for unstarted
multi-mode jobs (`"min"`, `"max"`, `"mean"` or one mode per job). The deadline of the
backward pass defaults to the project length, so TF ≥ 0. Resources are ignored, as in
classic CPM. With `cpm=True` the env adds these values to the job features and returns
them raw in `info["cpm"]` at no extra kernel call.

### Rewards

```python
def makespan_reward(tr: ps.Transition) -> float:
    return -tr.dt / tr.lb  # the episode return is -makespan / LB


env = ps.SchedulingEnv("sm:j30", reward_fn=makespan_reward)
```

A `Transition` carries `action`, `t_before`, `t_after`, `dt`, `terminated`,
`dead_end`, `lb`, the simulator after the step and the step's `info`. A reward object
with a `reset(sim)` method is also told about every reset.

### Stochastic durations

```python
env = ps.SchedulingEnv("sm:j30", duration_sampler=ps.TriangularFactor(0.8, 1.0, 1.6))
```

A sampler `sampler(instance, rng) -> int array[n_modes]` draws the actual duration of
every mode at reset (common random numbers across policies; `clone()` copies the RNG).
The agent sees nominal durations and how long running jobs have run. Built in:
`UniformFactor`, `TriangularFactor`, `LognormalFactor`. Stochastic durations need the
parallel scheme, and preprocessing then skips the mode-dominance rule.

## Simulator: search, rollouts, heuristics

`Simulator` is the engine under the env, without observations:

```python
inst = ps.reduce_instance(ps.InstancePool("mm:j20")[0])
sim = ps.Simulator(inst, scheme="parallel")
sim.legal_actions()
sim.action_mask
sim.t
sim.status
sim.free_capacity
sim.budget_left
child = sim.clone()  # independent copy, one memcpy
snap = sim.snapshot()
sim.restore(snap)
value = sim.rollout("lft", passes=32, seed=0)  # best of 32 numba rollouts, sim unchanged
sim.start(job=3, mode_number=2)
sim.wait()
sched = sim.schedule()  # Schedule: start, finish, mode; .validate(); .plot_gantt()
```

`examples/lookahead_search.py` in the source distribution builds a rollout-lookahead
agent from these calls.

Heuristics (also good RL baselines):

```python
res = ps.solve(instance, rule="lft", mode_rule="shortest", scheme="serial", passes=1000)
res.makespan, res.schedule
```

Priority rules: `lft`, `lst`, `mts`, `grpw`, `spt`, `lpt`, `est`, `random` or an array of
priorities; mode rules: `shortest`, `least_nr`, `random`. `passes > 1` adds regret-based
biased random sampling after a deterministic first pass.

## Command line

```bash
psplib-sim benchmark --set sm:j30 --rule lft --scheme serial --passes 1000
psplib-sim benchmark --set c15 --set mm:j20 --mode-rule least_nr --csv results.csv
psplib-sim benchmark --profile          # engine / env / rollout speed on this machine
psplib-sim info sm:j60
```

`benchmark` prints the average and maximum % gap to the best known value (optimum
where proven), how often it was matched, the gap to the instance lower bound, the
number of schedules and the run time. For example, serial LFT with 100 passes gives
1.5% above the optimum on the first 100 j30 instances, and one pass 5.6% on all 480.

## Instances and pools

```python
inst = ps.load_instance("path/to/j3010_1.sm")  # .sm or .mm
inst.n_jobs, inst.n_modes, inst.n_renewable, inst.n_nonrenewable, inst.lb
pool = ps.InstancePool(["sm:j30", "mm:j10", "my/folder", "my/*.mm"])
train, val, test = pool.split((0.8, 0.1, 0.1), by="parameter")  # unseen parameter groups in test
custom = ps.Instance.from_data(modes=..., successors=..., r_cap=[4], n_cap=[])
```

Jobs are 0-based in the API; mode numbers (`mode_number`) are 1-based as in the files.
PSPLIB values are attached to instances from sets (`inst.meta["best_known"]`,
`["optimal"]`, `["bounds"]`).

## Performance

`psplib-sim benchmark --profile` on a Windows laptop (Python 3.11, numba 0.68), after
warm-up, µs per call (best of three runs). Timings vary with the machine and its
load; run the profile to get yours.

| set | jobs | `Simulator.step` | env step (mask) | env step (graph + CPM) | full rollout, parallel | full rollout, serial |
|---|---|---|---|---|---|---|
| sm:j30 | 32 | 5.6 | 13.9 | 28.5 | 31 | 23 |
| sm:j60 | 62 | 4.9 | 12.4 | 27.7 | 62 | 50 |
| sm:j120 | 122 | 5.7 | 11.6 | 30.4 | 141 | 105 |
| mm:j10 | 12 | 7.1 | 19.4 | 40.7 | 46 | 41 |
| mm:j20 | 22 | 13.3 | 21.4 | 38.3 | 132 | 135 |
| mm:n3 | 18 | 31.8 | 44.9 | 56.8 | 502 | 462 |

Without numba (`NUMBA_DISABLE_JIT=1`) the same code runs as plain Python and gives
identical results, only much slower.

## Development

```bash
pip install -e ".[dev,plot]"
psplib-sim download --all          # optional: enables the `data` tests
pytest -m "not slow"               # quick suite; `pytest` runs everything (a few minutes)
ruff check . && ruff format --check .
```

Tests never use the network; tests marked `data` are skipped when sets are missing.
numba caches compiled kernels next to the sources (`*.nbi`, `*.nbc`) and does not
always notice when a kernel in another module changes. After editing anything in
`_kernels/`, delete those files.

## Credit

The benchmark instances and solution values are from PSPLIB:

> R. Kolisch and A. Sprecher (1997). PSPLIB – A project scheduling problem library.
> *European Journal of Operational Research* 96(1), 205–216.

Preprocessing follows A. Sprecher, S. Hartmann and A. Drexl (1997), *An exact algorithm
for project scheduling with multiple modes*, OR Spektrum 19, 195–203. Please cite
PSPLIB when you publish results on its instances. psplib-sim is not affiliated with
PSPLIB or TUM.

## License

Apache-2.0. The PSPLIB data you download is subject to the terms of the PSPLIB website.
