# Truncated primal simplex on a large case: server guide

This guide explains how to run `server.sh` / `server.jl` on a large energy-system case
with Xpress, what the script does, every setting it accepts, what it writes, and how to
change it to test other things.

For the first session on the server (clone, smoke test, first real run), follow
[SERVER_WALKTHROUGH.md](SERVER_WALKTHROUGH.md). It also shows how to run everything from
the Julia REPL instead of bash, with all settings in one file,
[server_config.jl](server_config.jl).

## 1. What the experiment tests

Near-optimal alternatives (SPORES and HSJ) are found by solving one LP per alternative.
The LPs differ only in their objective, and all share a cost budget:
`cost <= (1 + eps) * optimal cost`.

On this case, nothing can be solved exactly. Barrier with full crossover, or simplex
without a time limit, does not finish in weeks. The experiment therefore asks this:
**if every alternative gets only a fixed amount of primal simplex time, how much of the
achievable improvement does it reach, and how good is the resulting set of
alternatives?**

The script does four things.

1. **Barrier for the cost optimum, without crossover.** It converges to the accuracy you
   set (`NOA_BAR_GAPSTOP`, `NOA_BAR_PRIMALSTOP`), or stops at `NOA_BASE_TIME`. Its point
   and cost are taken as "good enough". The cost sets the budget, exactly as
   NearOptimalAlternatives (NOA) does.
2. **A few crossover iterations, for a basis only.** Crossover starts from the barrier
   solution and stops after `NOA_CROSSOVER_ITERS` iterations (default 1). It runs
   without the simplex clean-up that normally follows crossover. The resulting basis is
   not optimal, and may not even be primal feasible.
3. **Primal simplex for every alternative, warm-started.** The first alternative starts
   from that basis. Each later one continues from where the previous one stopped,
   because only the objective changes. If the starting basis is not primal feasible,
   primal simplex first restores feasibility. Every solve has a time limit, and the
   point the solver stopped at becomes the alternative.
4. **Checks on every point.** A point is used only if it is feasible:
   - **By default (`NOA_CHECK_FEAS=solver`)**, the solver is asked how many constraints
     the point violates (Xpress: `PRIMALINFEAS`), and it must be 0. This is cheap.
   - **With `NOA_CHECK_FEAS=full`**, every constraint is evaluated in Julia instead.
     That is exact, but takes about 30 s per point on a model with 15 million
     constraints. The point is then accepted with the same accuracy as the barrier
     point: up to `max(NOA_FEAS_TOL, NOA_FEAS_FACTOR x the barrier point's largest
     violation)`.
   - **Violations are relative to each row's size:** the largest of 1, its bound and its
     activity (the sum of |coefficient x value|). Solvers measure feasibility this way:
     an energy balance with right-hand side 0 but terms of thousands of MW is measured
     against those terms.
   - **The barrier point itself is always checked in full**, once. If barrier did not
     report OPTIMAL and its point violates a constraint by more than `NOA_MAX_BASE_VIOL`,
     the run stops; with OPTIMAL, a large violation only gives a warning that names the
     constraint.
   - A point that is not feasible yet ("no point") is not used, and the solve continues.

There is no exact optimum to compare with, so the measurements are relative.

- **Trajectory mode.** Every alternative is solved up to each checkpoint in
  `NOA_CHECKPOINTS` (cumulative seconds), and the objective is recorded at each.
  Progress at a checkpoint is the share of the improvement reached by the last
  checkpoint. If progress is already near 1 at the early checkpoints, the solve has a
  long tail, and stopping early loses little. The next alternative starts from the
  point at the last checkpoint.
- **Pipeline mode.** The whole set is generated once for every limit in `NOA_LIMITS`,
  using that many seconds per alternative. It reports the total time, how many
  alternatives were cut off, how many use the whole budget, and how diverse and spread
  out the set is.

All runs, both methods and every limit, start from the same saved basis, so barrier
and crossover run only once.

NOA's own `generate_alternatives_optimization!` is not used. Xpress.jl reports an LP
stopped at a limit as having no solution, so JuMP cannot read the point, and NOA would
then finish the solve without the limit. The script instead reads the point from Xpress
directly. It builds the SPORES and HSJ objectives exactly as NOA does, with
`subproblem_weights` in `run.jl`.

## 2. Assumed timings and the defaults that follow from them

The defaults are set for this case and these expectations:

| Assumption | Default that follows | Variable |
|---|---|---|
| Barrier for the cost optimum takes **about 20 minutes**. It runs once per run of the script. | Safety time limit of **3600 s (1 h)**, three times the expected time. Barrier normally stops earlier, at its own tolerances. | `NOA_BASE_TIME` |
| The run may take **about a day**, so there is time for **100 alternatives per method**. More data points show better whether the approach works. | 100 alternatives per method and run | `NOA_N_ALT` |
| Primal simplex gets **5 minutes per alternative**. | Trajectory checkpoints at **30, 60, 120, 180 and 300 s**: progress within the 5 minutes, relative to where the solve is at 300 s. The trajectory run also gives the complete set with 5 minutes per alternative, because each alternative continues from the previous one's 300 s point. | `NOA_CHECKPOINTS` |
| A shorter limit is the natural comparison. | One pipeline run with **60 s** per alternative: a second complete set of 100, to compare with the 5-minute set. | `NOA_LIMITS` |

All these defaults are set in `server.jl`, so they hold however the script is started
(`server.sh`, `server_config.jl`, or by hand).

**The runs, in order:** first the trajectory of each method, then the pipeline of each
method. Every run starts from the same saved basis. If the run has to be stopped
early, the trajectories of both methods are then already complete.

| # | Run | Alternatives | Time per alternative | Time |
|---|---|---|---|---|
| 1 | SPORES trajectory (the 5-minute set) | 100 | 300 s, recorded at 30/60/120/180/300 s | 8.3 h |
| 2 | HSJ trajectory (the 5-minute set) | 100 | 300 s, recorded at 30/60/120/180/300 s | 8.3 h |
| 3 | SPORES pipeline (the 1-minute set) | 100 | 60 s | 1.7 h |
| 4 | HSJ pipeline (the 1-minute set) | 100 | 60 s | 1.7 h |

**Expected run time with the defaults:**

| Part | Time |
|---|---|
| Building the model | depends on the case, usually minutes |
| Barrier, once | about 20 min (at most 60 min) |
| Crossover, 1 iteration, and the self-check | seconds |
| Trajectories | 2 x 100 x 300 s = 16.7 h |
| Pipelines | 2 x 100 x 60 s = 3.3 h |
| Reading and checking every point (6 per alternative) | a few seconds each with the default check (in `check_time`) |
| **Total** | **about 20.5 h**, plus building the model |

An alternative that reaches its optimum before the limit takes less time, so the real
total can be lower. Reading each point and asking the solver about its feasibility takes
a few seconds on a large model, about 1,200 times. The full check
(`NOA_CHECK_FEAS=full`) would take about 30 s per point on a model with 15 million
constraints, which would add about 10 h. Look at `check_time` in `trajectory.csv` after
the first alternatives.

Extra slices are added when a point is not feasible yet. This mostly happens for the
first alternative, while primal simplex repairs the basis from one crossover iteration.
They can add up to `NOA_MAX_EXTRA` x 30 s per alternative in the trajectory (the first
checkpoint), and `NOA_MAX_EXTRA` x the limit in the pipeline.

**To change the timings:**

- **Barrier takes longer or shorter.** Set `NOA_BASE_TIME` to about three times the
  expected barrier time, e.g. `NOA_BASE_TIME=7200` for a barrier of about 40 min. To
  make barrier itself faster, loosen its tolerance, e.g. `NOA_BAR_GAPSTOP=1e-5`; the
  cost optimum is then less accurate.
- **Another simplex limit, e.g. 10 minutes.** Set `NOA_CHECKPOINTS=60,120,300,600`. The
  last checkpoint is the limit. Keep `NOA_LIMITS` at a shorter limit to compare with,
  e.g. `60` or `300`.
- **Fewer or more alternatives.** `NOA_N_ALT=50` halves the run time; 200 doubles it.
- **Fit a shorter time budget.** Run one method (`NOA_METHODS=Spores`), drop the
  comparison set (`NOA_MODES=trajectory`), or lower `NOA_N_ALT`.
- **Change the permanent defaults** instead of setting variables every time: edit the
  defaults near the top of `server.jl` (`NOA_N_ALT`, `NOA_CHECKPOINTS`, `NOA_LIMITS`,
  `NOA_BASE_TIME`, ...), or the values in `server_config.jl` for the Julia route.
- **Re-estimate the run time** with
  `methods x NOA_N_ALT x (last checkpoint + sum of NOA_LIMITS)` + barrier. The log
  prints the alternatives' part at the start.

Every run of the script solves barrier again, about 20 min. Testing several settings,
e.g. different crossover iterations, therefore costs 20 min each on top of the
alternatives.

## 3. Requirements and setup

- **Julia 1.11.** Run everything from the repository root.
- **Xpress:** a licensed installation, with `XPRESSDIR` pointing to it. If the license
  is not found automatically, also set `XPAUTH_PATH`. Xpress 9 is recommended: the
  script uses `XPRScrossoverlpsol` to run crossover from the barrier solution. With an
  older Xpress it falls back to barrier plus limited crossover in a single solve (see
  section 10).
- **Data:** a Tulipa case folder in the format of TulipaEnergyModel 0.23 (the latest
  release; its Norse example is used for the smoke test). The script uses its own
  environment, `experiments/truncated_simplex/server_env`, which pins
  TulipaEnergyModel 0.23. The rest of `experiments/truncated_simplex` uses 0.22 for the
  paper's Norse data.
- **Profiles in wide format** are prepared automatically. If the case has a
  `profiles-wide.csv` (columns `milestone_year`, `timestep` and one per profile) and no
  representative-period tables, the script first does what the case's owners do with
  TulipaClustering:
  1. drop the index column `column000`;
  2. convert the profiles to Tulipa's long `profiles` table;
  3. build one representative period over the whole horizon (`dummy_cluster!`).

  Then Tulipa fills in its defaults as usual. The log says `profiles in wide format:
  ...` when this happens. Set `NOA_WIDE_PROFILES=0` to skip it.
- **Internet on the first run.** `server.sh` installs the environment and adds the
  Xpress.jl package to it. If the server has no internet, run `server.sh smoke` once
  on a machine that has it, with the same depot (`JULIA_DEPOT_PATH`).

## 4. Running

```bash
# 1. Smoke test, a few minutes: checks Julia, Xpress and every step on Norse.
bash experiments/truncated_simplex/server.sh smoke

# 2. The real run.
NOA_DATA=/path/to/case NOA_THREADS=32 NOA_BAR_GAPSTOP=1e-6 \
  bash experiments/truncated_simplex/server.sh

# The same, surviving a logout:
NOA_DATA=/path/to/case NOA_THREADS=32 nohup bash experiments/truncated_simplex/server.sh > run.out 2>&1 &
```

Read `results/smoke_xpress/selfcheck.txt` after the smoke test (section 7). Results
are written as each alternative finishes, so a run that is stopped still leaves its
data. To rebuild the report from them, run with `NOA_MODES=summary` (section 8).

**Run time.** With the defaults it is about 20.5 h: 20 min of barrier and 20 h of
alternatives, plus building the model and the feasibility checks. Section 2 has the
breakdown and the formula. The log prints the alternatives' part at the start.

## 5. Settings

All settings are environment variables. Defaults are in brackets.

### Data and model

| Variable | Default | Meaning |
|---|---|---|
| `NOA_DATA` | (required; Norse for `smoke`) | Tulipa input folder (TulipaEnergyModel 0.23 format). |
| `NOA_METHODS` | `Spores,HSJ` | Methods to run, comma-separated. |
| `NOA_N_ALT` | `100` | Alternatives per method and run. |
| `NOA_EPS` | `0.2` | Optimality gap: the budget is (1 + eps) x the barrier cost. |
| `NOA_UB_FACTOR` | `10` | SPORES needs an upper bound on every investment. A decision without one gets this factor times its capacity at the cost optimum (or times the largest capacity if it is 0). Set it to empty to require bounds in the data. Must be at least 1. |
| `NOA_WIDE_PROFILES` | `1` | Prepare profiles in wide format (`profiles-wide.csv`) with TulipaClustering before building the model (section 3). `0` skips it. |

Integer investment decisions are relaxed to continuous ones. Diversity is measured in
GW of investment capacity of assets and transport flows.

### Solver

| Variable | Default | Meaning |
|---|---|---|
| `NOA_SOLVER` | `xpress` | `xpress`, or `highs` for testing on a laptop (section 8). |
| `NOA_THREADS` | solver default | Xpress `THREADS`. |

### Cost optimum: barrier and crossover

| Variable | Default | Meaning |
|---|---|---|
| `NOA_BASE_TIME` | `3600` | Time limit for barrier, in seconds: three times the expected 20 min (section 2). A safety net: it is better to let barrier stop at its tolerances (below). If it hits the limit, the solution may be poor or missing. |
| `NOA_BAR_GAPSTOP` | Xpress automatic | Xpress `BARGAPSTOP`: the relative duality gap at which barrier counts as converged. Larger values stop earlier with a less accurate cost optimum, e.g. `1e-5`. |
| `NOA_BAR_PRIMALSTOP` | Xpress automatic | Xpress `BARPRIMALSTOP`: the primal infeasibility tolerance. |
| `NOA_BAR_DUALSTOP` | Xpress automatic | Xpress `BARDUALSTOP`: the dual infeasibility tolerance. |
| `NOA_CROSSOVER_ITERS` | `1` | Crossover iterations used to obtain the starting basis. Empty means full crossover. |

### Alternatives

| Variable | Default | Meaning |
|---|---|---|
| `NOA_MODES` | `trajectory,pipeline` | Which experiments to run; `summary` only rebuilds the report from existing results. |
| `NOA_CHECKPOINTS` | `30,60,120,180,300` | Trajectory: cumulative seconds per alternative at which the objective is recorded. Increasing. The last one is the time limit and the reference (section 2). |
| `NOA_LIMITS` | `60` | Pipeline: one whole run per value, with that many seconds per alternative. |
| `NOA_MAX_EXTRA` | `10` | If there is no feasible point at the last checkpoint or limit, the solve continues in extra slices of the first checkpoint's length (pipeline: the limit), at most this many. After that the run stops and the next run starts. |
| `NOA_ALT_PRESOLVE` | `0` | Xpress `PRESOLVE` for the alternatives. Off by default: a solve stopped at a limit must leave the problem in its original form, so that the point and the basis match it. |
| `NOA_RESTORE` | `basis` | How a run returns to the start. `basis` reloads the saved basis, or starts from a crash basis if none was saved. `rebuild` rebuilds the model and repeats barrier and crossover for every run, which costs the full base time each time. |

### Checks

| Variable | Default | Meaning |
|---|---|---|
| `NOA_CHECK_FEAS` | `solver` | How each alternative's point is checked (section 1). `solver`: the solver's own count of violated constraints must be 0 (cheap). `full`: every constraint is evaluated in Julia (exact, about 30 s per point on a model with 15 million constraints). `off`: every point is accepted. The barrier point is always checked in full, unless `off`. |
| `NOA_FEAS_TOL` | `1e-5` | Smallest tolerance of the full check, relative to each row's size (the largest of 1, its bound and its activity). |
| `NOA_FEAS_FACTOR` | `1` | The tolerance is at least this factor times the barrier point's largest violation. |
| `NOA_MAX_BASE_VIOL` | `1e-3` | If barrier did not report OPTIMAL and its point violates a constraint by more than this (relative), the run stops: barrier did not converge, so its cost cannot set the budget. With OPTIMAL, a larger violation only gives a warning naming the constraint. |
| `NOA_SELFCHECK` | `1` | Run the self-check (section 7) first. |
| `NOA_SELFCHECK_ITERS` | `50` | Primal simplex iterations in the self-check. |
| `NOA_FORCE_RAW` | `0` | `1` always reads points directly from the solver, even when JuMP has them (used to test that path with HiGHS). |

### Output

| Variable | Default | Meaning |
|---|---|---|
| `NOA_SERVER_OUT` | `experiments/truncated_simplex/results/<case folder>_server` | Output folder. |
| `NOA_OVERWRITE` | `0` | The script refuses to write into a folder that already has results, unless this is `1`. |

`server.jl` reads settings from `run.jl` as well. Of those, only the ones listed above
matter. `NOA_BASE_ALGO`, `NOA_CONFIGS`, `NOA_MEASURE` and `NOA_OUT` are ignored.

## 6. Output

Everything is in `NOA_SERVER_OUT`.

| File | Content |
|---|---|
| `report.md` | Readable summary: the base solve, the self-check, the trajectory tables and the table of complete sets. |
| `log.txt` | The full log. |
| `base.csv` | The base solve: model size, barrier time, status and cost, the barrier point's largest violation, the feasibility tolerance used, the crossover limit and time, and whether a basis was saved. |
| `selfcheck.txt` | The self-check results. |
| `trajectory.csv` | One row per solve slice (columns below). |
| `pipeline.csv` | The same columns, with `limit`. |
| `summary.csv` | One row per complete set (method, run, limit), with the numbers of the table of sets. |
| `points/*.csv` | Capacity (GW) per investment decision: the cost optimum and every alternative, per run. |

The columns of `trajectory.csv` and `pipeline.csv` (`method,[limit,]alt,...`):

| Column | Meaning |
|---|---|
| `checkpoint` | The checkpoint (seconds) this row ends at. Negative for an extra slice. |
| `cumulative_time` | Wall time spent on this alternative so far. |
| `solve_time` | Wall time of this slice. |
| `iterations` | Simplex iterations of this slice (-1 if the solver does not report them). |
| `status` | Solver status: `TIME_LIMIT`, `OPTIMAL`, ... |
| `feasible` | Whether the point passed the feasibility check. |
| `max_violation` | With the default check, the solver's sum of infeasibilities; with `NOA_CHECK_FEAS=full`, the largest relative violation. |
| `f_start` | The alternative's objective at its starting point (the previous alternative). |
| `f` | The objective at this point. NaN if the point is not feasible. |
| `cost_ratio` | The point's cost divided by the barrier cost (at most 1 + eps). |
| `check_time` | Time spent reading and checking the point. |

### Reading the results

- **Trajectory.** The report shows, per alternative, progress at each checkpoint
  relative to the last one. If the mean is already 0.8 to 0.9 at 30 or 60 s, the tail
  is long, and a short limit loses little. A "-" means no feasible point yet, which is
  typical for the first alternative when the starting basis is not primal feasible.
  "Improvement by the last checkpoint" shows how much the objective moved at all.
- **Sets of alternatives.** One row per complete set: the trajectory set (5 min per
  alternative with the defaults) and each pipeline set (1 min). The things to compare:
  - Total time.
  - "Stopped at the limit": how many alternatives were cut off.
  - "On budget": exact alternatives always use the whole budget, and cut-off ones
    often do not yet.
  - Distinct alternatives, pairwise distances, and "Extent": the sum over decisions of
    the range across the set, which measures how much of the space the set spans.

  A short limit is attractive if it saves much time while extent and pairwise distance
  stay close to those of the 5-minute set.

## 7. The self-check

Before the experiment, the script runs `NOA_SELFCHECK_ITERS` primal simplex iterations
from the saved basis, twice. It then checks four things.

| Line | Meaning if it fails |
|---|---|
| the stopped point can be read | Xpress returned no point. Common while simplex is still restoring feasibility. If the base check passed, the reader itself works; see `log.txt`. |
| the stopped point satisfies all constraints | The starting basis (from truncated crossover) is not primal feasible. That is expected with few crossover iterations: the first alternative then needs time to restore feasibility, and its early checkpoints show "-". If it persists, raise `NOA_CROSSOVER_ITERS`. |
| objective ... -> ... | The objective did not improve: unusual, look at `log.txt`. |
| reloading the basis repeats the solve | Runs do not start from exactly the same state, so comparisons between runs are slightly less clean. The results are still valid. |

When the case is loaded, the script also compares the point it reads directly from
Xpress with JuMP's values. If they differ, it stops with an error, because every later
point would be read wrongly.

## 8. Recipes: testing other things

**Longer time limits for simplex.** See section 2 for the 5-minute default. For example,
10 minutes per alternative, compared with 5:
```bash
NOA_CHECKPOINTS=60,120,300,600 NOA_LIMITS=300 ...
```
With 100 alternatives this costs 2 x 100 x (600 + 300) s, about 50 h, plus barrier.
Lower `NOA_N_ALT` or run one method to fit the time you have.

**One method, fewer alternatives.** `NOA_METHODS=Spores NOA_N_ALT=20`

**Only one experiment.** `NOA_MODES=trajectory` (the tail question) or
`NOA_MODES=pipeline` (the whole-set comparison).

**More crossover before simplex.** `NOA_CROSSOVER_ITERS=100` (or `1000`, or empty for
full crossover). This tests whether a better starting basis pays for its cost: compare
`crossover_time` in `base.csv` and the first alternative's trajectory across runs. Use
a separate `NOA_SERVER_OUT` per setting.

**A more or less accurate cost optimum.** `NOA_BAR_GAPSTOP=1e-4` (faster, looser
budget and looser feasibility tolerance) against `1e-7` (slower, tighter). The cost
and the violation are in `base.csv`.

**A different budget.** `NOA_EPS=0.1`

**Checking points.** The default check asks the solver for its infeasibility count and
is cheap. `NOA_CHECK_FEAS=full` checks every constraint in Julia, which is slow on a huge
model. `NOA_CHECK_FEAS=off` accepts every returned point. Alternatively, raise `NOA_FEAS_TOL` if points that
are feasible for practical purposes are being rejected.

**Presolve for the alternatives.** `NOA_ALT_PRESOLVE=1`. Only do this if the smoke test
and self-check still pass: a stopped presolved problem can return its point and basis
in presolved form.

**Rebuild the report.** `NOA_MODES=summary NOA_SERVER_OUT=<folder>` re-reads the CSV
files and rewrites `report.md` and `summary.csv`.

**Several settings side by side.** Give each its own `NOA_SERVER_OUT` and run them one
after another. Runs at the same time compete for memory bandwidth and distort the
timings.

**Test on a laptop without Xpress.** `NOA_SOLVER=highs bash .../server.sh smoke`.
HiGHS cannot limit crossover iterations, so it runs full crossover; everything else is
the same.

### Changing the code

`server.jl` is organised in sections. What to edit for common changes:

| To change | Edit |
|---|---|
| Xpress controls for barrier | `use_barrier!` |
| Crossover (controls, how the basis is obtained) | `crossover_basis!` |
| Controls for the alternatives' primal simplex | `prepare`, after `use_primal_simplex!` (and `use_primal_simplex!` in `run.jl`) |
| Solver-wide controls (threads, base time limit) | `make_optimizer` in `run.jl` |
| The objectives (SPORES, HSJ, or a new method) | `subproblem_weights` in `run.jl` |
| How a run returns to its start | `start_run!` |
| What is recorded per slice | `solve_alternative!` and `REC_COLS` |
| The diversity measures and report tables | `summarize_server` |
| How the case is read (another Tulipa version, other investment variables) | `load_case` in `run.jl` |
| Another solver | `raw_solution`, `get_basis`, `load_basis!`, `cold_start!`, `use_barrier!`, `crossover_basis!` |

## 9. Troubleshooting

| Message | Cause and fix |
|---|---|
| `XPRESSDIR is not set` | Point `XPRESSDIR` to the Xpress installation (and set `XPAUTH_PATH` for the license if needed). |
| `Pkg.add("Xpress")` fails | Xpress.jl cannot find the library. Check `XPRESSDIR`; the error shows the path it tried. |
| `SPORES needs an upper bound on every investment` | `NOA_UB_FACTOR` is empty and the data has unbounded investments. Set `NOA_UB_FACTOR=10`. |
| `barrier (...) gave no solution` | Barrier hit `NOA_BASE_TIME` without a usable point. Raise the time, or loosen `NOA_BAR_GAPSTOP` / `NOA_BAR_PRIMALSTOP` so it converges in time. |
| `the barrier point violates the constraints by ...` | Barrier stopped without converging. Give it more time (`NOA_BASE_TIME`) or a tighter `NOA_BAR_PRIMALSTOP`, and look at the barrier status in the message. |
| `DataValidationException ... milestone_year ... rep_periods_data` | The representative-period tables are missing or old. If the case has wide profiles, check that the file is called `profiles-wide.csv`, so the preparation step finds it. |
| `the solution read directly from xpress does not match JuMP's` | The direct reader maps columns wrongly for this Xpress.jl version. Send `log.txt`; the run cannot continue safely. |
| `no basis: every run starts primal simplex from a crash basis` | Crossover gave no basis. The run continues, but the first alternatives start without a warm start. See `log.txt` for the crossover return codes. |
| `no feasible point, run stopped` | Primal simplex did not restore feasibility within the last checkpoint plus `NOA_MAX_EXTRA` extra slices. Use longer checkpoints or limits, more crossover iterations, or a higher `NOA_MAX_EXTRA`. |
| `already has results` | Use a new `NOA_SERVER_OUT`, or set `NOA_OVERWRITE=1` to replace the results. |
| Feasibility checks take very long | `NOA_CHECK_FEAS=0` (see section 8). |

If something fails on the server, send `log.txt`, `selfcheck.txt` and `base.csv` from
the output folder.

## 10. Status and limitations

- **Testing.** The whole procedure was tested with HiGHS, on the Norse case of
  TulipaEnergyModel 0.23. The Xpress-specific parts follow the Xpress and Xpress.jl
  documentation but could not be run without a license. The smoke test is there to
  catch differences before the long run.
- **Older Xpress.** Without `XPRScrossoverlpsol`, barrier and the limited crossover run
  as one solve. The cost and point recorded are then those after crossover, not the
  barrier's (noted in `base.csv`, column `crossover_in_barrier_solve`).
- **Relative measures.** All precision measures are relative to the longest time given,
  not to the true optimum, which is unknown.
- **Timing.** Times are wall-clock times on the server. Other jobs on the same machine
  affect them.
