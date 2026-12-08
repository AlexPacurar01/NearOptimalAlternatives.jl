# Truncated primal simplex between alternatives

This experiment tests one idea for making near-optimal alternatives faster to
generate. NearOptimalAlternatives.jl (NOA) solves one linear program per
alternative, and only the objective changes between them. A primal simplex
solve that starts from the previous alternative stays feasible the whole time.
It can therefore be stopped early and still give a valid alternative, and the
next alternative starts from that point. If simplex improves the objective
quickly but spends a long tail proving optimality, a limit per alternative
should save time while losing little diversity.

The package side is the `time_limit_per_alternative` keyword of
`generate_alternatives_optimization!`, plus `accept_truncated` for
solver-specific limits such as an iteration limit. The script `run.jl`
measures what it buys on a TulipaEnergyModel case.

> **Which script to use**
>
> | Case and solver | Script | Guide |
> |---|---|---|
> | Large case that cannot be solved exactly, with **Xpress** (the server) | `server.sh` / `server.jl` | [SERVER_WALKTHROUGH.md](SERVER_WALKTHROUGH.md) for the first run, [SERVER.md](SERVER.md) for details |
> | Small case (e.g. Norse) with HiGHS or Gurobi, compared against exact solves | `run.jl` | this README |
>
> `run.jl` does not support Xpress. It relies on NOA reading the point of a solve
> stopped at a limit, and Xpress.jl reports such a solve as having no solution, so
> NOA would finish every solve without the limit. `server.jl` reads the point from
> Xpress directly instead. Its environment (`server_env`) also uses TulipaEnergyModel
> 0.23, the latest data format; `run.jl` uses 0.22 for the paper's Norse data.

## What the script measures

For each modelling method (SPORES and HSJ by default) and each solver
configuration, the script:

1. builds the case, relaxes integrality and solves it to optimality, from
   scratch for every configuration, so all of them start from the same optimum;
2. expresses each investment decision as capacity in GW;
3. generates the alternatives and records, per alternative, the solver time,
   the simplex iterations and whether the solve was stopped early;
4. rebuilds each alternative's subproblem afterwards and solves it exactly,
   outside the timing, to see how much of the possible improvement the
   stopped solve achieved.

The configurations are:

| Name | Meaning |
|---|---|
| `default` | The solver's default LP algorithm, no limit. This is what NOA does today. |
| `primal` | Primal simplex, no limit. The exact reference for the limited runs. |
| `time:T` | Primal simplex, at most `T` seconds per alternative. |
| `iter:N` | Primal simplex, at most `N` simplex iterations per alternative. |
| `reltime:F` | `time:T`, with `T` set to `F` times the median alternative time of `primal`. |
| `reliter:F` | `iter:N`, with `N` set to `F` times the median iteration count of `primal`. |

The relative forms adapt to any dataset size, so the defaults need no tuning.
They need the `primal` run of the same method first. Iteration limits are
reproducible on any machine. Time limits depend on the hardware.

## Running it

You need Julia 1.11 and this repository. From the repository root, install
the environment once:

```bash
julia --project=experiments/truncated_simplex -e 'using Pkg; Pkg.instantiate()'
```

Then run the experiment on your data folder:

```bash
NOA_DATA=/path/to/case \
NOA_SOLVER=gurobi NOA_THREADS=8 \
julia --project=experiments/truncated_simplex experiments/truncated_simplex/run.jl
```

Without `NOA_DATA` it runs on the Norse case in `paper/data/Norse`, which
takes a few minutes with HiGHS on a laptop.

### Settings

All settings are environment variables, and all are optional.

| Variable | Default | Meaning |
|---|---|---|
| `NOA_DATA` | `paper/data/Norse` | Folder with the Tulipa input CSV files. |
| `NOA_METHODS` | `Spores,HSJ` | Modelling methods, comma separated. |
| `NOA_CONFIGS` | `default,primal,reltime:0.1,reltime:0.25,reltime:0.5,reliter:0.1,reliter:0.25` | Configurations, run in this order. |
| `NOA_N_ALT` | `10` | Alternatives per run. |
| `NOA_EPS` | `0.2` | Optimality gap: alternatives may cost up to 20% more than the optimum. |
| `NOA_SOLVER` | `highs` | `highs` or `gurobi`. For Xpress, use `server.sh` (see the box at the top). |
| `NOA_THREADS` | solver default | Gurobi threads. Fix it so timings are comparable. |
| `NOA_BASE_ALGO` | `default` | Algorithm for the cost-optimal solve. `ipm` is barrier with crossover, often faster on large cases. `ipm_nox` is barrier without crossover: there is then no basis, so the first alternative's simplex solve starts cold. |
| `NOA_BASE_TIME` | `86400` | Time limit in seconds for every exact solve. |
| `NOA_UB_FACTOR` | none | Upper bound for decisions without an investment limit, as a multiple of their optimal capacity. SPORES needs one on every decision. |
| `NOA_MEASURE` | `1` | Set to `0` to skip the exact re-solves that measure precision. They roughly double the cost of each limited run. |
| `NOA_OUT` | `experiments/truncated_simplex/results/<data folder>` | Output folder. |

### On a server

Each configuration rebuilds and re-solves the case from scratch. On a large
case that cost-optimal solve can dominate, so plan for it. The
configurations can also run as separate jobs that share `NOA_OUT`. Run
`primal` first, because the relative configurations read its results. Then
run the rest in parallel, for example one job per configuration:

```bash
export NOA_DATA=/path/to/case NOA_SOLVER=gurobi NOA_THREADS=8 NOA_OUT=/scratch/truncated
NOA_CONFIGS=default,primal julia --project=experiments/truncated_simplex experiments/truncated_simplex/run.jl
for c in reltime:0.1 reltime:0.25 reltime:0.5 reliter:0.1 reliter:0.25; do
  NOA_CONFIGS=$c julia --project=experiments/truncated_simplex experiments/truncated_simplex/run.jl > log_${c/:/_}.txt 2>&1 &
done
wait
NOA_CONFIGS=none julia --project=experiments/truncated_simplex experiments/truncated_simplex/run.jl   # rebuild the summary
```

To repeat the whole sweep and run the single-solve profile, use
`run_repeats.sh`, then aggregate (see [REPORT.md](REPORT.md), section 9):

```bash
NOA_DATA=/path/to/case NOA_SOLVER=gurobi NOA_REPEATS=3   NOA_PROFILE_FRACTIONS=0.1,0.25,0.5,0.9 bash experiments/truncated_simplex/run_repeats.sh
```

Parallel jobs compete for memory bandwidth, which slows each of them. The
speed-ups are fairest when the reference runs and the limited runs share the
machine in the same way. For a careful comparison, run everything in one job.

### Very large cases (Xpress): `server.sh`

`run.jl` needs exact solves as its reference. On a case where nothing can be solved
exactly, use `server.sh` instead. It runs four steps:

1. barrier for the cost optimum, to a chosen accuracy;
2. a few crossover iterations, only to get a basis;
3. primal simplex for every alternative, warm-started from that basis, with time limits;
4. measurements relative to the longest time given.

It uses its own environment (`server_env`, TulipaEnergyModel 0.23) and Xpress.
**[SERVER.md](SERVER.md)** explains how to run it, every setting, the outputs, and how to
adapt it.

```bash
bash experiments/truncated_simplex/server.sh smoke
NOA_DATA=/path/to/case NOA_THREADS=32 bash experiments/truncated_simplex/server.sh
```

### Barrier base solve and absolute time limits

`compare_base.sh` tests the variant the professor proposed: solve the cost optimum
with barrier, then generate the alternatives with warm-started primal simplex under an
absolute time limit per alternative (30 s and 60 s by default).

It compares three base solves:

- `default`: the solver's default algorithm, the reference.
- `ipm`: barrier with crossover. It gives a basis, so every alternative is warm-started.
- `ipm_nox`: barrier without crossover. There is no basis, so the first alternative
  starts cold.

Every base runs exact primal simplex and the time limits. The solver time of the base
solve is recorded as well, so the totals compare the whole pipeline.

```bash
NOA_DATA=/path/to/case NOA_SOLVER=gurobi NOA_THREADS=16 \
  bash experiments/truncated_simplex/compare_base.sh
```

The result is `results/<case>_base/base_comparison.md`, and the settings are listed at
the top of the script.

Crossover cannot be stopped after one iteration to get a basis. Crossover only
produces a basis when it finishes, so the comparison runs it either fully or not at
all.

## Output

In `NOA_OUT`:

- `report.md` is a table with one row per method and configuration.
- `summary.csv` holds the same numbers for further analysis.
- `<method>/<config>/alternatives.csv`, where a colon in the configuration name
  becomes an underscore in the folder name, has one row per alternative: how the
  solve ended, its solver time and iterations, its cost relative to the
  optimum, and the precision numbers.
- `<method>/<config>/points.csv` has the capacity in GW of every decision, for
  the optimum and every alternative.
- `<method>/<config>/run.csv` records the settings and timings of the run.

The main columns are:

| Column | Meaning |
|---|---|
| Solver time | Sum over the alternatives of the solver-reported solve time. Compilation is not included. |
| Speed-up vs primal / default | Reference solver time divided by this run's solver time. |
| Truncated | Alternatives whose solve stopped at the limit and kept its point. |
| Fallbacks | Alternatives whose time limit ran out without a usable point, so the solve was finished without the limit. |
| Progress | Share of a subproblem's possible improvement that the solve achieved, from its starting point to the exact optimum. 1 means solved exactly. |
| Mean pairwise distance | Mean Euclidean distance in GW between the alternatives. This is the diversity the user ends up with. |
| Distinct | Alternatives that differ from the optimum and from every earlier alternative. |

Progress compares each stopped solve with the exact optimum of the same
subproblem. The diversity numbers compare whole runs. After the first
alternative, a limited run follows a different path than the exact one,
because every later objective depends on the earlier points.

## Things to check in the results

- **Fallbacks.** Many fallbacks mean the solver did not return a feasible
  point when stopped, or the limit was shorter than setting up a solve. Then
  the limit saves nothing. With HiGHS, a stopped primal simplex solve does
  return its point. Gurobi's behaviour has not been tested here; the
  fallback column will show it.
- **Iterations in the reference runs.** If `primal` needs only a handful of
  iterations per alternative, there is no tail to cut, and the limits cannot
  help.
- **Progress against speed-up.** The idea works if a configuration is clearly
  faster while its mean progress stays close to 1.

## Results on Norse

**[REPORT.md](REPORT.md) has the full results**: 10 repeats of the sweep with
confidence intervals, a profile of single solves, and recommendations for the
server run. In short, with HiGHS 1.27, 10 alternatives and a 20% gap:

- **Exact primal simplex is the largest gain.** It finds the same alternatives
  as HiGHS's default, 4.8 times faster for SPORES and 1.7 times for HSJ.
- **SPORES gains from truncation.** Single solves have a long tail: 25% of the
  iterations give 66% of the progress. For SPORES, iteration limits of 1 to 2
  times the median exact alternative make whole runs 1.5 to 2 times faster, at
  mean progress 0.75 to 0.96. Efficiency is 1.2 to 1.8.
- **HSJ does not.** Its efficiency is about 1. Exact HSJ cycles between two
  points on Norse, so its diversity numbers are not meaningful.
- **Iteration limits are reproducible, time limits are not.** Iteration limits
  give identical alternatives in every repeat.

![Trade-off over 10 repeats](results/Norse_repeats/fig_tradeoff.png)

Result folders:

- `results/Norse_repeats`: the 10 repeats and the aggregated tables and figures
  (`aggregate.jl`).
- `results/Norse_profile`: the single-solve profile (`profile.jl`).
- `results/Norse_sweep`: the first single sweep (`plot_sweep.jl`).
- `results/Norse`: the first comparison of a few limits.

## Assumptions

- The data folder uses the input format of TulipaEnergyModel 0.22.2, the
  version pinned in this environment. For another version, change the
  `TulipaEnergyModel` entry under `[compat]` in `Project.toml` and run
  `Pkg.resolve()`.
- The diversity space is the GW capacity of the investment decisions of
  assets and transport flows. Storage energy investments are not included.
- Integer investment decisions are relaxed, as in the paper's Norse study.
