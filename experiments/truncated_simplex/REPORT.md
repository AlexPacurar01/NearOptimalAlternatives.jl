# Truncated primal simplex for near-optimal alternatives: results on Norse

Report on the experiments in this folder, 25 November 2026. It covers 10 repeats of a
full limit sweep (600 runs, 6000 alternatives) and a separate profile of single solves,
all on the Norse case with HiGHS. The code is on the branch
`truncated-simplex-warm-start` of NearOptimalAlternatives.jl.

## Summary

- **Exact primal simplex gives the largest gain, with no loss in quality.** Warm-started
  primal simplex finds the same alternatives as HiGHS's default, 4.8 times faster for
  SPORES and 1.7 times faster for HSJ. This part needs no truncation at all.
- **Single solves have a long tail.** In SPORES subproblems, the first 25% of the simplex
  iterations achieve on average 66% of the possible objective improvement, and the first
  50% achieve 87%. Time per iteration is almost constant, so the same holds in time.
- **For SPORES, whole runs keep part of this gain.** For almost every limit between 0.1
  and 2 times the median exact alternative, the speed-up is larger than the progress
  given up (efficiency 1.1 to 1.8, with the 95% interval above 1). For example:
  - an iteration limit of 1 × the median is 1.8 times faster, with mean progress 0.75;
  - a limit of 2 × the median is 1.5 times faster, with mean progress 0.96.
- **HSJ does not benefit.** Its efficiency is at most 1.06 at any limit, so the time
  saved roughly equals the progress lost. Four of HSJ's ten subproblems on Norse
  progress slowly and only jump at the end.
- **Exact HSJ cycles on Norse.** It returns only 2 distinct points out of 10. Truncation
  breaks the cycle and gives 10 distinct points, which raises its diversity measure up
  to 20 times. This comes from the cycling, not from the truncation idea.
- **The first one or two alternatives take half the time.** A limit set relative to the
  median mostly shortens those.
- **Iteration limits are reproducible, time limits are not.** Runs with an iteration
  limit returned identical alternatives in all 10 repeats; only the timing varied. Runs
  with a time limit differ from repeat to repeat and fall back more often when the
  limit is tight.
- **The method is robust.** All 600 runs finished and all 6000 alternatives are within
  the cost budget. A small number of solves needed a fallback or a re-run.
- **Norse is small.** An exact alternative takes 0.07 to 1.3 seconds. The question that
  matters, whether large models have a long tail, needs the server run. Section 8
  suggests how to run it.

## 1. The idea

Near-optimal alternatives are found by solving a sequence of linear programs. They share
all constraints, including the budget `cost ≤ (1 + ε) · optimal cost`, and differ only in
their objective. When only the objective changes, the optimal basis of the previous
problem is still primal feasible. Primal simplex can therefore start the next problem
from it directly, in phase 2.

Every primal simplex iteration also keeps a feasible point. If the solve is stopped
early, the current point is still a valid alternative: it satisfies all constraints and
the budget. It is not optimal for its diversity objective, but it can still be returned,
and the next problem then starts from it.

The hypothesis is this: if most of the improvement in each solve comes early and the
rest is a long tail, stopping early saves more time than it costs in quality. This is
the same reasoning as stopping an interior-point method early and crossing over, but
applied to simplex.

## 2. Implementation

The changes to `generate_alternatives_optimization!` (in `src/generate-alternatives.jl`):

- `time_limit_per_alternative` sets a time limit on each alternative's solve. The user's
  own time limit is put back at the end.
- `accept_truncated` (on by default when a time limit is given) accepts a solve that
  stopped at a limit if it returned a primal feasible point. An iteration limit is set
  by the user directly on the solver, for example HiGHS's `simplex_iteration_limit`,
  together with `accept_truncated = true`.
- **Fallback.** Some stops give nothing usable: the solve has no feasible point (for
  example dual simplex or interior point), or it stopped before any iteration. Then the
  package lifts its own time limit and finishes the solve, warm-started from where it
  stopped.
- **Re-run.** A solve can also stop at a limit the package did not set, without a
  feasible point. HiGHS's primal simplex sometimes does this after losing feasibility to
  numerical trouble. Then the solve is re-run with the same limit, continuing from where
  it stopped, at most 10 times, until it returns a feasible point.
- **Tags.** Each alternative records `status`, `truncated`, `fallback`, `solve_time`,
  `simplex_iterations` and `diversity_objective` in `result.tags`.
- **Tests.** `test/test-truncated-solves.jl` tests this with HiGHS on a small covering LP.

## 3. Setup

| | |
|---|---|
| Case | Norse, TulipaEnergyModel 0.22.2 input, integer investments relaxed |
| Alternatives | 10 per run, optimality gap ε = 0.2 |
| Methods | SPORES and HSJ (NOA's `:Spores`, `:HSJ`) |
| Diversity space | GW capacity of the investment decisions of assets and transport flows |
| Software | Julia 1.11.5, JuMP 1.32.1, HiGHS 1.27.0 |
| Machine | Windows 11 laptop, 12 threads, runs one after another (not in parallel) |
| Repeats | 10 full sweeps. Each sweep has 2 methods × 30 configurations, so 600 runs in total |
| Duration | 77 minutes for the profile and all repeats |

The configurations:

| Configuration | Meaning |
|---|---|
| `default` | HiGHS's default LP algorithm, solved exactly |
| `primal` | Primal simplex (`simplex_strategy = 4`), warm-started, solved exactly. This is the reference |
| `reliter:F` | Primal simplex with an iteration limit of F × the median iteration count of the `primal` alternatives in the same repeat |
| `reltime:F` | Primal simplex with a time limit of F × the median solve time of the `primal` alternatives in the same repeat |

F takes the values 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1, 1.25, 1.5
and 2.

The median exact alternative is the reference for the limits:

| Method | Iterations | Time |
|---|---|---|
| SPORES | 782 | about 0.23 s |
| HSJ | 714 | about 0.15 s |

## 4. Measures

- **Solver time.** The sum of HiGHS's solve times over the 10 alternatives. Building the
  model and the first cost-optimal solve are left out, because they are the same in
  every configuration. Wall time is about 0.1 s higher in every configuration.
- **Speed-up.** The `primal` solver time divided by the configuration's solver time,
  within the same repeat. The time share is 1 / speed-up.
- **Progress** of alternative i:

  `(f_start − f_found) / (f_start − f*)`

  - f is the objective of subproblem i.
  - f_start is its value at the point the solve started from, which is the previous
    alternative.
  - f_found is its value at the returned point.
  - f* is its true optimum, found afterwards by re-solving subproblem i exactly from
    the same start.

  So 1 means exact and 0 means the solve did not move. Progress is measured on each
  run's own path, as described in section 7.
- **Mean progress** is the mean over the 10 alternatives. The **worst alternative** is
  the lowest progress in the run.
- **Efficiency.** Mean progress × speed-up, which is the same as mean progress divided
  by the time share. Above 1, the time saved is larger than the progress given up.
- **Diversity.** The mean pairwise Euclidean distance, in GW, between the 10
  alternatives, divided by the same value for the `primal` run of the same repeat.
- **Distinct.** The number of alternatives more than 0.001 GW away from the optimum and
  from every earlier alternative.
- **± values** are 95% confidence intervals of the mean over the 10 repeats (t
  distribution, 9 degrees of freedom).

The raw numbers are in `results/Norse_repeats`:

- `aggregate.csv` has every configuration.
- `per_alternative.csv` has per-alternative times and iterations.
- `profile_summary.csv` has the profile.
- `rep01` to `rep10` hold every run.

## 5. Results

### 5.1 Exact primal simplex against HiGHS's default

| | SPORES | HSJ |
|---|---|---|
| HiGHS default, solver time | 17.82 ± 1.06 s | 4.03 ± 0.23 s |
| Primal simplex, solver time | 3.74 ± 0.26 s | 2.43 ± 0.20 s |
| Speed-up | **4.8** | **1.7** |
| Simplex iterations, default / primal | 51 415 / 13 077 | 12 434 / 10 033 |
| Diversity, default against primal | 1.01 | 1.00 |

Both are exact, and they give the same alternatives up to ties between optimal points.

The likely reason for the difference is warm starting. When the objective changes, the
old basis stays primal feasible but is no longer dual feasible. Primal simplex continues
from it, while HiGHS's default (dual simplex) has to restore dual feasibility first.
SPORES changes the objective more each time than HSJ does, so it gains more. **This gain
is free, and it is larger than anything truncation adds on Norse.**

### 5.2 Where the time goes

![Exact primal simplex time per alternative](results/Norse_repeats/fig_alt_times.png)

The first alternatives are by far the most expensive:

- **SPORES:** alternatives 1 and 2 take 0.86 s and 1.09 s, which is 52% of the 3.75 s total.
- **HSJ:** alternative 1 takes 1.28 s, which is 53% of the total.
- **All the others** take 0.07 to 0.43 s each.

The first step moves furthest from the cost optimum. For SPORES, the room for
improvement in subproblem 1 is 4 to 100 times that of the later ones.

This shapes the results. A limit set relative to the median is a small share of these
long solves: 1 × the median is only a quarter of SPORES alternative 1. Most of the time
saved therefore comes from them. Mean progress weights every alternative equally, while
the time is concentrated in a few. Cutting the expensive alternatives therefore saves
much more time than it costs in mean progress.

### 5.3 Inside one solve: the convergence profile

`profile.jl` tests the tail directly, along a fixed path:

1. It generates the 10 exact primal alternatives.
2. For each subproblem, it returns the solver to the subproblem's exact starting point
   and solves without a limit, to get the full iteration count K and the time T.
3. It then returns to the start again for each share q in 0.02 to 0.95 and solves with
   an iteration limit of q × K.

![Progress within one solve](results/Norse_repeats/fig_profile.png)

Progress at a share of the full iteration count:

| Method | Alternative | Full iterations | Full time (s) | 10% | 25% | 50% | 90% |
|---|---|---|---|---|---|---|---|
| SPORES | 1 | 3111 | 0.82 | 0.38 | 0.80 | 0.94 | 0.99 |
| SPORES | 2 | 3595 | 1.13 | 0.35 | 0.70 | 0.85 | 0.99 |
| SPORES | 3 | 1561 | 0.47 | 0.37 | 0.55 | 0.78 | 0.99 |
| SPORES | 4 | 568 | 0.18 | 0.10 | 0.54 | 0.87 | 1.00 |
| SPORES | 5 | 267 | 0.09 | 0.42 | 0.62 | 0.89 | 0.93 |
| SPORES | 6 | 893 | 0.38 | 0.30 | 0.71 | 0.88 | 1.00 |
| SPORES | 7 | 511 | 0.17 | 0.29 | 0.75 | 0.94 | 1.00 |
| SPORES | 8 | 571 | 0.18 | 0.24 | 0.56 | 0.82 | 0.97 |
| SPORES | 9 | 282 | 0.09 | 0.36 | 0.65 | 0.87 | 0.98 |
| SPORES | 10 | 256 | 0.09 | 0.33 | 0.76 | 0.85 | 0.89 |
| HSJ | 1 | 4148 | 1.05 | 0.25 | 0.77 | 0.93 | 1.00 |
| HSJ | 2 | 750 | 0.15 | 0.50 | 0.85 | 0.94 | 1.00 |
| HSJ | 3 | 308 | 0.07 | 0.10 | 0.17 | 0.26 | 0.99 |
| HSJ | 4 | 937 | 0.18 | 0.83 | 0.91 | 0.99 | 1.00 |
| HSJ | 5 | 306 | 0.07 | 0.07 | 0.17 | 0.29 | 0.98 |
| HSJ | 6 | 795 | 0.15 | 0.59 | 0.78 | 0.92 | 1.00 |
| HSJ | 7 | 382 | 0.09 | 0.12 | 0.21 | 0.90 | 0.99 |
| HSJ | 8 | 640 | 0.12 | 0.80 | 0.91 | 0.99 | 1.00 |
| HSJ | 9 | 321 | 0.07 | 0.11 | 0.19 | 0.28 | 1.00 |
| HSJ | 10 | 672 | 0.14 | 0.48 | 0.90 | 0.98 | 0.99 |

What the profile shows:

- **SPORES has a consistent tail.** The mean over its 10 subproblems is 0.31, 0.66, 0.87
  and 0.97 at 10%, 25%, 50% and 90% of the iterations. Stopping a single solve at 25%
  gives 2.6 times the progress per unit of time, and stopping at 50% gives 1.7 times.
  The longest solves (alternatives 1 and 2) have the clearest tail.
- **The tail is also a tail in time.** Over all limited solves, the share of time used
  is on average 1.07 times the share of iterations. The right panel of the figure is
  almost the same as the left.
- **HSJ has two kinds of subproblem.** The exact HSJ path alternates between two points:
  - The steps with much room (alternatives 1, 2, 4, 6, 8 and 10) converge very fast:
    0.58, 0.85, 0.96 and 1.00 at 10%, 25%, 50% and 90%.
  - The steps back, with little room (alternatives 3, 5, 7 and 9), progress slowly and
    almost evenly, then jump near the end: 0.10, 0.18, 0.43 and 0.99.
- **Progress is not always monotone in the limit.** In 7 of the 280 limited solves,
  progress at a looser limit was more than 0.05 lower than at the next tighter one. The
  largest case is HSJ alternative 7, which fell from 0.90 at 50% to 0.31 at 60%. Primal
  simplex never increases the objective it works with, but HiGHS perturbs the costs
  while it iterates. The likely explanation is that the true objective at the stopping
  point is therefore not monotone. This has not been checked further.
- **Very small shares make almost no progress.** At 2% and 5% of the iterations, SPORES
  reaches 0.05 and 0.13. The first iterations make little progress.

### 5.4 Whole runs: the trade-off

![Progress and diversity against time](results/Norse_repeats/fig_tradeoff.png)

![Efficiency against the limit](results/Norse_repeats/fig_efficiency.png)

Selected results with iteration limits (full tables in the appendix):

| Method | Limit (× median) | Speed-up vs primal | Speed-up vs default | Mean progress | Worst alternative | Efficiency | Diversity |
|---|---|---|---|---|---|---|---|
| SPORES | 0.2 | 7.39 ± 0.91 | 35 | 0.244 | 0.10 | 1.81 ± 0.22 | 1.61 |
| SPORES | 0.5 | 3.07 ± 0.26 | 15 | 0.391 | 0.15 | 1.20 ± 0.10 | 1.39 |
| SPORES | 1.0 | 1.83 ± 0.21 | 8.7 | 0.749 | 0.38 | 1.37 ± 0.15 | 1.05 |
| SPORES | 1.25 | 1.98 ± 0.20 | 9.4 | 0.874 | 0.55 | 1.73 ± 0.18 | 0.82 |
| SPORES | 2.0 | 1.53 ± 0.16 | 7.3 | 0.959 | 0.82 | 1.46 ± 0.15 | 0.85 |
| HSJ | 0.3 | 4.10 ± 0.13 | 6.8 | 0.246 | 0.13 | 1.01 ± 0.03 | 20.5 |
| HSJ | 1.0 | 1.26 ± 0.03 | 2.1 | 0.753 | 0.51 | 0.95 ± 0.02 | 7.2 |
| HSJ | 2.0 | 0.99 ± 0.04 | 1.6 | 0.948 | 0.72 | 0.94 ± 0.04 | 2.5 |

**SPORES gains from truncation.**

- Efficiency is above 1, with its 95% interval above 1, for every limit from 0.1 to 2 ×
  the median. There are three exceptions: 0.6 × in iterations (0.99 ± 0.07), and 0.1 ×
  and 0.6 × in time (0.81 ± 0.31 and 1.12 ± 0.13).
- Efficiency peaks twice:
  - 1.81 at 0.2 ×, which is 7.4 times faster but reaches only a quarter of the
    progress;
  - 1.73 at 1.25 ×, which is 2 times faster at progress 0.87.
- Limits between 1 and 2 × the median are the practical range. They are 1.5 to 2 times
  faster than exact primal simplex, and 7 to 9 times faster than HiGHS's default. Mean
  progress is 0.75 to 0.96, and the worst alternative reaches 0.38 to 0.82.

**Whole-run efficiency (1.2 to 1.8) is below the single-solve profile** (2.6 at 25% of
the iterations), for three reasons:

1. **The limit is a smaller share of the long solves.** A limit relative to the median is
   a much smaller share of the long first solves than the profile's q × K. At 0.1 × the
   median, alternative 1 gets 2.5% of its iterations, where progress is still close to 0.
2. **Each run follows its own path.** A truncated alternative is the start of the next
   subproblem. That subproblem then has more ground to cover, so later solves take
   longer than on the exact path. At 1 × the median, 7 of the 10 SPORES alternatives
   are truncated, not only the 5 that exceed the median on the exact path.
3. **A looser limit does not always cost more time.** For SPORES, 1.25 × the median is
   faster than 1 × (1.92 s against 2.08 s) and makes more progress. These differences
   are within about one confidence interval.

**HSJ does not gain.**

- From 0.2 × the median upwards, efficiency is between 0.76 and 1.06. Only 0.9 × and
  1.25 × in iterations are clearly above 1 (1.06 ± 0.02 and 1.06 ± 0.04). Truncation
  saves time only in proportion to the progress it gives up.
- Two things work against it. Four of its ten subproblems have no early progress
  (section 5.3). And after alternative 1, exact HSJ solves are short anyway.
- With iteration limits of 1.5 and 2 × the median there is no speed-up at all (0.99 to
  1.01), because hardly anything is cut.

### 5.5 Diversity

- **SPORES.** Diversity is between 0.67 and 1.61 of the exact value:
  - above 1 for limits of roughly 0.2 to 1 × the median;
  - below 1 (0.67 to 0.85) at 1.25 × and above.

  This does not follow progress. SPORES minimises the use of capacities that earlier
  alternatives used. It does not maximise pairwise distance, so a larger distance at
  low progress does not make the alternatives better.

  From 0.2 × the median upwards, truncated SPORES alternatives lie as far from the cost
  optimum as exact ones (27 to 32 GW on average, against 31.5 GW). Below that they hardly
  leave it: 14 GW at 0.1 × and 6.6 GW at 0.05 ×.
- **HSJ.** Exact HSJ cycles between two points, so the reference has a mean pairwise
  distance of only 0.9 GW. Truncation breaks the cycle, which gives 10 distinct
  alternatives and diversity 2.5 to 20 times the exact value. This says more about the
  cycling of exact HSJ on this case than about truncation. It should be checked on other
  cases before reading it as a benefit.

### 5.6 Time limits against iteration limits

- **Iteration limits are deterministic.** All 10 repeats of every `reliter` configuration
  gave the same alternatives, so the interval on progress and diversity is 0.000. Only
  the timing varies, by ±5 to 13%.
- **Time limits vary between runs.** The point where a solve stops depends on machine
  load. Progress then varies by up to ±0.10 between repeats, and HSJ diversity by up to
  ±3.3.
- **Tight time limits fall back.** At 0.05 to 0.15 × the median, the limit is 8 to 35
  ms, close to the cost of starting a solve. Some solves then stop after 0 iterations
  and fall back, 0.1 to 0.4 times per run.
- **Efficiency is otherwise the same.** For SPORES at 0.2 × and above, the two kinds of
  limit give the same efficiency within the confidence intervals. For HSJ, time limits
  are slightly worse at small limits.

An iteration limit is better for experiments, because the results are reproducible. A
time limit is easier to use in practice, because it needs no knowledge of the solver's
iteration counts.

### 5.7 Robustness

- **Every run finished.** All 600 runs completed, with 0 failures.
- **Every alternative is within the budget.** The highest cost ratio over all 6000
  alternatives is 1.2 + 6 × 10⁻¹⁴, against the allowed 1.2.
- **Some solves needed a re-run.** SPORES at 0.6 × and 0.9 × the median needed exactly
  one re-run per run, in every repeat. In both, HiGHS stopped at the iteration limit
  without a feasible point, and one more run with the same limit fixed it.
- **Some time-limit solves fell back.** They are listed in the tables.
- **Exact progress can be slightly above 1** (up to 1.01 for single alternatives). This
  happens when the re-solve used for f* lands on a slightly different optimal point
  within the solver's tolerances. Read it as 1.

## 6. Interpretation

On Norse, the hypothesis holds in part:

- **The long tail exists within single solves.** It is clear in every SPORES subproblem
  and in six of the ten HSJ subproblems.
- **For SPORES it carries over to whole runs.** Truncation buys time at about 1.2 to 1.8
  times the rate at which it gives up progress.
- **For HSJ it does not.** Its subproblems are either fast already or have no early
  progress.

Truncation is best seen as a quality setting rather than a free speed-up. A truncated
alternative is still feasible and within the budget. It is less extreme in the direction
its subproblem asked for. For SPORES, the spread of the final set stays within 0.7 to 1.6
of the exact one over the whole useful range of limits.

Whether this matters depends on what the alternatives are used for, and the server run
should decide it. **The result that holds without qualification is the first one: exact
primal simplex is 1.7 to 4.8 times faster than HiGHS's default, with the same
alternatives.**

## 7. Limitations

- **Small case.** An exact run takes 2.4 to 3.7 s, and the time limits are tens of
  milliseconds. Fixed overheads and timer noise therefore matter far more than on a
  large model.
- **One setting.** The results come from one case, one optimality gap (0.2), 10
  alternatives and one solver. Gurobi is supported by the scripts but has not been
  tested. It is not known whether a stopped Gurobi primal simplex returns its point.
- **Each run has its own path.** The progress of a limited run is measured from that
  run's own previous alternative, not along the exact path. Mean progress also weights
  all alternatives equally, while the time is concentrated in the first ones.
- **Diversity is a proxy.** Mean pairwise distance in GW does not say whether the
  alternatives are meaningfully different as energy systems.
- **HSJ cycles on Norse.** This makes its diversity numbers unrepresentative.
- **Profile starts.** Returning to a subproblem's start is exact for most subproblems.
  For SPORES alternatives 3, 8 and 10, the previous subproblem has several optimal
  points, and the profile starts 0.1 to 0.4 GW away from the exact path.
- **Integer decisions are relaxed.** All investment decisions are treated as
  continuous.

## 8. Recommendations for the server run

1. **Use exact primal simplex** (`use_primal_simplex!`) in every run. It is the new
   baseline, and `default` should be kept only to show the gain.
2. **Run the profile first.** It answers the main question, whether a long tail exists
   on the large case, at the lowest cost. Use only a few shares, for example
   `NOA_PROFILE_FRACTIONS=0.1,0.25,0.5,0.9`, and if needed a smaller `NOA_N_ALT`. If
   progress at 25% of the iterations is close to 0.25, there is no tail, and truncation
   will not help.
3. **Prefer iteration limits** (`reliter`). They are reproducible, so 3 repeats are
   enough for the timing. Time limits need more repeats.
4. **Focus on limits of 0.5 to 2 × the median.** Add 0.2 × to see the low end.
5. **Run everything in one job,** or at least on the same machine under the same load.
   Parallel jobs slow each other unevenly.
6. **Check four things:**
   - the fallbacks and re-runs per run;
   - that every cost ratio is at most 1 + ε;
   - the iterations per exact alternative (with few iterations there is no tail);
   - with Gurobi, whether truncated solves return a feasible point at all.
7. **Look at the alternatives themselves,** for example the technology mix, not only at
   pairwise distance.

## 9. Reproducing

From the repository root, with the experiment environment instantiated:

```bash
# profile and 10 repeats of the full sweep (what produced these results)
NOA_DATA=paper/data/Norse NOA_REPEATS=10 bash experiments/truncated_simplex/run_repeats.sh

# statistics and figures (the paper environment has Plots)
julia --project=paper experiments/truncated_simplex/aggregate.jl \
    experiments/truncated_simplex/results/Norse_repeats \
    experiments/truncated_simplex/results/Norse_profile
```

The scripts in this folder:

| File | Purpose |
|---|---|
| `run.jl` | One sweep: runs the configurations and writes one folder per configuration, plus `summary.csv` and `report.md` |
| `profile.jl` | The single-solve convergence profile (`profile.csv`) |
| `run_repeats.sh` | Runs the profile, then repeats the sweep |
| `aggregate.jl` | Confidence intervals across repeats, the CSV tables and the four figures |
| `plot_sweep.jl` | The figure for a single sweep |

## Appendix: full tables

Each value is the mean ± 95% interval over 10 repeats. The time share is the mean of 1 /
speed-up. Distinct, truncated and fallbacks are means per run of 10 alternatives.

### SPORES, iteration limits

| Limit (× median) | Solver time (s) | Speed-up vs primal | Time share | Mean progress | Worst alternative | Efficiency | Diversity vs primal | Distinct | Truncated | Fallbacks |
|---|---|---|---|---|---|---|---|---|---|---|
| **default** | 17.82 ± 1.06 | 0.21 ± 0.00 | 4.77 | 1.000 ± 0.000 | 0.99 | 0.21 ± 0.00 | 1.01 ± 0.00 | 10.0 | 0.0 | 0.0 |
| **primal** | 3.74 ± 0.26 | 1.00 ± 0.00 | 1.00 | 1.002 ± 0.000 | 1.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 10.0 | 0.0 | 0.0 |
| 0.05 | 0.15 ± 0.01 | 24.47 ± 1.59 | 0.04 | 0.015 ± 0.000 | 0.00 | 0.38 ± 0.02 | 0.31 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.1 | 0.27 ± 0.03 | 14.09 ± 1.17 | 0.07 | 0.085 ± 0.000 | 0.01 | 1.20 ± 0.10 | 0.76 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.15 | 0.38 ± 0.03 | 9.98 ± 0.74 | 0.10 | 0.112 ± 0.000 | 0.01 | 1.11 ± 0.08 | 0.95 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.2 | 0.52 ± 0.05 | 7.39 ± 0.91 | 0.14 | 0.244 ± 0.000 | 0.10 | 1.81 ± 0.22 | 1.61 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.3 | 0.82 ± 0.09 | 4.66 ± 0.45 | 0.22 | 0.264 ± 0.000 | 0.11 | 1.23 ± 0.12 | 1.56 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.4 | 0.97 ± 0.11 | 3.93 ± 0.32 | 0.26 | 0.321 ± 0.000 | 0.16 | 1.26 ± 0.10 | 1.36 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.5 | 1.23 ± 0.14 | 3.07 ± 0.26 | 0.33 | 0.391 ± 0.000 | 0.15 | 1.20 ± 0.10 | 1.39 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.6 | 1.64 ± 0.15 | 2.30 ± 0.17 | 0.44 | 0.432 ± 0.000 | 0.23 | 0.99 ± 0.07 | 1.20 ± 0.00 | 10.0 | 10.0 | 1.0 |
| 0.75 | 1.78 ± 0.20 | 2.13 ± 0.18 | 0.48 | 0.637 ± 0.000 | 0.28 | 1.36 ± 0.12 | 1.09 ± 0.00 | 10.0 | 8.0 | 0.0 |
| 0.9 | 2.05 ± 0.22 | 1.86 ± 0.23 | 0.55 | 0.780 ± 0.000 | 0.35 | 1.45 ± 0.18 | 1.12 ± 0.00 | 10.0 | 7.0 | 1.0 |
| 1.0 | 2.08 ± 0.20 | 1.83 ± 0.21 | 0.56 | 0.749 ± 0.000 | 0.38 | 1.37 ± 0.15 | 1.05 ± 0.00 | 10.0 | 7.0 | 0.0 |
| 1.25 | 1.92 ± 0.17 | 1.98 ± 0.20 | 0.52 | 0.874 ± 0.000 | 0.55 | 1.73 ± 0.18 | 0.82 ± 0.00 | 10.0 | 5.0 | 0.0 |
| 1.5 | 2.30 ± 0.18 | 1.65 ± 0.18 | 0.62 | 0.868 ± 0.000 | 0.48 | 1.43 ± 0.16 | 0.67 ± 0.00 | 10.0 | 5.0 | 0.0 |
| 2.0 | 2.48 ± 0.20 | 1.53 ± 0.16 | 0.67 | 0.959 ± 0.000 | 0.82 | 1.46 ± 0.15 | 0.85 ± 0.00 | 10.0 | 3.0 | 0.0 |

### SPORES, time limits

| Limit (× median) | Solver time (s) | Speed-up vs primal | Time share | Mean progress | Worst alternative | Efficiency | Diversity vs primal | Distinct | Truncated | Fallbacks |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.50 ± 0.42 | 20.35 ± 8.73 | 0.14 | 0.052 ± 0.044 | 0.00 | 0.40 ± 0.06 | 0.48 ± 0.34 | 9.9 | 9.7 | 0.3 |
| 0.1 | 0.65 ± 0.36 | 9.99 ± 4.36 | 0.18 | 0.110 ± 0.043 | 0.02 | 0.81 ± 0.31 | 0.94 ± 0.27 | 10.0 | 9.6 | 0.4 |
| 0.15 | 0.51 ± 0.31 | 9.37 ± 1.86 | 0.14 | 0.169 ± 0.043 | 0.07 | 1.48 ± 0.35 | 1.17 ± 0.18 | 10.0 | 9.9 | 0.1 |
| 0.2 | 0.49 ± 0.04 | 7.66 ± 0.24 | 0.13 | 0.220 ± 0.020 | 0.09 | 1.68 ± 0.15 | 1.47 ± 0.13 | 10.0 | 10.0 | 0.0 |
| 0.3 | 0.72 ± 0.05 | 5.18 ± 0.16 | 0.19 | 0.263 ± 0.023 | 0.08 | 1.36 ± 0.12 | 1.45 ± 0.11 | 10.0 | 10.0 | 0.0 |
| 0.4 | 0.96 ± 0.07 | 3.92 ± 0.12 | 0.26 | 0.318 ± 0.010 | 0.11 | 1.25 ± 0.03 | 1.36 ± 0.09 | 10.0 | 10.0 | 0.0 |
| 0.5 | 1.19 ± 0.09 | 3.15 ± 0.10 | 0.32 | 0.359 ± 0.028 | 0.14 | 1.13 ± 0.09 | 1.31 ± 0.06 | 10.0 | 10.0 | 0.0 |
| 0.6 | 1.48 ± 0.17 | 2.56 ± 0.19 | 0.40 | 0.443 ± 0.074 | 0.20 | 1.12 ± 0.13 | 1.18 ± 0.10 | 10.0 | 9.6 | 0.1 |
| 0.75 | 1.77 ± 0.14 | 2.12 ± 0.12 | 0.47 | 0.600 ± 0.105 | 0.29 | 1.27 ± 0.20 | 1.11 ± 0.07 | 10.0 | 8.7 | 0.1 |
| 0.9 | 1.95 ± 0.14 | 1.93 ± 0.10 | 0.52 | 0.713 ± 0.070 | 0.34 | 1.38 ± 0.18 | 1.07 ± 0.05 | 10.0 | 7.4 | 0.1 |
| 1.0 | 2.05 ± 0.21 | 1.84 ± 0.15 | 0.55 | 0.784 ± 0.060 | 0.40 | 1.44 ± 0.15 | 0.99 ± 0.05 | 10.0 | 6.5 | 0.2 |
| 1.25 | 2.30 ± 0.30 | 1.66 ± 0.17 | 0.61 | 0.849 ± 0.082 | 0.55 | 1.43 ± 0.22 | 0.90 ± 0.04 | 10.0 | 5.3 | 0.2 |
| 1.5 | 2.42 ± 0.24 | 1.56 ± 0.11 | 0.65 | 0.891 ± 0.032 | 0.54 | 1.40 ± 0.14 | 0.79 ± 0.05 | 10.0 | 4.2 | 0.0 |
| 2.0 | 2.75 ± 0.15 | 1.37 ± 0.09 | 0.74 | 0.945 ± 0.019 | 0.72 | 1.29 ± 0.10 | 0.88 ± 0.03 | 10.0 | 3.6 | 0.1 |

### HSJ, iteration limits

| Limit (× median) | Solver time (s) | Speed-up vs primal | Time share | Mean progress | Worst alternative | Efficiency | Diversity vs primal | Distinct | Truncated | Fallbacks |
|---|---|---|---|---|---|---|---|---|---|---|
| **default** | 4.03 ± 0.23 | 0.60 ± 0.01 | 1.66 | 1.000 ± 0.000 | 1.00 | 0.60 ± 0.01 | 1.00 ± 0.00 | 2.0 | 0.0 | 0.0 |
| **primal** | 2.43 ± 0.20 | 1.00 ± 0.00 | 1.00 | 1.000 ± 0.000 | 1.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 2.0 | 0.0 | 0.0 |
| 0.05 | 0.16 ± 0.02 | 15.16 ± 1.10 | 0.07 | 0.015 ± 0.000 | 0.00 | 0.23 ± 0.02 | 3.14 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.1 | 0.25 ± 0.03 | 9.89 ± 0.85 | 0.10 | 0.041 ± 0.000 | 0.01 | 0.40 ± 0.03 | 7.61 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.15 | 0.34 ± 0.02 | 7.17 ± 0.54 | 0.14 | 0.116 ± 0.000 | 0.01 | 0.83 ± 0.06 | 17.80 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.2 | 0.42 ± 0.04 | 5.80 ± 0.13 | 0.17 | 0.164 ± 0.000 | 0.07 | 0.95 ± 0.02 | 19.34 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.3 | 0.59 ± 0.05 | 4.10 ± 0.13 | 0.24 | 0.246 ± 0.000 | 0.13 | 1.01 ± 0.03 | 20.52 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.4 | 0.85 ± 0.08 | 2.88 ± 0.06 | 0.35 | 0.290 ± 0.000 | 0.17 | 0.84 ± 0.02 | 15.99 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.5 | 1.06 ± 0.09 | 2.30 ± 0.08 | 0.44 | 0.333 ± 0.000 | 0.19 | 0.76 ± 0.03 | 14.06 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.6 | 1.23 ± 0.08 | 1.97 ± 0.10 | 0.51 | 0.526 ± 0.000 | 0.27 | 1.04 ± 0.05 | 10.41 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.75 | 1.49 ± 0.08 | 1.63 ± 0.06 | 0.61 | 0.547 ± 0.000 | 0.40 | 0.89 ± 0.03 | 9.32 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 0.9 | 1.73 ± 0.14 | 1.41 ± 0.03 | 0.71 | 0.749 ± 0.000 | 0.48 | 1.06 ± 0.02 | 8.09 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 1.0 | 1.94 ± 0.15 | 1.26 ± 0.03 | 0.80 | 0.753 ± 0.000 | 0.51 | 0.95 ± 0.02 | 7.18 ± 0.00 | 10.0 | 10.0 | 0.0 |
| 1.25 | 2.00 ± 0.14 | 1.22 ± 0.04 | 0.82 | 0.871 ± 0.000 | 0.60 | 1.06 ± 0.04 | 4.79 ± 0.00 | 8.0 | 6.0 | 0.0 |
| 1.5 | 2.42 ± 0.22 | 1.01 ± 0.02 | 0.99 | 0.911 ± 0.000 | 0.71 | 0.92 ± 0.02 | 3.98 ± 0.00 | 6.0 | 4.0 | 0.0 |
| 2.0 | 2.46 ± 0.14 | 0.99 ± 0.04 | 1.02 | 0.948 ± 0.000 | 0.72 | 0.94 ± 0.04 | 2.50 ± 0.00 | 6.0 | 4.0 | 0.0 |

### HSJ, time limits

| Limit (× median) | Solver time (s) | Speed-up vs primal | Time share | Mean progress | Worst alternative | Efficiency | Diversity vs primal | Distinct | Truncated | Fallbacks |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.22 ± 0.29 | 24.01 ± 5.63 | 0.09 | 0.033 ± 0.059 | 0.00 | 0.21 ± 0.07 | 1.77 ± 0.37 | 9.7 | 9.9 | 0.1 |
| 0.1 | 0.17 ± 0.01 | 14.33 ± 0.36 | 0.07 | 0.022 ± 0.003 | 0.01 | 0.31 ± 0.03 | 4.36 ± 0.51 | 10.0 | 10.0 | 0.0 |
| 0.15 | 0.25 ± 0.01 | 9.75 ± 0.31 | 0.10 | 0.038 ± 0.011 | 0.01 | 0.37 ± 0.12 | 7.04 ± 1.75 | 10.0 | 10.0 | 0.0 |
| 0.2 | 0.34 ± 0.05 | 7.25 ± 0.77 | 0.14 | 0.095 ± 0.030 | 0.03 | 0.71 ± 0.25 | 14.07 ± 3.27 | 10.0 | 10.0 | 0.0 |
| 0.3 | 0.54 ± 0.16 | 4.86 ± 0.71 | 0.22 | 0.188 ± 0.046 | 0.07 | 0.86 ± 0.09 | 19.39 ± 0.95 | 10.0 | 9.9 | 0.1 |
| 0.4 | 0.62 ± 0.03 | 3.92 ± 0.10 | 0.26 | 0.239 ± 0.016 | 0.14 | 0.94 ± 0.07 | 17.78 ± 1.05 | 10.0 | 10.0 | 0.0 |
| 0.5 | 0.77 ± 0.04 | 3.15 ± 0.08 | 0.32 | 0.270 ± 0.024 | 0.15 | 0.85 ± 0.08 | 16.80 ± 1.07 | 10.0 | 10.0 | 0.0 |
| 0.6 | 0.92 ± 0.05 | 2.64 ± 0.07 | 0.38 | 0.332 ± 0.027 | 0.19 | 0.88 ± 0.07 | 15.21 ± 1.18 | 10.0 | 10.0 | 0.0 |
| 0.75 | 1.15 ± 0.06 | 2.12 ± 0.05 | 0.47 | 0.434 ± 0.050 | 0.24 | 0.92 ± 0.11 | 13.08 ± 1.33 | 10.0 | 10.0 | 0.0 |
| 0.9 | 1.45 ± 0.25 | 1.71 ± 0.10 | 0.59 | 0.560 ± 0.100 | 0.31 | 0.94 ± 0.12 | 10.93 ± 1.49 | 9.7 | 9.6 | 0.1 |
| 1.0 | 1.56 ± 0.11 | 1.57 ± 0.08 | 0.64 | 0.641 ± 0.083 | 0.38 | 1.00 ± 0.11 | 10.34 ± 1.31 | 9.8 | 9.6 | 0.1 |
| 1.25 | 1.88 ± 0.11 | 1.29 ± 0.04 | 0.78 | 0.723 ± 0.085 | 0.48 | 0.94 ± 0.12 | 7.38 ± 1.06 | 10.0 | 9.7 | 0.0 |
| 1.5 | 2.10 ± 0.13 | 1.16 ± 0.04 | 0.86 | 0.817 ± 0.052 | 0.51 | 0.95 ± 0.08 | 5.62 ± 1.11 | 9.4 | 7.8 | 0.0 |
| 2.0 | 2.34 ± 0.19 | 1.05 ± 0.08 | 0.97 | 0.896 ± 0.022 | 0.65 | 0.94 ± 0.09 | 3.80 ± 0.67 | 7.5 | 5.7 | 0.0 |
