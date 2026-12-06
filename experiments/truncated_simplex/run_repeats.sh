#!/usr/bin/env bash
# Repeat the full limit sweep of run.jl NOA_REPEATS times, then run the convergence
# profile once. Aggregate afterwards with aggregate.jl (needs Plots; see REPORT.md).
#
#   NOA_DATA=/path/to/case NOA_REPEATS=10 bash experiments/truncated_simplex/run_repeats.sh
#
# All run.jl settings (NOA_SOLVER, NOA_THREADS, NOA_N_ALT, ...) pass through.
# Run from the repository root.
set -euo pipefail
here=experiments/truncated_simplex
data=${NOA_DATA:-paper/data/Norse}
name=$(basename "${data%/}")
repeats=${NOA_REPEATS:-10}
base=${NOA_REPEATS_OUT:-$here/results/${name}_repeats}
fractions=0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.75,0.9,1.0,1.25,1.5,2.0
default_configs=default,primal
for f in ${fractions//,/ }; do default_configs+=",reltime:$f,reliter:$f"; done
# primal must come before the relative configurations, which read its results.
configs=${NOA_CONFIGS:-$default_configs}

export NOA_DATA=$data
if [ "${NOA_SKIP_PROFILE:-0}" != 1 ]; then
  NOA_PROFILE_OUT=${NOA_PROFILE_OUT:-$here/results/${name}_profile} \
    julia --project=$here $here/profile.jl
fi
for r in $(seq -w 1 "$repeats"); do
  NOA_OUT=$base/rep$r NOA_CONFIGS=$configs julia --project=$here $here/run.jl
done
echo "done; aggregate with: julia --project=paper $here/aggregate.jl $base $here/results/${name}_profile"
