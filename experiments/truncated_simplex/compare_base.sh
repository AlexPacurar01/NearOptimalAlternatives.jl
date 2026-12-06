#!/usr/bin/env bash
# The professor's variant: solve the cost optimum with barrier, then generate the
# alternatives with warm-started primal simplex under an absolute time limit (30 s and
# 60 s by default). Compares three base solves:
#   default   the solver's default algorithm (the reference)
#   ipm       barrier with crossover: gives a basis, so every alternative is warm
#   ipm_nox   barrier without crossover: no basis, so the first alternative starts cold
# Each base runs `primal` (exact, needed as reference) and the time limits. The default
# base also runs `default` (the solver's default for the alternatives too, the overall
# reference); bases with a basis also run the relative iteration limits that worked on
# Norse. A barrier base without crossover skips iteration limits: its cold first
# alternative may not reach a feasible point within them.
#
# Run from the repository root, for example:
#   NOA_DATA=/path/to/case NOA_SOLVER=gurobi NOA_THREADS=16 \
#     bash experiments/truncated_simplex/compare_base.sh
#
# Settings (all optional; every run.jl setting passes through):
#   NOA_BASES        default,ipm,ipm_nox
#   NOA_ABS_LIMITS   30,60     time limits per alternative, seconds
#   NOA_REL_LIMITS   1.0,2.0   iteration limits, multiples of the median exact alternative
#   NOA_REPEATS      1         repeats of everything (timings vary between runs)
#   NOA_COMPARE_OUT  experiments/truncated_simplex/results/<data folder>_base
#   NOA_MEASURE      1         0 skips re-solving each subproblem exactly to measure
#                              progress; that roughly doubles the work but is not timed
set -euo pipefail
here=experiments/truncated_simplex
data=${NOA_DATA:-paper/data/Norse}
name=$(basename "${data%/}")
out=${NOA_COMPARE_OUT:-$here/results/${name}_base}
bases=${NOA_BASES:-default,ipm,ipm_nox}
abs_limits=${NOA_ABS_LIMITS:-30,60}
rel_limits=${NOA_REL_LIMITS:-1.0,2.0}
repeats=${NOA_REPEATS:-1}

abs_cfgs=""
for t in ${abs_limits//,/ }; do abs_cfgs+=",time:$t"; done
rel_cfgs=""
for f in ${rel_limits//,/ }; do rel_cfgs+=",reliter:$f"; done

export NOA_DATA=$data
for r in $(seq -w 1 "$repeats"); do
  for b in ${bases//,/ }; do
    cfgs="primal$abs_cfgs"                       # primal first: the relative limits read it
    case $b in
      default) cfgs="default,$cfgs$rel_cfgs" ;;
      ipm)     cfgs="$cfgs$rel_cfgs" ;;
    esac
    echo "=== repeat $r, base $b: $cfgs"
    NOA_BASE_ALGO=$b NOA_OUT=$out/rep$r/$b NOA_CONFIGS=$cfgs \
      julia --project=$here $here/run.jl
  done
done
julia --project=$here $here/compare_base.jl "$out"
