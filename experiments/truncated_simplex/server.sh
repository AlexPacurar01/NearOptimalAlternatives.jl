#!/usr/bin/env bash
# Truncated primal simplex for near-optimal alternatives on a large case.
# Barrier -> a few crossover iterations for a basis -> primal simplex with time limits.
# SERVER.md explains every setting and how to adapt the experiment.
#
# Run from the repository root:
#   bash experiments/truncated_simplex/server.sh smoke                 # minutes: checks the setup on Norse
#   NOA_DATA=/path/to/case bash experiments/truncated_simplex/server.sh
set -euo pipefail
here=experiments/truncated_simplex
envdir=$here/server_env                 # TulipaEnergyModel 0.23 (latest data format)
[ -f "$here/server.jl" ] || { echo "run this from the repository root"; exit 1; }

export NOA_SOLVER=${NOA_SOLVER:-xpress}
# SPORES needs an upper bound on every investment; decisions without one get
# NOA_UB_FACTOR x their capacity at the cost optimum. Set to "" to require bounds in the data.
export NOA_UB_FACTOR=${NOA_UB_FACTOR-10}
# Barrier is expected to take about 20 min on the server's case; the limit is a safety
# net at 3x that, so barrier normally stops at its own tolerances. See SERVER.md, section 2.
export NOA_BASE_TIME=${NOA_BASE_TIME:-3600}

case $NOA_SOLVER in
  xpress) pkg=Xpress
    if [ -z "${XPRESSDIR:-}" ] && [ -z "${XPRESS_JL_LIBRARY:-}" ]; then
      echo "XPRESSDIR is not set: point it to the Xpress installation (see SERVER.md)."
      exit 1
    fi ;;
  highs) pkg=HiGHS ;;
  *) echo "NOA_SOLVER must be xpress or highs"; exit 1 ;;
esac

echo "=== setting up the Julia environment ($envdir, $pkg)"
julia --project=$envdir -e "
  import Pkg
  Pkg.instantiate()
  haskey(Pkg.project().dependencies, \"$pkg\") || Pkg.add(\"$pkg\")
  Pkg.precompile()"

if [ "${1:-}" = smoke ]; then
  # Tulipa 0.23 ships the Norse case in its own (latest) format. Norse solves in about a
  # second, so the limits are short; the self-check exercises the stopped-solve path.
  NOA_DATA=$(julia --project=$envdir -e 'import TulipaEnergyModel as T; print(joinpath(pkgdir(T), "test", "inputs", "Norse"))')
  export NOA_DATA
  export NOA_N_ALT=${NOA_N_ALT:-3}
  export NOA_CHECKPOINTS=${NOA_CHECKPOINTS:-1,2}
  export NOA_LIMITS=${NOA_LIMITS:-1}
  export NOA_SERVER_OUT=${NOA_SERVER_OUT:-$here/results/smoke_$NOA_SOLVER}
  export NOA_OVERWRITE=1
fi
[ -n "${NOA_DATA:-}" ] || { echo "set NOA_DATA to the case folder (or run: server.sh smoke)"; exit 1; }

name=$(basename "${NOA_DATA%/}")
export NOA_SERVER_OUT=${NOA_SERVER_OUT:-$here/results/${name}_server}
mkdir -p "$NOA_SERVER_OUT"
echo "=== running; log in $NOA_SERVER_OUT/log.txt"
julia --project=$envdir $here/server.jl 2>&1 | tee "$NOA_SERVER_OUT/log.txt"
echo "=== done: $NOA_SERVER_OUT/report.md"
