# ===========================================================================
# Settings for a server run started from Julia (instead of server.sh).
#
# 1. Edit the values below. For a second experiment, copy this file (e.g.
#    config_run2.jl) so there is a record of what each run used.
# 2. Start a NEW Julia session in the repository root, with the server environment,
#    after setting XPRESSDIR (and XPAUTH_PATH if needed) in the shell:
#        julia --project=experiments/truncated_simplex/server_env
# 3. Run it:
#        include("experiments/truncated_simplex/server_config.jl")
#    or, without the REPL, from the shell (this also lets you keep a log):
#        julia --project=experiments/truncated_simplex/server_env \
#          experiments/truncated_simplex/server_config.jl 2>&1 | tee run_log.txt
#
# The settings are read once, so every run needs a new Julia session. A value of
# `nothing` keeps the script's own default. This file is the complete configuration:
# NOA_* variables set elsewhere (e.g. exported in the shell) are ignored.
# SERVER.md, section 5, explains every setting.
# ===========================================================================

# true: the smoke test on the small Norse case that ships with TulipaEnergyModel
# (3 alternatives, 1-2 s limits), to check the setup. It replaces NOA_DATA,
# NOA_N_ALT, NOA_CHECKPOINTS, NOA_LIMITS and NOA_SERVER_OUT below.
SMOKE = false

settings = [
    # --- the case (required) ---
    "NOA_DATA" => "/path/to/the/case",       # Tulipa input folder, TulipaEnergyModel 0.23 format

    # --- solver ---
    "NOA_SOLVER" => "xpress",                 # "xpress", or "highs" to test without Xpress
    "NOA_THREADS" => nothing,                 # e.g. 32; nothing = Xpress decides

    # --- alternatives ---
    "NOA_METHODS" => "Spores,HSJ",            # or "Spores", or "HSJ"
    "NOA_N_ALT" => 100,                       # alternatives per method and run
    "NOA_EPS" => 0.2,                         # budget: up to 20% above the cost optimum
    "NOA_UB_FACTOR" => 10,                    # bound for investments without one: 10 x their optimal capacity

    # --- barrier for the cost optimum (expected about 20 min) ---
    "NOA_BASE_TIME" => 3600,                  # safety time limit, s (3x the expected time)
    "NOA_BAR_GAPSTOP" => nothing,             # e.g. 1e-6; larger = faster, less accurate
    "NOA_BAR_PRIMALSTOP" => nothing,          # primal infeasibility tolerance
    "NOA_BAR_DUALSTOP" => nothing,            # dual infeasibility tolerance

    # --- crossover, only for the starting basis ---
    "NOA_CROSSOVER_ITERS" => 1,               # e.g. 100; "" = full crossover (very slow here)

    # --- primal simplex per alternative (5 minutes; about 20 h for both methods) ---
    "NOA_MODES" => "trajectory,pipeline",     # or just one of them
    "NOA_CHECKPOINTS" => "30,60,120,180,300", # trajectory: s per alternative; the last is the limit
                                              # and the reference, and gives the 5-minute set
    "NOA_LIMITS" => "60",                     # pipeline: one more set per value (here 1 min) to compare
    "NOA_MAX_EXTRA" => 10,                    # extra slices while there is no feasible point yet

    # --- advanced ---
    "NOA_ALT_PRESOLVE" => 0,                  # Xpress PRESOLVE for the alternatives
    "NOA_RESTORE" => "basis",                 # "rebuild" re-solves barrier for every run
    "NOA_CHECK_FEAS" => 1,                    # 0 skips checking every point against all constraints
    "NOA_FEAS_TOL" => 1e-5,                   # smallest tolerance of that check (relative to each bound)
    "NOA_FEAS_FACTOR" => 1,                   # tolerance >= this x the barrier point's violation
    "NOA_SELFCHECK" => 1,
    "NOA_SELFCHECK_ITERS" => 50,
    "NOA_FORCE_RAW" => 0,

    # --- output ---
    "NOA_SERVER_OUT" => nothing,              # nothing = experiments/truncated_simplex/results/<case>_server
    "NOA_OVERWRITE" => 0,                     # 1 replaces results already in that folder
]

# ---------------------------------------------------------------------------
# Nothing to edit below this line.
# ---------------------------------------------------------------------------
isdefined(Main, :prepare) &&
    error("server.jl is already loaded in this session: start a new Julia session for each run")

if SMOKE
    import TulipaEnergyModel
    smoke = Dict(
        "NOA_DATA" => joinpath(pkgdir(TulipaEnergyModel), "test", "inputs", "Norse"),
        "NOA_N_ALT" => 3,
        "NOA_CHECKPOINTS" => "1,2",
        "NOA_LIMITS" => "1",
        "NOA_SERVER_OUT" => joinpath(@__DIR__, "results", "smoke_" * string(Dict(settings)["NOA_SOLVER"])),
        "NOA_OVERWRITE" => 1,
    )
    settings = [k => get(smoke, k, v) for (k, v) in settings]
end

for k in collect(keys(ENV))
    startswith(k, "NOA_") && delete!(ENV, k)   # only this file's settings count
end
for (k, v) in settings
    v === nothing || (ENV[k] = string(v))
end
println("settings:")
foreach(((k, v),) -> v === nothing || println("  ", k, " = ", v), settings)

include(joinpath(@__DIR__, "server.jl"))
main()
