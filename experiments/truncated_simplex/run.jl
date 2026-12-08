# ===========================================================================
# Truncated primal simplex as a warm start between near-optimal alternatives.
#
# Question: NOA solves one LP per alternative, and only the objective changes
# between them. A primal simplex solve warm-started from the previous
# alternative stays feasible the whole time, so it can be stopped early and
# still give a valid alternative. If simplex improves the objective fast but
# spends a long tail proving optimality, a limit per alternative should save
# time while losing little diversity. This script measures both sides.
#
# For every modelling method and every solver configuration it
#   1. builds a TulipaEnergyModel case, relaxes integrality and solves it to
#      optimality (fresh model per configuration, so all start from the same
#      optimum and none inherits another's solver state);
#   2. expresses each investment decision as capacity in GW, the space NOA
#      diversifies in (see paper/norse_mga.jl for why not unit counts);
#   3. generates N_ALT alternatives with generate_alternatives_optimization!;
#   4. measures precision offline: it rebuilds each alternative's subproblem
#      (SPORES and HSJ only) and solves it exactly, outside the timing.
#
# Configurations (NOA_CONFIGS, comma separated, run in the order given):
#   default        the solver's default LP algorithm, no limit (what NOA does today)
#   primal         primal simplex, no limit (the exact reference for the rest)
#   time:T         primal simplex, at most T seconds per alternative
#   iter:N         primal simplex, at most N simplex iterations per alternative
#   reltime:F      time:T with T = F x the median alternative solve time of `primal`
#   reliter:F      iter:N with N = F x the median iteration count of `primal`
# The relative forms need the `primal` run of the same method first (in this
# call or already in NOA_OUT), so they adapt to any dataset size.
#
# Settings (environment variables, all optional):
#   NOA_DATA        Tulipa input folder              (default: paper/data/Norse)
#   NOA_METHODS     Spores,HSJ                       (comma separated)
#   NOA_CONFIGS     default,primal,reltime:0.1,reltime:0.25,reltime:0.5,reliter:0.1,reliter:0.25
#   NOA_N_ALT       alternatives per run             (default 10)
#   NOA_EPS         optimality gap                   (default 0.2)
#   NOA_SOLVER      highs | gurobi | xpress          (default highs; Xpress must be added
#                   to the environment first, see server.sh)
#   NOA_THREADS     solver threads, Gurobi and Xpress (default: solver default)
#   NOA_BASE_ALGO   default | ipm | ipm_nox          algorithm for the cost-optimal solve:
#                   the solver's default, barrier with crossover, or barrier without
#                   crossover. Without crossover there is no basis, so the first
#                   alternative's simplex solve starts cold; the others are warm.
#   NOA_BASE_TIME   time limit, s, for every exact solve (default 86400)
#   NOA_UB_FACTOR   give decisions without an investment limit an upper bound of
#                   FACTOR x their optimal capacity (or FACTOR x the largest optimal
#                   capacity if not built); SPORES needs finite bounds (default: none)
#   NOA_MEASURE     1 | 0  re-solve each subproblem exactly to measure precision (default 1)
#   NOA_OUT         output folder (default experiments/truncated_simplex/results/<data folder name>)
#
# Run from the repository root:
#   julia --project=experiments/truncated_simplex experiments/truncated_simplex/run.jl
# Configurations can also run as separate processes (e.g. one per server job)
# with the same NOA_OUT; each run rewrites the combined summary from all
# results found there. NOA_CONFIGS=none only rewrites the summary.
# ===========================================================================
using JuMP, Printf, Statistics, Dates, Logging, LinearAlgebra
using NearOptimalAlternatives
import TulipaEnergyModel as TEM
import TulipaIO as TIO
using DuckDB

env(k, d) = get(ENV, k, d)
const DATA =
    abspath(env("NOA_DATA", joinpath(@__DIR__, "..", "..", "paper", "data", "Norse")))
const METHODS = Symbol.(strip.(split(env("NOA_METHODS", "Spores,HSJ"), ",")))
const CONFIGS = strip.(
    split(
        env(
            "NOA_CONFIGS",
            "default,primal,reltime:0.1,reltime:0.25,reltime:0.5,reliter:0.1,reliter:0.25",
        ),
        ",",
    ),
)
const N_ALT = parse(Int, env("NOA_N_ALT", "10"))
const EPS = parse(Float64, env("NOA_EPS", "0.2"))
const SOLVER = lowercase(env("NOA_SOLVER", "highs"))
const THREADS = env("NOA_THREADS", "")
const BASE_ALGO = lowercase(env("NOA_BASE_ALGO", "default"))
const BASE_TIME = parse(Float64, env("NOA_BASE_TIME", "86400"))
const UB_FACTOR = env("NOA_UB_FACTOR", "")
const MEASURE = env("NOA_MEASURE", "1") == "1"
const OUTDIR = abspath(
    env("NOA_OUT", joinpath(@__DIR__, "results", basename(rstrip(DATA, ['/', '\\'])))),
)
global_logger(ConsoleLogger(stderr, Logging.Warn))   # silence NOA's per-step @info
say(msg) = (println("[", Dates.format(now(), "HH:MM:SS"), "] ", msg); flush(stdout))

# --- solver ----------------------------------------------------------------
SOLVER in ("highs", "gurobi", "xpress") ||
    error("NOA_SOLVER must be highs, gurobi or xpress, got $SOLVER")
BASE_ALGO in ("default", "ipm", "ipm_nox") ||
    error("NOA_BASE_ALGO must be default, ipm or ipm_nox")
if SOLVER == "highs"
    @eval using HiGHS
elseif SOLVER == "gurobi"
    @eval using Gurobi
else
    @eval using Xpress
end
# For cases with profiles in wide format (see prepare_wide_profiles!). Only the server
# environment has it; the Norse experiments do not need it.
Base.find_package("TulipaClustering") === nothing || @eval import TulipaClustering

function make_optimizer()
    if SOLVER == "highs"
        attrs = Any["output_flag"=>false, "time_limit"=>BASE_TIME]
        # Interior point with crossover, so the optimum comes with a basis to warm-start from.
        BASE_ALGO == "ipm" && append!(attrs, ["solver" => "ipm", "run_crossover" => "on"])
        BASE_ALGO == "ipm_nox" && append!(attrs, ["solver" => "ipm", "run_crossover" => "off"])
        return optimizer_with_attributes(HiGHS.Optimizer, attrs...)
    elseif SOLVER == "xpress"
        # MAXTIME < 0 is a hard limit in seconds (what MOI.TimeLimitSec sets in Xpress.jl).
        # KEEPBASIS = 1 starts every solve from the previous basis (the warm start).
        # MOI_SOLVE_MODE is passed by Xpress.jl as the algorithm flags of XPRSoptimize.
        attrs = Any["OUTPUTLOG"=>0, "MAXTIME"=>-round(Int, BASE_TIME), "KEEPBASIS"=>1]
        THREADS == "" || push!(attrs, "THREADS" => parse(Int, THREADS))
        BASE_ALGO == "ipm" && append!(attrs, ["MOI_SOLVE_MODE" => "b", "CROSSOVER" => 1])
        BASE_ALGO == "ipm_nox" && append!(attrs, ["MOI_SOLVE_MODE" => "b", "CROSSOVER" => 0])
        return optimizer_with_attributes(Xpress.Optimizer, attrs...)
    else
        attrs = Any["OutputFlag"=>0, "TimeLimit"=>BASE_TIME]
        THREADS == "" || push!(attrs, "Threads" => parse(Int, THREADS))
        BASE_ALGO == "ipm" && append!(attrs, ["Method" => 2, "Crossover" => -1])
        BASE_ALGO == "ipm_nox" && append!(attrs, ["Method" => 2, "Crossover" => 0])
        return optimizer_with_attributes(Gurobi.Optimizer, attrs...)
    end
end

"""
Set a solver option. JuMP discards a model's results when an option is set through
the model, so NOA could no longer read the cost optimum. With `keep_results`, the
option is set on the solver directly instead, which keeps the results and the basis.
This replaces re-solving the cost problem after switching algorithm, which after a
barrier solve without crossover would be a full cold simplex solve.
"""
function set_solver_option!(model, name, value; keep_results = false)
    if keep_results
        MOI.set(backend(model), MOI.RawOptimizerAttribute(name), value)
    else
        set_attribute(model, name, value)
    end
end

function use_primal_simplex!(model; keep_results = false)
    if SOLVER == "highs"
        set_solver_option!(model, "solver", "simplex"; keep_results)
        set_solver_option!(model, "simplex_strategy", 4; keep_results)
    elseif SOLVER == "xpress"
        set_solver_option!(model, "MOI_SOLVE_MODE", "p"; keep_results)
    else
        set_solver_option!(model, "Method", 0; keep_results)
    end
end

function set_iteration_limit!(model, n; keep_results = false)
    if SOLVER == "highs"
        set_solver_option!(
            model,
            "simplex_iteration_limit",
            n === nothing ? typemax(Int32) : Int(n);
            keep_results,
        )
    elseif SOLVER == "xpress"
        set_solver_option!(
            model,
            "LPITERLIMIT",
            n === nothing ? 2147483645 : Int(n);
            keep_results,
        )
    else
        set_solver_option!(
            model,
            "IterationLimit",
            n === nothing ? Inf : Float64(n);
            keep_results,
        )
    end
end

# --- model -----------------------------------------------------------------
"""
Prepare a case whose profiles come in wide format: a table `profiles_wide` (file
`profiles-wide.csv`) with columns `milestone_year`, `timestep` and one column per profile,
and without the representative-period tables. These are the steps the case's owners use
before Tulipa fills in defaults:

1. drop the index column `column000` that an export may have added;
2. turn the wide profiles into Tulipa's long `profiles` table (TulipaClustering);
3. build one representative period covering the whole horizon (`dummy_cluster!`), which
   creates the representative-period tables with a `milestone_year` column.

Does nothing if there is no `profiles_wide` table, or if NOA_WIDE_PROFILES=0.
"""
function prepare_wide_profiles!(con)
    tables = [r.table_name for r in DBInterface.execute(con, "SELECT table_name FROM information_schema.tables")]
    ("profiles_wide" in tables && env("NOA_WIDE_PROFILES", "1") != "0") || return
    isdefined(Main, :TulipaClustering) ||
        error("the case has profiles in wide format (profiles_wide), which needs the package " *
              "TulipaClustering: run with the server environment (server_env)")
    say("profiles in wide format: converting them and building one representative period (TulipaClustering)")
    DBInterface.execute(con, "ALTER TABLE profiles_wide DROP COLUMN IF EXISTS column000")
    TulipaClustering.transform_wide_to_long!(con, "profiles_wide", "profiles";
        exclude_columns = ["milestone_year", "timestep"])
    DBInterface.execute(con,
        "CREATE OR REPLACE TABLE profiles AS FROM profiles ORDER BY profile_name, milestone_year, timestep")
    TulipaClustering.dummy_cluster!(con;
        layout = TulipaClustering.ProfilesTableLayout(year = :milestone_year))
end

"""
Build the Tulipa case and relax integrality; `add_capacity_variables!` solves it.
Returns the model, the investment variables, a label for each, and the capacity per
unit in GW.
"""
function load_case()
    con = DBInterface.connect(DuckDB.DB)
    TIO.read_csv_folder(con, DATA)
    prepare_wide_profiles!(con)
    TEM.populate_with_defaults!(con)
    ep = TEM.EnergyProblem(con)
    TEM.create_model!(ep)
    model = ep.model
    relax_integrality(model)
    set_optimizer(model, make_optimizer())
    set_silent(model)

    mw = Dict{String,Float64}()
    for r in DBInterface.execute(con, "SELECT asset, capacity FROM asset")
        mw[r.asset] = r.capacity
    end
    for r in DBInterface.execute(
        con,
        "SELECT from_asset, to_asset, capacity FROM flow WHERE is_transport",
    )
        mw[r.from_asset*"|"*r.to_asset] = r.capacity
    end
    units, labels, gw_per_unit = VariableRef[], String[], Float64[]
    for sym in (:assets_investment, :flows_investment), v in ep.variables[sym].container
        v isa VariableRef || continue
        s = string(v)
        m = match(r"assets_investment\[(\d+),(.+)\]", s)
        if m !== nothing
            key, lab = String(m[2]), "$(m[2]) ($(m[1]))"
        else
            m = match(r"flows_investment\[(\d+),\(\"(.+)\", \"(.+)\"\)\]", s)
            m === nothing && error("unexpected investment variable name: $s")
            key, lab = m[2] * "|" * m[3], "$(m[2])->$(m[3]) ($(m[1]))"
        end
        push!(units, v)
        push!(labels, lab)
        push!(gw_per_unit, mw[key] / 1000)
    end
    isempty(units) && error("no investment variables found in $DATA")
    return model, units, labels, gw_per_unit
end

"""
Add one variable per investment decision holding its capacity in GW, linked to
the unit count, and solve the cost-optimal problem with them. Returns them with their
upper bounds (Inf where there is none). The solver time of the cost-optimal solve
is stored in `model.ext[:base_solve_time]`.

The model is solved once, after the variables are added, so a barrier base solve is
not run twice. Only NOA_UB_FACTOR needs the optimum before the bounds are known; then
the model is solved twice and both solves are counted.
"""
function add_capacity_variables!(model, units, gw, method; resolve_with_simplex = false)
    n = length(units)
    base_solve_time = 0.0
    x0 = zeros(n)
    if UB_FACTOR != "" && !all(has_upper_bound, units)
        optimize!(model)
        is_solved_and_feasible(model) ||
            error("cost-optimal solve failed: $(termination_status(model))")
        base_solve_time += solve_time(model)
        x0 = value.(units) .* gw
        # The second solve only adds the capacity variables; warm primal simplex finishes
        # it in a few iterations, where a second barrier solve would start over.
        resolve_with_simplex && use_primal_simplex!(model)
    end
    ub = fill(Inf, n)
    for i = 1:n
        if has_upper_bound(units[i])
            ub[i] = upper_bound(units[i]) * gw[i]
        elseif UB_FACTOR != ""
            f = parse(Float64, UB_FACTOR)
            ub[i] = f * (x0[i] > 1e-9 ? x0[i] : maximum(x0))
        end
    end
    if method == :Spores && any(isinf, ub)
        error(
            "SPORES needs an upper bound on every decision; $(count(isinf, ub)) have none. " *
            "Add investment limits to the data or set NOA_UB_FACTOR (e.g. 10).",
        )
    end
    @variable(model, cap_gw[i=1:n] >= 0)
    for i = 1:n
        isinf(ub[i]) || set_upper_bound(cap_gw[i], ub[i])
    end
    @constraint(model, [i = 1:n], cap_gw[i] == gw[i] * units[i])
    optimize!(model)
    is_solved_and_feasible(model) ||
        error("cost-optimal solve failed: $(termination_status(model))")
    model.ext[:base_solve_time] = base_solve_time + solve_time(model)
    return collect(cap_gw), ub
end

# --- configurations ----------------------------------------------------------
"Median of a column of the `primal` run's alternatives.csv for `method`."
function primal_median(method, column)
    file = joinpath(OUTDIR, string(method), "primal", "alternatives.csv")
    isfile(file) || error("relative configuration needs the `primal` run first ($file)")
    rows = read_csv(file)
    return median(parse.(Float64, [r[column] for r in rows]))
end

"Turn a configuration name into (kind, limit), resolving relative limits."
function resolve(method, cfg)
    cfg in ("default", "primal") && return (cfg, nothing)
    kind, val = split(cfg, ":")
    f = parse(Float64, val)
    kind == "time" && return ("time", f)
    kind == "iter" && return ("iter", round(Int, f))
    kind == "reltime" && return ("time", f * primal_median(method, "solve_time"))
    kind == "reliter" &&
        return ("iter", max(1, round(Int, f * primal_median(method, "simplex_iterations"))))
    error("unknown configuration $cfg")
end

# --- precision -----------------------------------------------------------------
"""
Weights of alternative i's objective (minimised) as NOA builds them, from the
points before it: SPORES adds point ./ ub for every earlier point (optimum
included); HSJ uses 1 where the previous point is non-zero.
"""
function subproblem_weights(method, points, ub, i)
    if method == :Spores
        w = zeros(length(ub))
        for p in points[1:i], j in eachindex(ub)
            ub[j] == 0 || (w[j] += p[j] / ub[j])
        end
        return w
    elseif method == :HSJ
        return [p == 0 ? 0.0 : 1.0 for p in points[i]]
    end
    return nothing
end

"""
For each alternative: the objective at its starting point (the previous point),
at the point found, and at the subproblem's exact optimum. `progress` is the share
of the possible improvement the solve achieved (1 = solved exactly).
"""
function measure!(model, method, vars, points, ub)
    rows = NamedTuple[]
    set_time_limit_sec(model, BASE_TIME)
    set_iteration_limit!(model, nothing)
    use_primal_simplex!(model)
    for i = 1:(length(points)-1)
        w = subproblem_weights(method, points, ub, i)
        w === nothing && return rows
        f_start = dot(w, points[i])
        f_found = dot(w, points[i+1])
        @objective(model, Min, dot(w, vars))
        optimize!(model)
        is_solved_and_feasible(model) ||
            error("exact re-solve of subproblem $i failed: $(termination_status(model))")
        f_star = objective_value(model)
        room = f_start - f_star
        progress = room > 1e-9 * max(1.0, abs(f_start)) ? (f_start - f_found) / room : 1.0
        push!(
            rows,
            (f_start = f_start, f_found = f_found, f_star = f_star, progress = progress),
        )
    end
    return rows
end

# --- one run -----------------------------------------------------------------
function run_config(method, cfg)
    kind, limit = resolve(method, cfg)
    dir = joinpath(OUTDIR, string(method), replace(cfg, ":" => "_"))   # ":" is not allowed in Windows folder names
    mkpath(dir)
    say("$method / $cfg: building and solving the case")
    t0 = time()
    model, units, labels, gw = load_case()
    vars, ub = add_capacity_variables!(model, units, gw, method)
    base_time = time() - t0
    base_solve_time = model.ext[:base_solve_time]
    base_cost = objective_value(model)

    kwargs = Dict{Symbol,Any}()
    if kind != "default"
        # Set on the solver directly, keeping the cost optimum and its basis (if any).
        use_primal_simplex!(model; keep_results = true)
        if kind == "iter"
            set_iteration_limit!(model, limit; keep_results = true)
            kwargs[:accept_truncated] = true
        end
        kind == "time" && (kwargs[:time_limit_per_alternative] = limit)
        if !is_solved_and_feasible(model)
            # A solver that dropped its results when the option changed: re-solve
            # (warm if there is a basis) and count it as part of the base solve.
            say("$method / $cfg: solver dropped its results; re-solving the cost optimum")
            optimize!(model)
            is_solved_and_feasible(model) || error("re-solving the cost optimum failed")
            base_solve_time += solve_time(model)
        end
    end
    x0 = value.(vars)
    say(
        @sprintf(
            "%s / %s: base %.1fs (solver %.1fs), cost %.6g; generating %d alternatives%s",
            method,
            cfg,
            base_time,
            base_solve_time,
            base_cost,
            N_ALT,
            limit === nothing ? "" :
            " (limit $(kind == "time" ? @sprintf("%.3gs", limit) : "$limit iterations"))"
        )
    )

    mga_time = @elapsed res = generate_alternatives_optimization!(
        model,
        EPS,
        vars,
        N_ALT;
        modeling_method = method,
        kwargs...,
    )
    points = [[x0]; [[s[v] for v in vars] for s in res.solutions]]
    prec = MEASURE ? measure!(model, method, vars, points, ub) : NamedTuple[]

    # alternatives.csv: one row per alternative
    open(joinpath(dir, "alternatives.csv"), "w") do io
        println(
            io,
            "index,status,truncated,fallback,solve_time,simplex_iterations,diversity_objective,cost_ratio,dist_to_optimum_gw,f_start,f_found,f_star,progress",
        )
        for (i, t) in enumerate(res.tags)
            p =
                i <= length(prec) ? prec[i] :
                (f_start = NaN, f_found = NaN, f_star = NaN, progress = NaN)
            println(
                io,
                join(
                    [
                        t.index,
                        t.status,
                        t.truncated,
                        t.fallback,
                        t.solve_time,
                        coalesce(t.simplex_iterations, -1),
                        t.diversity_objective,
                        res.objective_values[i] / base_cost,
                        norm(points[i+1] - x0),
                        p.f_start,
                        p.f_found,
                        p.f_star,
                        p.progress,
                    ],
                    ",",
                ),
            )
        end
    end
    # points.csv: capacity (GW) per decision, optimum and every alternative
    open(joinpath(dir, "points.csv"), "w") do io
        println(io, "decision,optimum," * join(["alt$i" for i = 1:N_ALT], ","))
        for j in eachindex(labels)
            println(
                io,
                "\"$(labels[j])\"," * join([@sprintf("%.6f", p[j]) for p in points], ","),
            )
        end
    end
    # run.csv: one row describing the run
    open(joinpath(dir, "run.csv"), "w") do io
        println(
            io,
            "method,config,kind,limit,solver,base_algo,n_alt,eps,base_time,base_cost,mga_wall_time,data,finished,base_solve_time",
        )
        println(
            io,
            join(
                [
                    method,
                    cfg,
                    kind,
                    something(limit, ""),
                    SOLVER,
                    BASE_ALGO,
                    N_ALT,
                    EPS,
                    base_time,
                    base_cost,
                    mga_time,
                    "\"$DATA\"",
                    now(),
                    base_solve_time,
                ],
                ",",
            ),
        )
    end
    n_trunc = count(t -> t.truncated, res.tags)
    n_fb = count(t -> t.fallback, res.tags)
    say(
        @sprintf(
            "%s / %s: done, solver time %.1fs (wall %.1fs), %d truncated, %d fallbacks%s",
            method,
            cfg,
            sum(t.solve_time for t in res.tags),
            mga_time,
            n_trunc,
            n_fb,
            isempty(prec) ? "" :
            @sprintf(", mean progress %.3f", mean(p.progress for p in prec))
        )
    )
end

# --- summary -------------------------------------------------------------------
"Minimal CSV reader (header + rows, no quoted commas in the columns used here)."
function read_csv(file)
    lines = readlines(file)
    header = split(lines[1], ",")
    return [Dict(zip(header, split(l, ","))) for l in lines[2:end] if !isempty(l)]
end

function points_matrix(dir)
    rows = readlines(joinpath(dir, "points.csv"))[2:end]
    # the label is quoted and may contain commas; the numbers follow the last quote
    return reduce(
        vcat,
        [parse.(Float64, split(r[(findlast('"', r)+2):end], ","))' for r in rows],
    )
end

function summarize()
    rows = NamedTuple[]
    isdir(OUTDIR) || return
    for method in sort(readdir(OUTDIR)),
        cfg in
        (isdir(joinpath(OUTDIR, method)) ? readdir(joinpath(OUTDIR, method)) : String[])

        dir = joinpath(OUTDIR, method, cfg)
        isfile(joinpath(dir, "run.csv")) || continue
        run = only(read_csv(joinpath(dir, "run.csv")))
        alts = read_csv(joinpath(dir, "alternatives.csv"))
        X = points_matrix(dir)                       # decisions x (optimum, alt1..)
        A = X[:, 2:end]
        pair = [norm(A[:, a] - A[:, b]) for a in axes(A, 2) for b in axes(A, 2) if a < b]
        prog = filter(!isnan, parse.(Float64, [a["progress"] for a in alts]))
        push!(
            rows,
            (
                method = method,
                config = cfg,
                kind = run["kind"],
                limit = run["limit"],
                solver_time = sum(parse(Float64, a["solve_time"]) for a in alts),
                wall_time = parse(Float64, run["mga_wall_time"]),
                iterations = sum(parse(Float64, a["simplex_iterations"]) for a in alts),
                truncated = count(a -> a["truncated"] == "true", alts),
                fallbacks = count(a -> a["fallback"] == "true", alts),
                mean_progress = isempty(prog) ? NaN : mean(prog),
                min_progress = isempty(prog) ? NaN : minimum(prog),
                mean_dist_to_optimum = mean(
                    parse(Float64, a["dist_to_optimum_gw"]) for a in alts
                ),
                min_pairwise = isempty(pair) ? NaN : minimum(pair),
                mean_pairwise = isempty(pair) ? NaN : mean(pair),
                distinct = count(
                    j -> all(norm(X[:, j] - X[:, k]) > 1e-3 for k = 1:(j-1)),
                    2:size(X, 2),
                ),
                n_alt = parse(Int, run["n_alt"]),
                # Added later; older run.csv files lack it.
                base_solve_time = parse(Float64, get(run, "base_solve_time", "NaN")),
                base_algo = run["base_algo"],
                # Alternatives that use the whole budget. Exact MGA alternatives always
                # do; a truncated one can stop inside the near-optimal region.
                on_budget = count(
                    a -> parse(Float64, a["cost_ratio"]) >= 1 + parse(Float64, run["eps"]) - 1e-6,
                    alts,
                ),
            ),
        )
    end
    isempty(rows) && return
    ref(r, cfg, field) = (
        m = filter(x -> x.method == r.method && x.config == cfg, rows);
        isempty(m) ? NaN : getfield(only(m), field)
    )
    open(joinpath(OUTDIR, "summary.csv"), "w") do io
        println(
            io,
            "method,config,kind,limit,solver_time,wall_time,iterations,truncated,fallbacks,mean_progress,min_progress,mean_dist_to_optimum_gw,min_pairwise_gw,mean_pairwise_gw,distinct,n_alt,speedup_vs_primal,speedup_vs_default,diversity_vs_primal,base_algo,base_solve_time,total_solver_time,on_budget",
        )
        for r in rows
            println(
                io,
                join(
                    [
                        r.method,
                        r.config,
                        r.kind,
                        r.limit,
                        r.solver_time,
                        r.wall_time,
                        r.iterations,
                        r.truncated,
                        r.fallbacks,
                        r.mean_progress,
                        r.min_progress,
                        r.mean_dist_to_optimum,
                        r.min_pairwise,
                        r.mean_pairwise,
                        r.distinct,
                        r.n_alt,
                        ref(r, "primal", :solver_time) / r.solver_time,
                        ref(r, "default", :solver_time) / r.solver_time,
                        r.mean_pairwise / ref(r, "primal", :mean_pairwise),
                        r.base_algo,
                        r.base_solve_time,
                        r.base_solve_time + r.solver_time,
                        r.on_budget,
                    ],
                    ",",
                ),
            )
        end
    end
    open(joinpath(OUTDIR, "report.md"), "w") do io
        println(io, "# Truncated primal simplex: results\n")
        println(
            io,
            "Data: `$DATA`. Solver times are summed over the alternatives, as reported by the solver. ",
            "Progress is the share of each subproblem's possible improvement that was achieved (1 = exact). ",
            "Distances are Euclidean, in GW, between capacity vectors.\n",
        )
        println(
            io,
            "| Method | Config | Limit | Solver time (s) | Speed-up vs primal | Speed-up vs default | Truncated | Fallbacks | Mean progress | Min progress | Mean pairwise distance | vs primal | Distinct |",
        )
        println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in rows
            lim =
                r.limit == "" ? "" :
                r.kind == "time" ? @sprintf("%.3g s", parse(Float64, r.limit)) :
                "$(r.limit) it"
            @printf(
                io,
                "| %s | %s | %s | %.2f | %.2f | %.2f | %d/%d | %d | %.3f | %.3f | %.2f | %.2f | %d/%d |\n",
                r.method,
                r.config,
                lim,
                r.solver_time,
                ref(r, "primal", :solver_time) / r.solver_time,
                ref(r, "default", :solver_time) / r.solver_time,
                r.truncated,
                r.n_alt,
                r.fallbacks,
                r.mean_progress,
                r.min_progress,
                r.mean_pairwise,
                r.mean_pairwise / ref(r, "primal", :mean_pairwise),
                r.distinct,
                r.n_alt
            )
        end
    end
    say("summary written to $(joinpath(OUTDIR, "summary.csv")) and report.md")
end

# --- main --------------------------------------------------------------------
"""
Compile NOA's solve path on a tiny LP first, so the first configuration's wall
time is not inflated by compilation (solver-reported times are unaffected anyway).
"""
function warm_up()
    m = Model(make_optimizer())
    set_silent(m)
    @variable(m, 0 <= y[1:3] <= 1)
    @constraint(m, sum(y) >= 1)
    @objective(m, Min, sum(y))
    optimize!(m)
    for method in METHODS
        mm = copy(m)
        set_optimizer(mm, make_optimizer())
        set_silent(mm)
        optimize!(mm)
        generate_alternatives_optimization!(
            mm,
            0.1,
            all_variables(mm),
            2;
            modeling_method = method,
            time_limit_per_alternative = 10.0,
        )
    end
end

# Only run when executed as a script, so other scripts (profile.jl) can include this
# file for its functions.
if abspath(PROGRAM_FILE) == @__FILE__
    say(
        "data=$DATA solver=$SOLVER base_algo=$BASE_ALGO methods=$(join(METHODS, ",")) n_alt=$N_ALT eps=$EPS -> $OUTDIR",
    )
    if CONFIGS != ["none"]
        warm_up()
        for method in METHODS, cfg in CONFIGS
            try
                run_config(method, cfg)
            catch err
                # Log and move on, so one failed configuration does not end a long sweep.
                say("$method / $cfg: FAILED: " * first(sprint(showerror, err), 300))
            end
        end
    end
    summarize()
end
