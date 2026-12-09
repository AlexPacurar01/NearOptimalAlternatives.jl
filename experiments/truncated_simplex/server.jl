# ===========================================================================
# Truncated primal simplex for near-optimal alternatives on a case too large to solve
# exactly (exact simplex, or barrier with full crossover, does not finish in weeks).
#
# The procedure:
#   1. Barrier, without crossover, solves the cost-optimal problem to the accuracy set
#      by NOA_BAR_GAPSTOP / NOA_BAR_PRIMALSTOP (or until NOA_BASE_TIME). Its point and
#      cost are taken as good enough; the cost sets the budget, (1 + NOA_EPS) x cost,
#      exactly as NOA does.
#   2. Crossover runs from that solution for at most NOA_CROSSOVER_ITERS iterations
#      (default 1), only to obtain a basis. That basis need not be optimal or even
#      primal feasible.
#   3. Every alternative is solved with primal simplex under a time limit, starting
#      from that basis for the first alternative and from where the previous one stopped
#      for the others. If the basis is not primal feasible, primal simplex first
#      restores feasibility. The point the solver stopped at is used if it is feasible:
#      by default the solver's own count of violated constraints must be 0
#      (NOA_CHECK_FEAS=solver); NOA_CHECK_FEAS=full checks every constraint in Julia
#      instead, with the accuracy of the barrier point. Violations are relative to each
#      row's size: the largest of 1, its bound and its activity sum |a_i x_i|.
#
# There is no exact optimum to compare with, so precision is measured against the
# longest time given:
#   trajectory  each alternative is solved up to each checkpoint (NOA_CHECKPOINTS,
#               cumulative seconds), recording the objective at each. Progress at a
#               checkpoint = share of the improvement reached by the last checkpoint.
#               A long tail shows as progress near 1 at the early checkpoints.
#   pipeline    the whole set with one time limit per alternative (one run per value
#               of NOA_LIMITS): total time, budget use, diversity.
# Every run starts from the same basis (reloaded), so the base solve is done once.
#
# NearOptimalAlternatives is not called directly: Xpress.jl reports an LP stopped at a
# limit as having no solution, so JuMP cannot read the point and NOA would finish the
# solve instead. This script reads the point from the solver directly and builds the
# SPORES and HSJ objectives as NOA does (`subproblem_weights` in run.jl).
#
# SERVER.md documents every setting; server.sh sets up the environment and runs this.
# ===========================================================================
# Defaults of the server run, used when the variable is not set (run.jl, which reads
# them, has defaults for small cases instead). Set to "" explicitly to get run.jl's
# meaning of empty (e.g. NOA_UB_FACTOR="" requires bounds in the data).
for (k, v) in ("NOA_SOLVER" => "xpress", "NOA_N_ALT" => "100", "NOA_UB_FACTOR" => "10",
    "NOA_BASE_TIME" => "3600")
    haskey(ENV, k) || (ENV[k] = v)
end
include(joinpath(@__DIR__, "run.jl"))   # settings and helpers; run.jl's main block does not run

parse_list(s) = parse.(Float64, strip.(split(s, ",")))
optional(k) = (v = strip(env(k, "")); isempty(v) ? nothing : parse(Float64, v))
const MODES = strip.(split(env("NOA_MODES", "trajectory,pipeline"), ","))
const CHECKPOINTS = parse_list(env("NOA_CHECKPOINTS", "30,60,120,180,300"))
const LIMITS = parse_list(env("NOA_LIMITS", "60"))
const CROSSOVER_ITERS = env("NOA_CROSSOVER_ITERS", "1")   # "" = full crossover
const BAR_GAPSTOP = optional("NOA_BAR_GAPSTOP")
const BAR_PRIMALSTOP = optional("NOA_BAR_PRIMALSTOP")
const BAR_DUALSTOP = optional("NOA_BAR_DUALSTOP")
const RESTORE = env("NOA_RESTORE", "basis")
# How each alternative's point is checked for feasibility:
#   solver  ask the solver how many constraints the point violates (cheap; default)
#   full    evaluate every constraint in Julia (exact, but ~30 s per point on a model
#           with 15 million constraints)
#   off     accept every point the solver returns
# The barrier point is always checked in full (once), unless this is off.
const CHECK_MODE = let v = lowercase(env("NOA_CHECK_FEAS", "solver"))
    v in ("1", "full") ? "full" : v in ("0", "off") ? "off" : v == "solver" ? "solver" :
    error("NOA_CHECK_FEAS must be solver, full or off")
end
const FEAS_TOL = parse(Float64, env("NOA_FEAS_TOL", "1e-5"))
const FEAS_FACTOR = parse(Float64, env("NOA_FEAS_FACTOR", "1"))
# The barrier point may violate the constraints at most this much (relative); above it,
# barrier did not converge and the run stops (the tolerance would be meaningless).
const MAX_BASE_VIOL = parse(Float64, env("NOA_MAX_BASE_VIOL", "1e-3"))
const ALT_PRESOLVE = parse(Int, env("NOA_ALT_PRESOLVE", "0"))   # Xpress PRESOLVE for the alternatives
const MAX_EXTRA = parse(Int, env("NOA_MAX_EXTRA", "10"))
const SELFCHECK = env("NOA_SELFCHECK", "1") == "1"
const SELFCHECK_ITERS = parse(Int, env("NOA_SELFCHECK_ITERS", "50"))
const FORCE_RAW = env("NOA_FORCE_RAW", "0") == "1"
const OVERWRITE = env("NOA_OVERWRITE", "0") == "1"
const OUT = abspath(
    env(
        "NOA_SERVER_OUT",
        joinpath(@__DIR__, "results", basename(rstrip(DATA, ['/', '\\'])) * "_server"),
    ),
)
issorted(CHECKPOINTS) || error("NOA_CHECKPOINTS must be increasing")
RESTORE in ("basis", "rebuild") || error("NOA_RESTORE must be basis or rebuild")
all(m -> m in ("trajectory", "pipeline", "summary"), MODES) ||
    error("NOA_MODES: trajectory, pipeline and/or summary")
SOLVER in ("xpress", "highs") || error("server.jl supports NOA_SOLVER=xpress or highs")

"Shortest time limit the solver accepts. Xpress.jl sets whole seconds (MAXTIME)."
slice(t) = SOLVER == "xpress" ? max(1.0, round(t)) : max(t, 1e-3)

# --- direct solver access ------------------------------------------------------------
"Call a solver C function with the optimizer, or with its pointer if the wrapper wants that."
function c_call(f, opt, args...)
    try
        return f(opt, args...)
    catch err
        err isa MethodError || rethrow()
        return f(opt.inner, args...)
    end
end

# Xpress: the sizes of the original (not presolved) problem, which the basis and
# solution functions use.
nrows(opt) = SOLVER == "highs" ? Int(HiGHS.Highs_getNumRow(opt)) :
             Int(MOI.get(opt, MOI.RawOptimizerAttribute("ORIGINALROWS")))
ncols(opt) = SOLVER == "highs" ? Int(HiGHS.Highs_getNumCol(opt)) :
             Int(MOI.get(opt, MOI.RawOptimizerAttribute("ORIGINALCOLS")))

"""
The module that holds Xpress's C functions (XPRSgetbasis, ...): `Xpress.Lib` in older
versions of Xpress.jl, the `Xpress` module itself in newer ones.
"""
xlib() = isdefined(Xpress, :Lib) ? getfield(Xpress, :Lib) : Xpress

"Whether this Xpress can run crossover on a given solution (XPRScrossoverlpsol)."
xpress_crossover_lpsol() = SOLVER == "xpress" && isdefined(xlib(), :XPRScrossoverlpsol)

"Set an Xpress control if this version has it; report and continue if not."
function try_control!(opt, name, value)
    try
        MOI.set(opt, MOI.RawOptimizerAttribute(name), value)
    catch err
        say("note: could not set $name: " * first(sprint(showerror, err), 120))
    end
end

"""
The solver's current primal values and row duals, one value per JuMP variable (column j
is the variable with index j; `prepare` checks this). Works after a solve stopped at a
limit, when JuMP has no result.
"""
function raw_solution(model)
    opt = unsafe_backend(model)
    n, m = num_variables(model), nrows(opt)
    ncols(opt) == n || error("the solver has $(ncols(opt)) columns, JuMP $n variables")
    x, dual = zeros(n), zeros(m)
    if SOLVER == "highs"
        ret = c_call(HiGHS.Highs_getSolution, opt, x, zeros(n), zeros(m), dual)
        ret >= 0 || error("Highs_getSolution returned $ret")
    else
        # XPRSgetlpsol returns the current LP solution, also when a solve was stopped. It
        # is deprecated in Xpress 9 but still present; the newer functions are the fallback.
        L = xlib()
        if isdefined(L, :XPRSgetlpsol)
            ret = c_call(L.XPRSgetlpsol, opt, x, C_NULL, dual, C_NULL)
            ret == 0 || error("XPRSgetlpsol returned $ret")
        else
            st = Ref{Cint}(0)
            ret = c_call(L.XPRSgetsolution, opt, st, x, Cint(0), Cint(n - 1))
            ret == 0 && st[] != 0 || error("XPRSgetsolution returned $ret, status $(st[]) (no solution)")
            isdefined(L, :XPRSgetduals) &&
                c_call(L.XPRSgetduals, opt, Ref{Cint}(0), dual, Cint(0), Cint(m - 1))
        end
    end
    return x, dual
end
raw_point(model) = first(raw_solution(model))

const BASIC = Cint(1)   # status code of a basic variable or row, in HiGHS and in Xpress

"The solver's current basis, or `nothing` if it has none."
function get_basis(model)
    opt = unsafe_backend(model)
    try
        n, m = ncols(opt), nrows(opt)
        c, r = zeros(Cint, n), zeros(Cint, m)
        if SOLVER == "highs"
            c_call(HiGHS.Highs_getBasis, opt, c, r) >= 0 || return nothing
        else
            c_call(xlib().XPRSgetbasis, opt, r, c) == 0 || return nothing
        end
        nb = count(==(BASIC), c) + count(==(BASIC), r)
        if nb != m
            # HiGHS cannot load a basis of the wrong size. Xpress may accept one from an
            # unfinished crossover (with superbasic entries); the self-check tests it.
            SOLVER == "highs" && return nothing
            say("note: the basis has $nb basic entries for $m rows")
        end
        return (cols = c, rows = r)
    catch err
        say("no basis available: " * first(sprint(showerror, err), 200))
    end
    return nothing
end

"Load a basis saved before the budget row was added; that row (the last) is basic."
function load_basis!(model, basis)
    opt = unsafe_backend(model)
    rows = [basis.rows; BASIC]
    nrows(opt) == length(rows) || error("row count changed since the basis was saved")
    if SOLVER == "highs"
        # Without this, HiGHS keeps internal simplex state and the loaded basis does not
        # fully take effect (the self-check showed a different path).
        c_call(HiGHS.Highs_clearSolver, opt)
        c_call(HiGHS.Highs_setBasis, opt, basis.cols, rows) >= 0 || error("Highs_setBasis failed")
    else
        c_call(xlib().XPRSloadbasis, opt, rows, basis.cols) == 0 || error("XPRSloadbasis failed")
    end
end

"Make the next solve ignore the solver's basis (a crash start); only used without a basis."
function cold_start!(model)
    opt = unsafe_backend(model)
    SOLVER == "highs" && c_call(HiGHS.Highs_clearSolver, opt)
    SOLVER == "xpress" && MOI.set(opt, MOI.RawOptimizerAttribute("KEEPBASIS"), 0)
end
"After a cold solve, keep the basis again for the following solves."
after_cold!(model) =
    SOLVER == "xpress" && MOI.set(unsafe_backend(model), MOI.RawOptimizerAttribute("KEEPBASIS"), 1)

"""
Barrier for the cost-optimal solve, with the chosen accuracy. Without crossover, unless
`combined`: then crossover runs in the same solve, limited to NOA_CROSSOVER_ITERS
iterations (the fallback for an Xpress without XPRScrossoverlpsol).
"""
function use_barrier!(model; combined = false)
    if SOLVER == "highs"
        set_attribute(model, "solver", "ipm")
        set_attribute(model, "run_crossover", "off")
        BAR_GAPSTOP === nothing || set_attribute(model, "ipm_optimality_tolerance", BAR_GAPSTOP)
        BAR_PRIMALSTOP === nothing || set_attribute(model, "primal_feasibility_tolerance", BAR_PRIMALSTOP)
        BAR_DUALSTOP === nothing || set_attribute(model, "dual_feasibility_tolerance", BAR_DUALSTOP)
    else
        set_attribute(model, "MOI_SOLVE_MODE", "b")
        set_attribute(model, "MOI_POST_SOLVE", true)   # return to the original problem after a solve
        if combined
            set_attribute(model, "CROSSOVER", 1)       # primal crossover first
            CROSSOVER_ITERS == "" ||
                set_attribute(model, "CROSSOVERITERLIMIT", parse(Int, CROSSOVER_ITERS))
        else
            set_attribute(model, "CROSSOVER", 0)
        end
        BAR_GAPSTOP === nothing || set_attribute(model, "BARGAPSTOP", BAR_GAPSTOP)
        BAR_PRIMALSTOP === nothing || set_attribute(model, "BARPRIMALSTOP", BAR_PRIMALSTOP)
        BAR_DUALSTOP === nothing || set_attribute(model, "BARDUALSTOP", BAR_DUALSTOP)
    end
end

"""
Run crossover from the current barrier solution, limited to NOA_CROSSOVER_ITERS
iterations, and return the basis it reaches (or `nothing`).
"""
function crossover_basis!(model)
    opt = unsafe_backend(model)
    x, dual = raw_solution(model)
    if SOLVER == "highs"
        CROSSOVER_ITERS == "" ||
            say("note: HiGHS cannot limit crossover iterations; running the full crossover")
        n, m = length(x), length(dual)
        cd, rv = zeros(n), zeros(m)
        c_call(HiGHS.Highs_getSolution, opt, x, cd, rv, dual)
        ret = c_call(HiGHS.Highs_crossover, opt, n, m, x, cd, dual)
        say("crossover (HiGHS): return code $ret")
    else
        L = xlib()
        lim = CROSSOVER_ITERS == "" ? 2147483645 : parse(Int, CROSSOVER_ITERS)
        MOI.set(opt, MOI.RawOptimizerAttribute("CROSSOVERITERLIMIT"), lim)
        # Only the basis is wanted: skip the simplex clean-up that normally follows
        # crossover (primal simplex runs later, per alternative).
        try_control!(opt, "ALGAFTERCROSSOVER", 0)
        # Crossover on the original problem. If Xpress presolves it, the problem is left
        # in presolved form (fewer columns), and the model changes that follow fail
        # ("Invalid column number passed to XPRSchgbounds"). The alternatives run without
        # presolve anyway (NOA_ALT_PRESOLVE), and prepare sets that value afterwards.
        try_control!(opt, "PRESOLVE", 0)
        st = Ref{Cint}(0)
        r1 = c_call(L.XPRSloadlpsol, opt, x, C_NULL, dual, C_NULL, st)
        r2 = c_call(L.XPRScrossoverlpsol, opt, st)
        say("crossover (Xpress, at most $lim iterations): load returned $r1, crossover " *
            "returned $r2, status $(st[]); presolve state $(presolve_state(opt))")
        MOI.set(opt, MOI.RawOptimizerAttribute("CROSSOVERITERLIMIT"), 2147483645)
        # The basis is always reported for the original problem, so read it first.
        basis = get_basis(model)
        # Then make sure the problem is back in its original form for later changes.
        rp = c_call(L.XPRSpostsolve, opt)
        say("postsolve returned $rp; presolve state $(presolve_state(opt))")
        return basis
    end
    return get_basis(model)
end

"Xpress's PRESOLVESTATE attribute, for the log (0 or 1 is the original problem)."
presolve_state(opt) =
    try
        MOI.get(opt, MOI.RawOptimizerAttribute("PRESOLVESTATE"))
    catch
        "unknown"
    end

iterations(model) =
    try
        Int(simplex_iterations(model))
    catch
        try
            Int(get_attribute(model, "SIMPLEXITER"))
        catch
            -1
        end
    end

"The size of a constraint's bound (right-hand side), at least 1."
function bound_scale(con)
    s = constraint_object(con).set
    b = s isa MOI.LessThan ? s.upper : s isa MOI.GreaterThan ? s.lower :
        s isa MOI.EqualTo ? s.value :
        s isa MOI.Interval ? maximum(filter(isfinite, [abs(s.lower), abs(s.upper)]); init = 0.0) : 0.0
    return max(1.0, isfinite(b) ? abs(b) : 1.0)
end

"""
The size of a constraint at the point `x`: the largest of 1, its bound, and its activity
(the sum of |coefficient x value| over its terms). An energy balance has a right-hand
side of 0 but terms of thousands of MW; it is measured against those terms.
"""
function row_scale(con, x)
    s = bound_scale(con)
    f = constraint_object(con).func
    if f isa AffExpr
        act = 0.0
        for (c, v) in linear_terms(f)
            act += abs(c * x[index(v).value])
        end
        s = max(s, act)
    end
    return s
end

"""
Largest constraint or bound violation of the full point `x`, relative to the size of each
constraint (`row_scale`), as solvers measure feasibility. Returns the violation and the
constraint where it occurs (or `nothing`).
"""
function max_violation(model, x)
    rep = primal_feasibility_report(v -> x[index(v).value], model; atol = 1e-9)
    worst, wcon = 0.0, nothing
    for (c, v) in rep
        r = v <= 1e-7 ? v : v / row_scale(c, x)   # scale >= 1: small ones need no scaling
        r > worst && ((worst, wcon) = (r, c))
    end
    return worst, wcon
end

"A short description of a constraint, for the log."
function describe(con)
    n = name(con)
    s = constraint_object(con).set
    return (isempty(n) ? "an unnamed constraint" : n) * " ($(nameof(typeof(s))))"
end

"""
The number and sum of primal infeasibilities of the solver's current point, as the solver
itself reports them, or `nothing` if it does not. Much cheaper than `max_violation` on a
large model.
"""
function solver_infeasibility(model)
    opt = unsafe_backend(model)
    try
        if SOLVER == "xpress"
            n = MOI.get(opt, MOI.RawOptimizerAttribute("PRIMALINFEAS"))
            s = MOI.get(opt, MOI.RawOptimizerAttribute("SUMPRIMALINF"))
            return (Int(n), Float64(s))
        else
            n, s = Ref{Cint}(-1), Ref{Cdouble}(NaN)
            HiGHS.Highs_getIntInfoValue(opt, "num_primal_infeasibilities", n)
            HiGHS.Highs_getDoubleInfoValue(opt, "sum_primal_infeasibilities", s)
            return n[] < 0 ? nothing : (Int(n[]), s[])
        end
    catch
        return nothing
    end
end

"""
Whether the point `x` counts as feasible, and the measure used (NOA_CHECK_FEAS): the
solver's sum of infeasibilities, or the largest relative violation of the full check.
"""
function check_point(st, x)
    x === nothing && return (false, Inf)
    CHECK_MODE == "off" && return (true, 0.0)
    if CHECK_MODE == "solver"
        r = solver_infeasibility(st.model)
        r === nothing || return (r[1] == 0, r[2])
    end
    v = first(max_violation(st.model, x))
    return (v <= st.tol, v)
end

"Read the solver's current point: through JuMP when it has one, else directly."
function read_point(st)
    if !FORCE_RAW && primal_status(st.model) == FEASIBLE_POINT
        return value.(st.allvars)
    end
    return try
        raw_point(st.model)
    catch err
        say("reading the point failed: " * first(sprint(showerror, err), 200))
        nothing
    end
end

# --- the cost optimum and the starting basis -----------------------------------------
mutable struct State
    model::Any
    vars::Vector{VariableRef}
    allvars::Vector{VariableRef}
    capidx::Vector{Int}
    ub::Vector{Float64}
    labels::Vector{String}
    x0::Vector{Float64}
    cost::Float64
    cost_expr::Any
    basis::Any
    tol::Float64
    fresh::Bool
    cold_pending::Bool
end

function prepare()
    say("building the case")
    t0 = time()
    model, units, labels, gw = load_case()
    n = length(units)
    ub = [has_upper_bound(units[i]) ? upper_bound(units[i]) * gw[i] : Inf for i = 1:n]
    if :Spores in METHODS && any(isinf, ub) && UB_FACTOR == ""
        error("SPORES needs an upper bound on every investment; $(count(isinf, ub)) of $n " *
              "have none. Set NOA_UB_FACTOR (e.g. 10): each gets that factor times its " *
              "capacity at the cost optimum.")
    end
    UB_FACTOR != "" && parse(Float64, UB_FACTOR) < 1 && error("NOA_UB_FACTOR must be at least 1")
    @variable(model, cap_gw[i=1:n] >= 0)
    for i = 1:n
        isinf(ub[i]) || set_upper_bound(cap_gw[i], ub[i])
    end
    @constraint(model, [i = 1:n], cap_gw[i] == gw[i] * units[i])
    vars = collect(cap_gw)
    allvars = all_variables(model)
    [index(v).value for v in allvars] == 1:length(allvars) ||
        error("variable indices are not 1..n, so solver columns cannot be matched to variables")
    capidx = [index(v).value for v in vars]
    cost_expr = objective_function(model)
    ncons = num_constraints(model; count_variable_in_set_constraints = false)
    build = time() - t0

    # 1. barrier (on an Xpress without XPRScrossoverlpsol, with the limited crossover in
    #    the same solve; the point read afterwards is then crossover's, not barrier's)
    combined = SOLVER == "xpress" && !xpress_crossover_lpsol()
    combined && say("note: this Xpress has no XPRScrossoverlpsol; barrier and the limited " *
                    "crossover run as one solve")
    use_barrier!(model; combined)
    set_time_limit_sec(model, BASE_TIME)
    say("$(length(allvars)) variables, $ncons constraints (built in $(round(build; digits = 1)) s); " *
        "barrier for the cost optimum, at most $BASE_TIME s")
    tb = @elapsed optimize!(model)
    status = termination_status(model)
    xm = primal_status(model) == FEASIBLE_POINT ? value.(allvars) : nothing
    xr = try
        raw_point(model)
    catch err
        say("reading the solution directly failed: " * first(sprint(showerror, err), 300))
        nothing
    end
    raw_diff = xm === nothing || xr === nothing ? NaN :
               maximum(abs.(xr .- xm)) / (1 + maximum(abs.(xm)))
    if raw_diff > 1e-6
        msg = "the solution read directly from $SOLVER does not match JuMP's (difference $raw_diff)"
        SOLVER == "highs" && !FORCE_RAW ? say("warning: $msg") : error(msg)
    end
    x = xm !== nothing ? xm : xr
    x === nothing && error("barrier ($status) gave no solution: raise NOA_BASE_TIME or loosen " *
                           "NOA_BAR_GAPSTOP / NOA_BAR_PRIMALSTOP so it finishes in time")
    cost = value(v -> x[index(v).value], cost_expr)
    x0 = x[capidx]
    tv = @elapsed ((base_viol, wcon) = CHECK_MODE == "off" ? (0.0, nothing) : max_violation(model, x))
    say(@sprintf("barrier: %s, cost %.8g, %.0f s; largest relative violation %.3g%s (checking all constraints took %.0f s)",
        status, cost, tb, base_viol, wcon === nothing ? "" : " in " * describe(wcon), tv))
    if base_viol > MAX_BASE_VIOL
        msg = @sprintf("the barrier point violates the constraints by %.3g (relative; NOA_MAX_BASE_VIOL = %g)",
            base_viol, MAX_BASE_VIOL)
        # Barrier's own convergence test decides; ours only catches a barrier that stopped
        # early (time limit, numerical trouble), whose cost cannot set the budget.
        status == OPTIMAL ? say("warning: $msg, although barrier reports OPTIMAL; continuing. " *
                                "Later points are accepted with the same accuracy.") :
        error("$msg: barrier did not converge (status $status), so its cost cannot set " *
              "the budget. Give barrier more time (NOA_BASE_TIME) or tighter tolerances " *
              "(NOA_BAR_PRIMALSTOP), and check the solver log.")
    end

    # 2. truncated crossover, for a basis only
    basis = nothing
    tc = @elapsed basis = try
        combined ? get_basis(model) : crossover_basis!(model)
    catch err
        say("crossover failed: " * first(sprint(showerror, err), 300))
        nothing
    end
    say(basis === nothing ? "no basis: every run starts primal simplex from a crash basis" :
        @sprintf("basis saved after %.1f s of crossover", tc))

    # NOA_UB_FACTOR bounds, set after the solve so the base point satisfies them (factor >= 1).
    if UB_FACTOR != ""
        f, top = parse(Float64, UB_FACTOR), maximum(x0)
        for i = 1:n
            isinf(ub[i]) || continue
            ub[i] = f * (x0[i] > 1e-9 ? x0[i] : top > 0 ? top : 1.0)
            set_upper_bound(vars[i], ub[i])
        end
    end
    tol = max(FEAS_TOL, FEAS_FACTOR * base_viol)
    @constraint(model, cost_expr <= cost * (1 + EPS * sign(cost)))   # NOA's budget
    use_primal_simplex!(model)
    if SOLVER == "xpress"
        # Presolve is off for the alternatives by default: a solve stopped at a limit must
        # leave the problem in its original form, so the point and the basis match it.
        set_attribute(model, "PRESOLVE", ALT_PRESOLVE)
        set_attribute(model, "KEEPBASIS", 1)
    end

    mkpath(OUT)
    f = joinpath(OUT, "base.csv")
    new = !isfile(f)
    open(f, "a") do io
        new && println(io, "solver,data,variables,constraints,build_time,barrier_time,barrier_status," *
                           "cost,barrier_violation,feasibility_tol,crossover_iters,crossover_time," *
                           "basis_saved,raw_reader_difference,crossover_in_barrier_solve,time")
        println(io, join([SOLVER, "\"$DATA\"", length(allvars), ncons, build, tb, status, cost,
            base_viol, tol, CROSSOVER_ITERS == "" ? "full" : CROSSOVER_ITERS, tc,
            basis !== nothing, raw_diff, combined, now()], ","))
    end
    return State(model, vars, allvars, capidx, ub, labels, x0, cost, cost_expr, basis, tol,
        true, false)
end

"Return to the starting basis before a run (or rebuild everything with NOA_RESTORE=rebuild)."
function start_run!(ref)
    st = ref[]
    if RESTORE == "rebuild" && !st.fresh
        say("rebuilding: barrier, crossover and basis again for the next run")
        ref[] = st = prepare()
    end
    loaded = false
    if st.basis !== nothing
        try
            load_basis!(st.model, st.basis)
            loaded = true
        catch err
            say("warning: reloading the basis failed, starting this run cold: " *
                first(sprint(showerror, err), 300))
        end
    end
    if !loaded
        cold_start!(st.model)
        st.cold_pending = true
    end
    st.fresh = false
    return st
end

"Optimize with a time limit; returns the wall time."
function timed_solve!(st, seconds)
    set_time_limit_sec(st.model, slice(seconds))
    t = @elapsed optimize!(st.model)
    if st.cold_pending
        after_cold!(st.model)
        st.cold_pending = false
    end
    return t
end

# --- solving one alternative ---------------------------------------------------------
"""
Solve the current objective in slices up to each checkpoint (cumulative seconds),
reading and checking the point after each. Returns one record per slice and the final
full point (or `nothing` if no feasible point was reached).
"""
function solve_alternative!(st, w, f_start, checkpoints)
    model = st.model
    recs = NamedTuple[]
    used, x, ok, optimal, viol = 0.0, nothing, false, false, Inf
    targets = [(c, "") for c in checkpoints]
    k = 0
    while k < length(targets)
        k += 1
        c, tag = targets[k]
        if !optimal && (c - used > 1e-9 || tag == "extra")
            t = timed_solve!(st, c - used)
            used += t
            optimal = termination_status(model) == OPTIMAL
            its = iterations(model)
            tc = @elapsed begin
                x = read_point(st)
                ok, viol = check_point(st, x)
            end
        else
            t, its, tc = 0.0, 0, 0.0   # already optimal, or past this checkpoint
        end
        f = ok ? dot(w, x[st.capidx]) : NaN
        ratio = ok ? value(v -> x[index(v).value], st.cost_expr) / st.cost : NaN
        push!(recs, (checkpoint = tag == "" ? c : -c, cumulative_time = used, solve_time = t,
            iterations = its, status = string(termination_status(model)), feasible = ok,
            max_violation = x === nothing ? NaN : viol, f_start = f_start, f = f,
            cost_ratio = ratio, check_time = tc))
        # No feasible point at the end: continue in further slices, at most MAX_EXTRA.
        if k == length(targets) && !ok && count(t -> t[2] == "extra", targets) < MAX_EXTRA
            push!(targets, (used + checkpoints[1], "extra"))
        end
    end
    return recs, ok ? x : nothing
end

const REC_COLS = "checkpoint,cumulative_time,solve_time,iterations,status,feasible,max_violation,f_start,f,cost_ratio,check_time"

function append_rows(file, prefix_header, prefix, recs)
    new = !isfile(file)
    open(file, "a") do io
        new && println(io, prefix_header * "," * REC_COLS)
        for r in recs
            println(io, prefix * "," * join(values(r), ","))
        end
    end
end

"Generate N_ALT alternatives from the starting basis, each solved up to `checkpoints`."
function run_mga!(ref, method, checkpoints, file, prefix_header, prefix, pointsname)
    st = start_run!(ref)
    points = [st.x0]
    for i = 1:N_ALT
        w = subproblem_weights(method, points, st.ub, i)
        @objective(st.model, Min, dot(w, st.vars))
        f_start = dot(w, points[i])
        recs, x = solve_alternative!(st, w, f_start, checkpoints)
        append_rows(file, prefix_header, "$prefix,$i", recs)
        fin = recs[end]
        say(@sprintf("%s alt %d: %.1f s, %s, objective %.6g -> %.6g%s", pointsname, i,
            fin.cumulative_time, fin.status, f_start, fin.f,
            x === nothing ? "; no feasible point, run stopped" : ""))
        x === nothing && break
        push!(points, x[st.capidx])
    end
    open(joinpath(OUT, "points", "$pointsname.csv"), "w") do io
        println(io, "decision,optimum," * join(["alt$i" for i = 1:(length(points)-1)], ","))
        for j in eachindex(st.labels)
            println(io, "\"$(st.labels[j])\"," * join([@sprintf("%.6f", p[j]) for p in points], ","))
        end
    end
end

# --- self-check ----------------------------------------------------------------------
"""
Two short primal simplex solves (NOA_SELFCHECK_ITERS iterations) from the starting basis.
Checks that the stopped point can be read (required), whether it is feasible (a basis
from a truncated crossover may not be yet), and that reloading the basis repeats the
solve exactly.
"""
function self_check!(ref)
    lines = String[]
    note(pass, text) = (l = (pass === nothing ? "INFO  " : pass ? "PASS  " : "FAIL  ") * text;
                        push!(lines, l); say("self-check: " * l))
    method = first(METHODS)
    res = NamedTuple[]
    st = ref[]
    for k = 1:(RESTORE == "rebuild" ? 1 : 2)
        st = start_run!(ref)
        w = subproblem_weights(method, [st.x0], st.ub, 1)
        @objective(st.model, Min, dot(w, st.vars))
        set_iteration_limit!(st.model, SELFCHECK_ITERS)
        t = timed_solve!(st, BASE_TIME)
        x = try
            raw_point(st.model)
        catch err
            note(false, "reading the point failed: " * first(sprint(showerror, err), 200))
            nothing
        end
        viol = x === nothing ? Inf : first(max_violation(st.model, x))
        push!(res, (status = termination_status(st.model), its = iterations(st.model), time = t,
            viol = viol, f = x === nothing ? NaN : dot(w, x[st.capidx]), f0 = dot(w, st.x0),
            sinf = solver_infeasibility(st.model)))
    end
    set_iteration_limit!(st.model, nothing)
    a = res[1]
    note(nothing, "$SELFCHECK_ITERS primal simplex iterations from " *
        (st.basis === nothing ? "a crash basis (no basis was saved)" : "the saved basis") *
        ": status $(a.status), $(round(a.time; digits = 2)) s")
    note(!isnan(a.f), "the stopped point can be read")
    feasible = a.viol <= st.tol
    isnan(a.f) || note(feasible, "the stopped point satisfies all constraints (largest relative " *
        "violation $(a.viol), tolerance $(st.tol))" * (feasible ? "" :
         "; the starting basis is not primal feasible yet, so primal simplex first restores " *
         "feasibility and the first checkpoints may have no point"))
    feasible && note(a.f <= a.f0 + 1e-9 * abs(a.f0), "objective $(a.f0) -> $(a.f)")
    if !isnan(a.f) && CHECK_MODE == "solver"
        if a.sinf === nothing
            note(false, "the solver does not report its infeasibilities; the alternatives use " *
                "the full check instead (slow on large models)")
        else
            note(feasible == (a.sinf[1] == 0), "the solver's own feasibility report agrees with " *
                "the full check ($(a.sinf[1]) infeasibilities, sum $(a.sinf[2]); full check: " *
                "largest relative violation $(a.viol))")
        end
    end
    if length(res) == 2
        b = res[2]
        if isnan(a.f) || isnan(b.f)
            note(nothing, "reloading the basis could not be compared: no point to compare " *
                "(iterations $(a.its) and $(b.its))")
        else
            note(isapprox(a.f, b.f; rtol = 1e-9, atol = 1e-9) && isapprox(a.viol, b.viol; rtol = 1e-6, atol = 1e-12),
                "reloading the basis repeats the solve (objective $(a.f) and $(b.f), " *
                "violation $(a.viol) and $(b.viol), iterations $(a.its) and $(b.its))")
        end
    end
    isnan(a.f) && note(nothing, "no point after $SELFCHECK_ITERS iterations: the solver has none " *
        "while it is still looking for a feasible basis; checkpoints before it finds one show no point")
    open(io -> foreach(l -> println(io, l), lines), joinpath(OUT, "selfcheck.txt"), "w")
    ref[].fresh = false
end

# --- summary -------------------------------------------------------------------------
function read_rows(file)
    isfile(file) || return Dict{String,String}[]
    lines = readlines(file)
    h = split(lines[1], ",")
    return [Dict(zip(h, split(l, ","))) for l in lines[2:end] if !isempty(l)]
end
fnum(r, k) = parse(Float64, r[k])

function read_points(file)
    rows = readlines(file)[2:end]
    return reduce(vcat, [parse.(Float64, split(r[(findlast('"', r)+2):end], ","))' for r in rows])
end

function summarize_server()
    io = open(joinpath(OUT, "report.md"), "w")
    println(io, "# Truncated primal simplex on $(basename(rstrip(DATA, ['/', '\\'])))\n")
    for b in read_rows(joinpath(OUT, "base.csv"))
        println(io, "Base ($(b["solver"])): $(b["variables"]) variables, $(b["constraints"]) constraints. ",
            "Barrier: $(b["barrier_status"]), cost $(b["cost"]), ",
            @sprintf("%.0f s", fnum(b, "barrier_time")), ", largest violation $(b["barrier_violation"]) ",
            "(points accepted up to $(b["feasibility_tol"])). Crossover: at most $(b["crossover_iters"]) ",
            "iterations, ", @sprintf("%.1f s", fnum(b, "crossover_time")), ", basis saved: $(b["basis_saved"]).\n")
    end
    sc = joinpath(OUT, "selfcheck.txt")
    isfile(sc) && println(io, "Self-check:\n\n```\n" * read(sc, String) * "```\n")

    traj = read_rows(joinpath(OUT, "trajectory.csv"))
    if !isempty(traj)
        println(io, "## Trajectory: progress within each alternative\n")
        println(io, "Progress at a checkpoint = (objective at the start - objective at the checkpoint) / ",
            "(objective at the start - objective at the last checkpoint). 1 means the last ",
            "checkpoint's point was already reached; - means no feasible point yet. The exact ",
            "optimum is unknown, so this is relative to the longest time given.\n")
        cps = sort(unique([fnum(r, "checkpoint") for r in traj if fnum(r, "checkpoint") > 0]))
        for m in unique([r["method"] for r in traj])
            println(io, "### $m\n")
            println(io, "| Alternative | " * join([@sprintf("%g s", c) for c in cps], " | ") *
                " | Improvement by the last checkpoint | Status at the end | Time used (s) |")
            println(io, "|---|" * repeat("---|", length(cps) + 3))
            prog = Dict(c => Float64[] for c in cps)
            for a in sort(unique([parse(Int, r["alt"]) for r in traj if r["method"] == m]))
                ra = [r for r in traj if r["method"] == m && parse(Int, r["alt"]) == a]
                rs = [r for r in ra if fnum(r, "checkpoint") > 0]
                fl = [r for r in rs if fnum(r, "checkpoint") == cps[end]]
                isempty(fl) && continue
                f0, fe = fnum(fl[1], "f_start"), fnum(fl[1], "f")
                room = f0 - fe
                cells = String[]
                for c in cps
                    rc = [r for r in rs if fnum(r, "checkpoint") == c]
                    p = isempty(rc) || isnan(room) || room <= 1e-12 * max(1, abs(f0)) ? NaN :
                        (f0 - fnum(rc[1], "f")) / room
                    isnan(p) || push!(prog[c], p)
                    push!(cells, isnan(p) ? "-" : @sprintf("%.2f", p))
                end
                @printf(io, "| %d | %s | %s | %s | %.0f |\n", a, join(cells, " | "),
                    isnan(room) ? "-" : @sprintf("%.3g%%", 100 * room / max(abs(f0), 1e-12)),
                    ra[end]["status"], fnum(ra[end], "cumulative_time"))
            end
            println(io, "| **mean** | " * join([isempty(prog[c]) ? "-" : @sprintf("%.2f", mean(prog[c])) for c in cps], " | ") * " | | | |\n")
        end
    end

    # Every complete set of alternatives: the trajectory run (each alternative solved up to
    # the last checkpoint) and each pipeline run (one limit per alternative).
    pipe = read_rows(joinpath(OUT, "pipeline.csv"))
    sets = Any[]
    for m in unique([r["method"] for r in traj])
        rs = [r for r in traj if r["method"] == m]
        push!(sets, (m, "trajectory", maximum(abs(fnum(r, "checkpoint")) for r in rs if fnum(r, "checkpoint") > 0),
            rs, joinpath(OUT, "points", "trajectory_$m.csv")))
    end
    for m in unique([r["method"] for r in pipe]),
        L in sort(unique([fnum(r, "limit") for r in pipe if r["method"] == m]))

        push!(sets, (m, "pipeline", L, [r for r in pipe if r["method"] == m && fnum(r, "limit") == L],
            joinpath(OUT, "points", "pipeline_$(m)_$(L).csv")))
    end
    sort!(sets; by = s -> (s[1], -s[3]))
    if !isempty(sets)
        println(io, "## Sets of alternatives: one time limit per alternative\n")
        println(io, "Each row is one complete set. The trajectory set is solved up to the last ",
            "checkpoint per alternative; pipeline sets use the limit shown. ",
            "Improvement = (objective at the start - objective found) / objective at the start, ",
            "mean over the alternatives. On budget = alternatives using the whole cost budget. ",
            "Extent = sum over decisions of the range (max - min) across the optimum and the ",
            "alternatives, in GW: how much of the space the set spans. Pairwise = distance between ",
            "alternatives, in GW.\n")
        println(io, "| Method | Run | Limit | Alternatives | Total time (s) | Stopped at the limit | Extra slices | Mean improvement | On budget | Distinct | Mean pairwise | Min pairwise | Extent |")
        println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        sumrows = String[]
        for (m, run, L, rs, pf) in sets
            alts = sort(unique([parse(Int, r["alt"]) for r in rs]))
            fin = [last([r for r in rs if parse(Int, r["alt"]) == a]) for a in alts]
            ok = [r for r in fin if r["feasible"] == "true"]
            tot = sum(fnum(r, "solve_time") for r in rs)
            stopped = count(r -> r["status"] != "OPTIMAL", fin)
            extra = count(r -> fnum(r, "checkpoint") < 0, rs)
            imp = isempty(ok) ? NaN :
                  mean([(fnum(r, "f_start") - fnum(r, "f")) / max(abs(fnum(r, "f_start")), 1e-12) for r in ok])
            onb = count(r -> fnum(r, "cost_ratio") >= 1 + EPS - 1e-6, ok)
            X = isfile(pf) ? read_points(pf) : zeros(0, 0)
            A = size(X, 2) > 1 ? X[:, 2:end] : zeros(0, 0)
            pair = [norm(A[:, a] - A[:, b]) for a in axes(A, 2) for b in axes(A, 2) if a < b]
            dist = size(X, 2) < 2 ? 0 : count(j -> all(norm(X[:, j] - X[:, k]) > 1e-3 for k = 1:(j-1)), 2:size(X, 2))
            ext = isempty(X) ? NaN : sum(maximum(X; dims = 2) - minimum(X; dims = 2))
            mp, mn = isempty(pair) ? (NaN, NaN) : (mean(pair), minimum(pair))
            @printf(io, "| %s | %s | %g s | %d | %.1f | %d | %d | %.3g%% | %d | %d | %.2f | %.2f | %.2f |\n",
                m, run, L, length(ok), tot, stopped, extra, 100 * imp, onb, dist, mp, mn, ext)
            push!(sumrows, join([m, run, L, length(ok), tot, stopped, extra, imp, onb, dist, mp, mn, ext], ","))
        end
        println(io)
        open(joinpath(OUT, "summary.csv"), "w") do s
            println(s, "method,run,limit,alternatives,total_time,stopped_at_limit,extra_slices,mean_improvement,on_budget,distinct,mean_pairwise_gw,min_pairwise_gw,extent_gw")
            foreach(l -> println(s, l), sumrows)
        end
    end
    close(io)
    say("report written to $(joinpath(OUT, "report.md"))")
end

# --- main ----------------------------------------------------------------------------
"""
Run the experiment with the settings read when this file was included. From the Julia
REPL: set the NOA_* variables in `ENV`, `include` this file, then call `main()`. The
settings are fixed at include time, so use a new Julia session for other settings.
"""
function main()
    if MODES != ["summary"]
        for f in ("trajectory.csv", "pipeline.csv", "base.csv", "selfcheck.txt")
            isfile(joinpath(OUT, f)) || continue
            OVERWRITE || error("$OUT already has results; set NOA_OVERWRITE=1 to replace them")
            rm(joinpath(OUT, f))
        end
        mkpath(joinpath(OUT, "points"))
        per_alt = ("trajectory" in MODES ? CHECKPOINTS[end] : 0) + ("pipeline" in MODES ? sum(LIMITS) : 0)
        say("data=$DATA solver=$SOLVER methods=$(join(METHODS, ",")) n_alt=$N_ALT " *
            "modes=$(join(MODES, ",")) crossover_iters=$(CROSSOVER_ITERS == "" ? "full" : CROSSOVER_ITERS) -> $OUT")
        say(@sprintf("alternative solves take at most about %.1f h (plus extra slices and feasibility checks), plus barrier and crossover",
            length(METHODS) * N_ALT * per_alt / 3600))
        ref = Ref(prepare())
        if SELFCHECK
            try
                self_check!(ref)
            catch err
                say("warning: the self-check failed, continuing with the experiment: " *
                    first(sprint(showerror, err), 500))
                set_iteration_limit!(ref[].model, nothing)
                ref[].fresh = false
            end
        end
        # All trajectories first (the main question), then the comparison sets, so that a
        # run stopped early still has the trajectories of both methods.
        runs = Any[]
        if "trajectory" in MODES
            for method in METHODS
                push!(runs, (method, CHECKPOINTS, joinpath(OUT, "trajectory.csv"), "method,alt",
                    "$method", "trajectory_$method"))
            end
        end
        if "pipeline" in MODES
            for method in METHODS, L in LIMITS
                push!(runs, (method, [L], joinpath(OUT, "pipeline.csv"), "method,limit,alt",
                    "$method,$L", "pipeline_$(method)_$L"))
            end
        end
        for r in runs
            # One failing run must not end the whole job: log it and go on with the next.
            try
                run_mga!(ref, r...)
            catch err
                say("$(r[end]): FAILED, continuing with the next run: " *
                    first(sprint(showerror, err), 500))
            end
        end
    end
    try
        summarize_server()
    catch err
        say("writing the report failed (the CSV files are complete): " *
            first(sprint(showerror, err), 500))
    end
end

# Run when started as a script (julia server.jl), not when included from the REPL.
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
