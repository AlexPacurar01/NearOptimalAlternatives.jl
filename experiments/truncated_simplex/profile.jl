# ===========================================================================
# Convergence profile of single alternative solves: the direct test of the
# "fast start, long tail" idea behind truncated primal simplex.
#
# run.jl compares whole runs, in which every limited run follows its own path
# after the first alternative. This script instead fixes the path. It generates
# N_ALT alternatives exactly with primal simplex, then, for each alternative i,
#   1. returns the solver to alternative i's starting point, by solving the
#      previous subproblem (the cost minimisation for i = 1) to optimality;
#   2. solves subproblem i once without a limit, to count the iterations K and
#      time T a full solve needs from that point;
#   3. for every fraction q of FRACTIONS, returns to the start again and solves
#      subproblem i with an iteration limit of q * K, recording the progress
#      (share of the possible improvement achieved) and the solver time.
# A long tail shows up as progress near 1 at small q.
#
# Settings: as run.jl (NOA_DATA, NOA_METHODS, NOA_N_ALT, NOA_EPS, NOA_SOLVER, ...),
# plus NOA_PROFILE_OUT (default experiments/truncated_simplex/results/<data>_profile) and
# NOA_PROFILE_FRACTIONS (comma-separated iteration shares, default 0.02 to 0.95).
#
#   julia --project=experiments/truncated_simplex experiments/truncated_simplex/profile.jl
# ===========================================================================
include(joinpath(@__DIR__, "run.jl"))   # functions only; run.jl's main block does not run

const PROFILE_OUT = abspath(
    get(
        ENV,
        "NOA_PROFILE_OUT",
        joinpath(@__DIR__, "results", basename(rstrip(DATA, ['/', '\\'])) * "_profile"),
    ),
)
# Each fraction costs one limited solve plus one return to the start, per alternative, so
# on a large case use fewer, e.g. NOA_PROFILE_FRACTIONS=0.1,0.25,0.5,0.9.
const FRACTIONS = parse.(
    Float64,
    split(get(ENV, "NOA_PROFILE_FRACTIONS", "0.02,0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95"), ","),
)

"Solve to optimality with no iteration limit; error if that fails."
function solve_exact!(model)
    set_iteration_limit!(model, nothing)
    optimize!(model)
    is_solved_and_feasible(model) ||
        error("exact solve failed: $(termination_status(model))")
end

"Set the objective that leads to alternative i's starting point and solve it."
function go_to_start!(model, method, vars, points, ub, i, cost)
    if i == 1
        @objective(model, Min, cost)          # the cost-optimal point
    else
        w = subproblem_weights(method, points, ub, i - 1)
        @objective(model, Min, dot(w, vars))  # the previous alternative
    end
    solve_exact!(model)
    return norm(value.(vars) - points[i])     # how far from the intended start
end

function profile(method)
    say("$method: building and solving the case")
    model, units, labels, gw = load_case()
    vars, ub = add_capacity_variables!(model, units, gw, method)
    use_primal_simplex!(model)
    optimize!(model)
    x0 = value.(vars)
    res = generate_alternatives_optimization!(model, EPS, vars, N_ALT; modeling_method = method)
    points = [[x0]; [[s[v] for v in vars] for s in res.solutions]]
    cost = model.ext[:noa_original_objective]   # stored by NOA when it built the budget
    say("$method: $(N_ALT) exact alternatives generated; profiling each solve")

    rows = NamedTuple[]
    for i = 1:N_ALT
        w = subproblem_weights(method, points, ub, i)
        f_start = dot(w, points[i])
        # Full solve from the start: the reference iteration count, time and optimum.
        d_start = go_to_start!(model, method, vars, points, ub, i, cost)
        @objective(model, Min, dot(w, vars))
        solve_exact!(model)
        K = simplex_iterations(model)
        T = solve_time(model)
        f_star = objective_value(model)
        room = f_start - f_star
        push!(rows, (method = method, alt = i, q = 1.0, limit = K, iterations = K,
            solve_time = T, full_iterations = K, full_time = T, progress = 1.0,
            status = "OPTIMAL", start_error = d_start, room = room))
        for q in FRACTIONS
            limit = max(1, round(Int, q * K))
            d = go_to_start!(model, method, vars, points, ub, i, cost)
            @objective(model, Min, dot(w, vars))
            set_iteration_limit!(model, limit)
            optimize!(model)
            st = termination_status(model)
            feasible = primal_status(model) == FEASIBLE_POINT
            f = feasible ? objective_value(model) : NaN
            prog = room > 1e-9 * max(1.0, abs(f_start)) ? (f_start - f) / room : 1.0
            push!(rows, (method = method, alt = i, q = q, limit = limit,
                iterations = simplex_iterations(model), solve_time = solve_time(model),
                full_iterations = K, full_time = T, progress = prog, status = string(st),
                start_error = d, room = room))
        end
        say(@sprintf("%s alt %d: %d iterations, %.3fs exact; progress at 10%% / 25%% / 50%% of iterations: %s",
            method, i, K, T, join([@sprintf("%.2f", r.progress) for r in rows
                if r.alt == i && r.method == method && r.q in (0.1, 0.25, 0.5)], " / ")))
    end
    return rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    mkpath(PROFILE_OUT)
    say("profile: data=$DATA methods=$(join(METHODS, ",")) n_alt=$N_ALT -> $PROFILE_OUT")
    rows = reduce(vcat, [profile(m) for m in METHODS])
    open(joinpath(PROFILE_OUT, "profile.csv"), "w") do io
        cols = keys(first(rows))
        println(io, join(cols, ","))
        for r in rows
            println(io, join([getfield(r, c) for c in cols], ","))
        end
    end
    say("wrote $(joinpath(PROFILE_OUT, "profile.csv"))")
end
