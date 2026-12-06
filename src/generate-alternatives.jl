export generate_alternatives_optimization!, generate_alternatives_metaheuristics

"""
    _alt_solve_diagnostics(model) -> NamedTuple

Read-only per-solve diagnostics (solve time, simplex/barrier iteration counts,
termination status) for the structured `"alternative_solved"` log record emitted
by `generate_alternatives_optimization!`. Pure introspection - does not call
`optimize!` or touch model/solver state. Each getter is individually guarded
since not every solver/status exposes every attribute (e.g. an LP solved by an
interior-point method with no crossover reports simplex_iterations = 0, not an
error, but some solvers do not implement the iteration-count attributes at all).
"""
function _alt_solve_diagnostics(model::JuMP.Model)
    solve_time = try
        JuMP.solve_time(model)
    catch
        NaN
    end
    simplex_it = try
        simplex_iterations(model)
    catch
        missing
    end
    barrier_it = try
        barrier_iterations(model)
    catch
        missing
    end
    return (
        solve_time = solve_time,
        simplex_iterations = simplex_it,
        barrier_iterations = barrier_it,
        status = string(termination_status(model)),
    )
end

"""
results = generate_alternatives_optimization!(
  model::JuMP.Model,
  optimality_gap::Float64,
  variables::AbstractArray{T,N},
  n_alternatives::Int64;
  modeling_method::Symbol = :Max_Distance,
  metric::Distances.SemiMetric = SqEuclidean(),
  fixed_variables::Vector{VariableRef} = VariableRef[],
  reconfigure_solver!::Union{Nothing,Function} = nothing,
  time_limit_per_alternative::Union{Nothing,Real} = nothing,
  accept_truncated::Bool = time_limit_per_alternative !== nothing,
) where {T<:Union{VariableRef,AffExpr},N}
Generate `n_alternatives` solutions to `model` which are as distant from the optimum and each other, but with a maximum `optimality_gap`, using optimization.

# Arguments
- `model::JuMP.Model`: a solved JuMP model for which alternatives are generated.
- `optimality_gap::Float64`: the maximum percentage deviation (>=0) an alternative may have compared to the optimal solution.
-  variables::AbstractArray{T,N}: the variables of `model` for which are considered when generating alternatives.
- `n_alternatives`: the number of alternative solutions sought.
- `modeling_method::Symbol = :Max_Distance`: the method used to model the problem for generating alternatives.
- `metric::Distances.Metric=SqEuclidean()`: the metric used to maximise the difference between alternatives and the optimal solution.
- `fixed_variables::Vector{VariableRef}=[]`: a subset of all variables of `model` that are not allowed to be changed when seeking for alternatives.
- `reconfigure_solver!::Union{Nothing,Function}=nothing`: an optional `model -> nothing`
  callback invoked once, after alternative #1 is found and before alternative #2 is
  sought. Use it to switch the attached solver's algorithm (e.g. from barrier to
  primal simplex) so that alternatives #2.. are warm-started from alternative #1's
  basis instead of solved cold each time - the feasible region is fixed from here on
  (only the objective changes between iterations), which is the favourable case for a
  primal-simplex warm start. The callback should only set solver attributes (e.g.
  `model -> set_optimizer_attribute(model, "Method", 0)` for Gurobi); this function
  handles the mandatory re-solve that JuMP requires after any attribute change.
  Ignored when `n_alternatives == 1` (no further solves would use it).
- `time_limit_per_alternative::Union{Nothing,Real}=nothing`: an optional time limit in
  seconds for each alternative's solve, set through JuMP's `set_time_limit_sec`. When a
  solve hits the limit, the point the solver has reached is kept as the alternative, and
  the next alternative starts from it. See "Truncated solves" below.
- `accept_truncated::Bool`: keep a point from a solve that stopped early on any limit,
  provided the solver reports it as primal feasible. Defaults to `true` when
  `time_limit_per_alternative` is set and to `false` otherwise. Set it to `true` without
  a time limit to use a solver-specific limit instead, such as an iteration limit set on
  the solver before calling this function.

# Truncated solves

Each alternative is a linear program whose feasible region never changes; only the
objective does. A primal simplex solve warm-started from the previous alternative's basis
stays primal feasible throughout, so stopping it early still gives a point within the
optimality gap. It is just less diverse than the subproblem's optimum. When a simplex
method improves the objective quickly but needs a long tail to prove optimality, a limit
per alternative can save much of the time while losing little of the diversity.

This only helps with a primal simplex method. A dual simplex or interior-point solve
stopped early has no primal feasible point. In that case, and when a timed-out solve made
no simplex iterations at all, the time limit is lifted and the solve is finished
normally, warm-started from where it stopped. A primal simplex solve can also stop
without a feasible point, when the solver lost feasibility to numerical trouble. When
that happens at a solver-specific limit, the solve is re-run with the same limit until it
returns a feasible point. Each alternative's `tags` entry records
what happened (see [`AlternativeSolutions`](@ref)).

The model's original time limit is restored before returning. Changing a solver
attribute discards JuMP's cached results, so query the returned `AlternativeSolutions`,
not the model, afterwards.
"""
function generate_alternatives_optimization!(
    model::JuMP.Model,
    optimality_gap::Float64,
    variables::AbstractArray{T,N},
    n_alternatives::Int64;
    weights = zeros(length(variables)),
    modeling_method::Symbol = :Max_Distance,
    metric::Distances.SemiMetric = SqEuclidean(),
    fixed_variables::Vector{VariableRef} = VariableRef[],
    reconfigure_solver!::Union{Nothing,Function} = nothing,
    time_limit_per_alternative::Union{Nothing,Real} = nothing,
    accept_truncated::Bool = time_limit_per_alternative !== nothing,
) where {T<:Union{VariableRef,AffExpr},N}
    if !is_solved_and_feasible(model)
        throw(ArgumentError("JuMP model has not been solved."))
    elseif time_limit_per_alternative !== nothing && !(time_limit_per_alternative > 0)
        throw(
            ArgumentError(
                "time_limit_per_alternative (= $time_limit_per_alternative) should be positive.",
            ),
        )
    elseif optimality_gap < 0
        throw(ArgumentError("Optimality gap (= $optimality_gap) should be at least 0."))
    elseif n_alternatives < 1
        throw(
            ArgumentError(
                "Number of alternatives (= $n_alternatives) should be at least 1.",
            ),
        )
    end

    result = AlternativeSolutions([], []) # Initialize the result container for storing alternative solutions.


    @info "Creating model for generating alternatives."
    create_alternative_generating_problem!(
        model,
        optimality_gap,
        fixed_variables,
        variables;
        weights = weights,
        modeling_method = modeling_method,
        metric = metric,
    )
    # Read the model's own time limit now, while the model still holds valid results:
    # setting a limit below discards them, so it can only be restored at the very end.
    original_time_limit =
        time_limit_per_alternative === nothing ? nothing : time_limit_sec(model)
    limits = (
        time_limit = time_limit_per_alternative,
        original_time_limit = original_time_limit,
        accept_truncated = accept_truncated,
    )

    @info "Solving model."
    run = _solve_alternative!(model, limits)
    @info "Solution #1/$n_alternatives found." solution_summary(model)
    _record_alternative!(result, model, 1, run, accept_truncated)

    if reconfigure_solver! !== nothing && n_alternatives > 1
        @info "Reconfiguring solver algorithm for the remaining alternatives."
        reconfigure_solver!(model)
        # Changing a solver attribute invalidates JuMP's cached solve state, so
        # the model must be re-solved before update_objective_function! can read
        # the current solution values below. The feasible region and objective
        # are UNCHANGED at this point, so a warm solver re-confirms the same
        # optimum in a handful of pivots at most, regardless of problem size.
        # After a truncated first alternative this solve continues the search,
        # within the same time limit, so it goes through the same helper.
        _solve_alternative!(model, limits)
    end

    # If n_solutions > 1, we repeat the solving process to generate multiple solutions.
    for i = 2:n_alternatives
        @info "Reconfiguring model for generating alternatives."
        update_objective_function!(
            model,
            variables;
            weights = weights,
            modeling_method = modeling_method,
        )
        @info "Solving model."
        run = _solve_alternative!(model, limits)
        @info "Solution #$i/$n_alternatives found." solution_summary(model)
        _record_alternative!(result, model, i, run, accept_truncated)
    end

    # Give the model back with the time limit it had. This discards JuMP's cached
    # results (see the docstring), which is why it happens only after the last read.
    if time_limit_per_alternative !== nothing
        set_time_limit_sec(model, original_time_limit)
    end

    return result
end

"Most re-runs of a solve stopped at a solver-specific limit without a feasible point."
const MAX_LIMIT_RERUNS = 10

"""
    _solve_alternative!(model, limits) -> NamedTuple

Solve the current alternative-generating problem, optionally within a time limit, and
report what happened.

`limits` holds `time_limit` (seconds, or `nothing`), the model's `original_time_limit`
and `accept_truncated`. The outcome is one of:

- solved to optimality, as without a limit;
- truncated: stopped by a limit with a primal feasible point, which is kept;
- fallback: stopped by the time limit without a usable point, after which the limit is
  lifted and the solve is finished, warm-started from where it stopped. When the limit is
  one the package did not set (such as a solver iteration limit, with `accept_truncated`),
  the solve is instead re-run with the same limit, continuing from where it stopped, until
  it returns a feasible point, at most `MAX_LIMIT_RERUNS` times.

A timed-out solve is unusable when the solver has no primal feasible point (a dual
simplex or barrier run) or when it made no simplex iterations. The second case happens
when setting up the solve takes longer than the limit: the solver then returns the
previous alternative's point, and keeping it would duplicate that alternative.

The returned `solve_time` and `simplex_iterations` add up both solves of a fallback.
"""
function _solve_alternative!(model::JuMP.Model, limits)
    if limits.time_limit !== nothing
        set_time_limit_sec(model, limits.time_limit)
    end
    JuMP.optimize!(model)
    d = _alt_solve_diagnostics(model)
    truncated = !is_solved_and_feasible(model) && primal_status(model) == FEASIBLE_POINT
    no_progress = d.simplex_iterations isa Integer && d.simplex_iterations == 0
    solve_time, iterations = d.solve_time, d.simplex_iterations

    fallback = false
    timed_out = termination_status(model) == TIME_LIMIT
    if limits.time_limit !== nothing && timed_out && (!truncated || no_progress)
        # No usable point within the limit: lift it and finish the solve. The solver
        # keeps its basis, so this continues from where the timed-out solve stopped.
        @info "Time limit reached without a usable point; finishing the solve without it."
        set_time_limit_sec(model, limits.original_time_limit)
        JuMP.optimize!(model)
        d = _alt_solve_diagnostics(model)
        fallback = true
        truncated = !is_solved_and_feasible(model) && primal_status(model) == FEASIBLE_POINT
        solve_time += d.solve_time
        iterations =
            iterations isa Integer && d.simplex_iterations isa Integer ?
            iterations + d.simplex_iterations : missing
        # The limit is not put back here: that would discard the results before the
        # caller reads them. The next call sets it again before its own solve.
    elseif limits.accept_truncated &&
           !truncated &&
           termination_status(model) in (ITERATION_LIMIT, TIME_LIMIT, OTHER_LIMIT)
        # Stopped by a limit the package cannot lift (set on the solver by the user, such
        # as an iteration limit) without a primal feasible point. Primal simplex should
        # stay feasible, but a solver can lose feasibility to numerical trouble and must
        # then regain it. Re-running continues from the stored basis with the same limit,
        # so each run makes further progress; stop at the first usable point.
        for _ = 1:MAX_LIMIT_RERUNS
            @info "Stopped at a limit without a feasible point; continuing the solve."
            JuMP.optimize!(model)
            d = _alt_solve_diagnostics(model)
            fallback = true
            solve_time += d.solve_time
            iterations =
                iterations isa Integer && d.simplex_iterations isa Integer ?
                iterations + d.simplex_iterations : missing
            truncated =
                !is_solved_and_feasible(model) && primal_status(model) == FEASIBLE_POINT
            (truncated || is_solved_and_feasible(model)) && break
        end
    end
    return (
        status = d.status,
        truncated = truncated,
        fallback = fallback,
        solve_time = solve_time,
        simplex_iterations = iterations,
        barrier_iterations = d.barrier_iterations,
    )
end

"""
    _record_alternative!(result, model, index, run, accept_truncated)

Store the model's current point as alternative `index` and add its `tags` entry, which
records how the solve ended (see [`AlternativeSolutions`](@ref)).
"""
function _record_alternative!(
    result,
    model::JuMP.Model,
    index::Int,
    run,
    accept_truncated::Bool,
)
    update_solutions!(result, model; allow_truncated = accept_truncated)
    push!(
        result.tags,
        (
            index = index,
            status = run.status,
            truncated = run.truncated,
            fallback = run.fallback,
            solve_time = run.solve_time,
            simplex_iterations = run.simplex_iterations,
            diversity_objective = objective_value(model),
        ),
    )
    @info "alternative_solved" index solve_time = run.solve_time simplex_iterations =
        run.simplex_iterations barrier_iterations = run.barrier_iterations status =
        run.status truncated = run.truncated fallback = run.fallback
end

"""
    result = generate_alternatives_metaheuristics(
      model::JuMP.Model,
      optimality_gap::Float64,
      n_alternatives::Int64,
      metaheuristic_algorithm::Metaheuristics.Algorithm;
      metric::Distances.Metric = SqEuclidean(),
      selected_variables::Vector{VariableRef} = []
    )

Generate `n_alternatives` solutions to `model` which are as distant from the optimum and each other, but with a maximum `optimality_gap`, using a metaheuristic algorithm.

# Arguments
- `model::JuMP.Model`: a solved JuMP model for which alternatives are generated.
- `optimality_gap::Float64`: the maximum percentage deviation (>=0) an alternative may have compared to the optimal solution.
- `n_alternatives`: the number of alternative solutions sought.
- `metaheuristic_algorithm::Metaheuristics.Algorithm`: algorithm used to search for alternative solutions.
- `metric::Distances.Metric=SqEuclidean()`: the metric used to maximise the difference between alternatives and the optimal solution.
- `fixed_variables::Vector{VariableRef}=[]`: a subset of all variables of `model` that are not allowed to be changed when seeking for alternatives.
"""
function generate_alternatives_metaheuristics(
    model::JuMP.Model,
    optimality_gap::Float64,
    n_alternatives::Int64,
    metaheuristic_algorithm::Metaheuristics.Algorithm;
    metric::Distances.SemiMetric = SqEuclidean(),
    fixed_variables::Vector{VariableRef} = VariableRef[],
)
    if !is_solved_and_feasible(model)
        throw(ArgumentError("JuMP model has not been solved."))
    elseif optimality_gap < 0
        throw(ArgumentError("Optimality gap (= $optimality_gap) should be at least 0."))
    elseif n_alternatives < 1
        throw(
            ArgumentError(
                "Number of alternatives (= $n_alternatives) should be at least 1.",
            ),
        )
    end

    result = AlternativeSolutions([], [])

    @info "Setting up NearOptimalAlternatives problem and solver."
    # Obtain the solution values for all variables, separated in fixed and non-fixed variables.
    initial_solution = OrderedDict{VariableRef,Float64}()
    fixed_variable_solutions = Dict{MOI.VariableIndex,Float64}()
    for v in all_variables(model)
        if v in fixed_variables
            fixed_variable_solutions[v.index] = value(v)
        else
            initial_solution[v] = value(v)
        end
    end

    problem = create_alternative_generating_problem(
        model,
        metaheuristic_algorithm,
        initial_solution,
        optimality_gap,
        metric,
        fixed_variable_solutions,
    )
    @info "Solving NearOptimalAlternatives problem."
    state = run_alternative_generating_problem!(problem)
    @info "Solution #1/$n_alternatives found." state minimizer(state)


    # Update the solutions based on whether PSOGA is used or not.
    if typeof(metaheuristic_algorithm) ==
       Metaheuristics.Algorithm{NearOptimalAlternatives.PSOGA}
        update_solutions!(
            result,
            state,
            metaheuristic_algorithm.parameters.subBest,
            initial_solution,
            fixed_variable_solutions,
            model,
        )
    else
        update_solutions!(result, state, initial_solution, fixed_variable_solutions, model)
    end

    # Only run iteratively if PSOGA is not used.
    if typeof(metaheuristic_algorithm) !=
       Metaheuristics.Algorithm{NearOptimalAlternatives.PSOGA}
        for i = 2:n_alternatives
            @info "Reconfiguring NearOptimalAlternatives problem with new solution."
            add_solution!(problem, state, metric)
            @info "Solving NearOptimalAlternatives problem."
            state = run_alternative_generating_problem!(problem)
            @info "Solution #$i/$n_alternatives found." state minimizer(state)
            update_solutions!(
                result,
                state,
                initial_solution,
                fixed_variable_solutions,
                model,
            )
        end
    end

    return result
end
