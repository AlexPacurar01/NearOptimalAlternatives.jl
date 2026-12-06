# Tests for stopping alternative solves early (`time_limit_per_alternative` and
# `accept_truncated` in `generate_alternatives_optimization!`). HiGHS is used because the
# behaviour depends on a real simplex solver: a primal simplex solve stopped at a limit
# must return a feasible point, and the next solve must start from it.

"""
A small covering LP built without random numbers, so every run gives the same pivots.
It is solved to optimality and then switched to primal simplex, the method this feature
is meant for; the second solve only re-confirms the optimum from the stored basis.
"""
function truncation_test_lp()
    model = JuMP.Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, 0 ≤ x[1:60] ≤ 10)
    for i = 1:30
        @constraint(
            model,
            sum(((i * 7 + j * 13) % 17) / 17 * x[j] for j = 1:60) ≥ 20 + i % 5
        )
    end
    @objective(model, Min, sum((1 + (j * 31) % 11) * x[j] for j = 1:60))
    JuMP.optimize!(model)
    set_attribute(model, "simplex_strategy", 4)   # HiGHS: primal simplex
    JuMP.optimize!(model)
    return model, x
end

@testset "Solves stopped at an iteration limit keep their feasible point." begin
    model, x = truncation_test_lp()
    optimum = objective_value(model)
    exact = NearOptimalAlternatives.generate_alternatives_optimization!(
        model,
        0.1,
        x,
        3;
        modeling_method = :Spores,
    )
    @test all(t -> t.status == "OPTIMAL" && !t.truncated && !t.fallback, exact.tags)

    model, x = truncation_test_lp()
    # A solver-specific limit set by the user; the package only has to accept its result.
    set_attribute(model, "simplex_iteration_limit", 3)
    JuMP.optimize!(model)   # setting an attribute discards results; re-confirm the optimum
    truncated = NearOptimalAlternatives.generate_alternatives_optimization!(
        model,
        0.1,
        x,
        3;
        modeling_method = :Spores,
        accept_truncated = true,
    )
    @test length(truncated.solutions) == 3
    @test [t.index for t in truncated.tags] == 1:3
    @test all(t -> t.status == "ITERATION_LIMIT" && t.truncated, truncated.tags)
    @test all(t -> t.simplex_iterations ≤ 3, truncated.tags)
    # Stopped early, the points are still within the near-optimality budget...
    @test all(c -> c ≤ 1.1 * optimum + 1e-6, truncated.objective_values)
    # ...and the first one is no better than the exact optimum of the same subproblem
    # (both runs start the first alternative from the same point and objective).
    @test truncated.tags[1].diversity_objective ≥ exact.tags[1].diversity_objective - 1e-9
    @test truncated.tags[1].diversity_objective > exact.tags[1].diversity_objective + 1e-6
end

@testset "Without accept_truncated, a solve stopped at a limit is an error." begin
    model, x = truncation_test_lp()
    set_attribute(model, "simplex_iteration_limit", 3)
    JuMP.optimize!(model)
    @test_throws ErrorException NearOptimalAlternatives.generate_alternatives_optimization!(
        model,
        0.1,
        x,
        2;
        modeling_method = :Spores,
    )
end

@testset "A time limit reached without progress falls back to a full solve." begin
    model, x = truncation_test_lp()
    exact = NearOptimalAlternatives.generate_alternatives_optimization!(
        model,
        0.1,
        x,
        3;
        modeling_method = :Spores,
    )

    model, x = truncation_test_lp()
    set_time_limit_sec(model, 100.0)
    JuMP.optimize!(model)
    # Far shorter than setting up a solve, so HiGHS stops before its first iteration.
    # Keeping that point would repeat the previous alternative, so each solve must be
    # finished without the limit, giving the same alternatives as the exact run.
    result = NearOptimalAlternatives.generate_alternatives_optimization!(
        model,
        0.1,
        x,
        3;
        modeling_method = :Spores,
        time_limit_per_alternative = 1e-7,
    )
    @test all(t -> t.fallback && !t.truncated && t.status == "OPTIMAL", result.tags)
    @test [t.diversity_objective for t in result.tags] ≈ [t.diversity_objective for t in exact.tags]
    # The model's own time limit is given back.
    @test time_limit_sec(model) == 100.0
end

@testset "The time limit must be positive." begin
    model, x = truncation_test_lp()
    @test_throws ArgumentError NearOptimalAlternatives.generate_alternatives_optimization!(
        model,
        0.1,
        x,
        2;
        modeling_method = :Spores,
        time_limit_per_alternative = 0.0,
    )
end
