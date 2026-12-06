# Summarise compare_base.sh: one table comparing the base solve (default, barrier with
# crossover, barrier without crossover) combined with the alternative limits.
#
#   julia --project=experiments/truncated_simplex experiments/truncated_simplex/compare_base.jl <dir>
#
# <dir> holds rep01, rep02, ... each with one folder per base algorithm, each a run.jl
# output folder with summary.csv. Writes <dir>/base_comparison.csv and .md.
#
# Times are solver times. The total is the base solve plus all alternative solves; model
# building is left out (it is the same for every base). The reference for the speed-ups
# is `default/default`: the solver's default for the base and for every alternative,
# which is what NOA does without any of these settings.
using Printf, Statistics

const DIR = abspath(get(ARGS, 1, joinpath(@__DIR__, "results", "Norse_base")))

function read_csv(file)
    lines = readlines(file)
    header = split(lines[1], ",")
    return [Dict(zip(header, split(l, ","))) for l in lines[2:end] if !isempty(l)]
end
num(r, k) = (v = tryparse(Float64, get(r, k, "")); v === nothing ? NaN : v)

# 95% t quantiles for n - 1 degrees of freedom
const T95 = [12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14]
function mci(x)
    x = filter(!isnan, x)
    n = length(x)
    n == 0 && return (NaN, NaN, 0)
    n == 1 && return (x[1], NaN, 1)
    return (mean(x), T95[min(n - 1, end)] * std(x) / sqrt(n), n)
end
fmt(t, d = 2) = isnan(t[2]) ? @sprintf("%.*f", d, t[1]) : @sprintf("%.*f ± %.*f", d, t[1], d, t[2])

reps = filter(d -> isdir(joinpath(DIR, d)) && startswith(d, "rep"), readdir(DIR))
isempty(reps) && (reps = ["."])   # a single run without rep folders
rows = Dict{String,String}[]
for rep in reps, base in readdir(joinpath(DIR, rep))
    f = joinpath(DIR, rep, base, "summary.csv")
    isfile(f) || continue
    for r in read_csv(f)
        r["rep"] = rep
        r["base"] = base
        push!(rows, r)
    end
end
isempty(rows) && error("no summary.csv found under $DIR")

# Per repeat and method, the reference total time and diversity.
ref = Dict{Tuple{String,String},Dict{String,String}}()
for r in rows
    r["base"] == "default" && r["config"] == "default" && (ref[(r["rep"], r["method"])] = r)
end
for r in rows
    rr = get(ref, (r["rep"], r["method"]), nothing)
    r["speedup_total"] =
        rr === nothing ? "NaN" : string(num(rr, "total_solver_time") / num(r, "total_solver_time"))
    r["diversity_vs_ref"] =
        rr === nothing ? "NaN" : string(num(r, "mean_pairwise_gw") / num(rr, "mean_pairwise_gw"))
end

const BASE_ORDER = Dict("default" => 1, "ipm" => 2, "ipm_nox" => 3)
function cfg_key(c)
    c == "default" && return (0, 0.0, c)
    c == "primal" && return (1, 0.0, c)
    p = split(c, "_")
    return (startswith(c, "time") ? 2 : startswith(c, "reltime") ? 3 : 4,
        something(tryparse(Float64, p[end]), 0.0), c)
end
groups = unique([(r["method"], r["base"], r["config"]) for r in rows])
sort!(groups; by = g -> (g[1], get(BASE_ORDER, g[2], 9), cfg_key(g[3])))

cols = ["base_solve_time", "solver_time", "total_solver_time", "speedup_total",
    "mean_progress", "min_progress", "truncated", "fallbacks", "on_budget", "distinct",
    "mean_pairwise_gw", "diversity_vs_ref"]
out = []
for (m, b, c) in groups
    sel = [r for r in rows if r["method"] == m && r["base"] == b && r["config"] == c]
    push!(out, (m, b, c, Dict(k => mci([num(r, k) for r in sel]) for k in cols)))
end

open(joinpath(DIR, "base_comparison.csv"), "w") do io
    println(io, "method,base,config,n," * join(["$k,$(k)_ci95" for k in cols], ","))
    for (m, b, c, a) in out
        println(io, join([m, b, c, a[cols[1]][3]], ",") * "," *
                    join(["$(a[k][1]),$(a[k][2])" for k in cols], ","))
    end
end

const BASE_NAME = Dict("default" => "solver default", "ipm" => "barrier + crossover",
    "ipm_nox" => "barrier, no crossover")
open(joinpath(DIR, "base_comparison.md"), "w") do io
    println(io, "# Base solve and alternative limits\n")
    println(io, "Solver times in seconds, mean ± 95% interval over $(length(reps)) repeat(s). ",
        "Total = base solve + all alternatives. Speed-up and diversity are relative to ",
        "`default/default` (the solver's default everywhere). On budget = alternatives that ",
        "use the whole cost budget.\n")
    for m in unique(first.(out))
        println(io, "## $m\n")
        println(io, "| Base | Alternatives | Base solve | Alternatives | Total | Speed-up | Mean progress | Worst | Truncated | Fallbacks | On budget | Distinct | Diversity |")
        println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for (mm, b, c, a) in out
            mm == m || continue
            @printf(io, "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n",
                get(BASE_NAME, b, b), replace(c, "_" => " "),
                fmt(a["base_solve_time"]), fmt(a["solver_time"]), fmt(a["total_solver_time"]),
                fmt(a["speedup_total"]), fmt(a["mean_progress"], 3), fmt(a["min_progress"]),
                fmt(a["truncated"], 1), fmt(a["fallbacks"], 1), fmt(a["on_budget"], 1),
                fmt(a["distinct"], 1), fmt(a["diversity_vs_ref"]))
        end
        println(io)
    end
end
println(read(joinpath(DIR, "base_comparison.md"), String))
println("wrote ", joinpath(DIR, "base_comparison.csv"), " and base_comparison.md")
