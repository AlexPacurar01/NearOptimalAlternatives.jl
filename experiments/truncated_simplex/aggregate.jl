# ===========================================================================
# Aggregate repeated sweeps (run.jl, one NOA_OUT per repeat) and the convergence
# profile (profile.jl) into tables and figures for the report.
#
#   julia --project=paper experiments/truncated_simplex/aggregate.jl [repeats dir] [profile dir]
#
# Defaults: results/Norse_repeats and results/Norse_profile. Writes aggregate.csv,
# per_alternative.csv, profile_summary.csv and fig_*.png/.pdf into the repeats dir.
# Uses the paper environment, which has Plots.
# ===========================================================================
using Plots, Printf, Statistics

const REP = abspath(get(ARGS, 1, joinpath(@__DIR__, "results", "Norse_repeats")))
const PROF = abspath(get(ARGS, 2, joinpath(@__DIR__, "results", "Norse_profile")))

function read_csv(file)
    lines = readlines(file)
    header = split(lines[1], ",")
    return [Dict(zip(header, split(l, ","))) for l in lines[2:end] if !isempty(l)]
end
num(r, k) = parse(Float64, r[k])

# Two-sided 95% t quantiles by degrees of freedom; 1.96 beyond the table.
const T95 = Dict(1 => 12.71, 2 => 4.30, 3 => 3.18, 4 => 2.78, 5 => 2.57, 6 => 2.45,
    7 => 2.36, 8 => 2.31, 9 => 2.26, 10 => 2.23, 11 => 2.20, 12 => 2.18, 13 => 2.16,
    14 => 2.14, 15 => 2.13, 19 => 2.09, 24 => 2.06, 29 => 2.05)
t95(df) = get(T95, df, df < 30 ? T95[maximum(k for k in keys(T95) if k <= df)] : 1.96)
"Mean and half-width of the 95% confidence interval."
function mci(x)
    x = filter(isfinite, x)
    n = length(x)
    n == 0 && return (NaN, NaN, 0)
    n == 1 && return (x[1], NaN, 1)
    return (mean(x), t95(n - 1) * std(x) / sqrt(n), n)
end

# --- repeats -------------------------------------------------------------------
reps = sort(filter(d -> isfile(joinpath(REP, d, "summary.csv")), readdir(REP)))
isempty(reps) && error("no repeats with summary.csv in $REP")
println("repeats: ", length(reps))
rows = [merge(r, Dict("rep" => rep)) for rep in reps for r in read_csv(joinpath(REP, rep, "summary.csv"))]
for r in rows   # per-repeat derived numbers
    r["time_share"] = string(1 / num(r, "speedup_vs_primal"))
    r["efficiency"] = string(num(r, "mean_progress") * num(r, "speedup_vs_primal"))
    r["fraction"] = r["config"] in ("default", "primal") ? "NaN" : split(r["config"], "_")[2]
end

configs = unique([(r["method"], r["config"]) for r in rows])
agg = Dict{Tuple{String,String},Dict{String,Any}}()
for (m, c) in configs
    sel = [r for r in rows if r["method"] == m && r["config"] == c]
    a = Dict{String,Any}("method" => m, "config" => c, "kind" => sel[1]["kind"],
        "fraction" => parse(Float64, sel[1]["fraction"]), "n" => length(sel))
    for k in ("solver_time", "speedup_vs_primal", "speedup_vs_default", "time_share",
        "mean_progress", "min_progress", "efficiency", "diversity_vs_primal",
        "mean_pairwise_gw", "truncated", "fallbacks", "distinct")
        a[k] = mci([num(r, k) for r in sel])
    end
    a["limit"] = mci([tryparse(Float64, r["limit"]) === nothing ? NaN : num(r, "limit") for r in sel])
    agg[(m, c)] = a
end
order(m) = sort([a for a in values(agg) if a["method"] == m];
    by = a -> (a["config"] == "default" ? -2 : a["config"] == "primal" ? -1 : a["fraction"], a["kind"]))

open(joinpath(REP, "aggregate.csv"), "w") do io
    ks = ["solver_time", "speedup_vs_primal", "speedup_vs_default", "time_share", "mean_progress",
        "min_progress", "efficiency", "diversity_vs_primal", "mean_pairwise_gw", "truncated",
        "fallbacks", "distinct", "limit"]
    println(io, "method,config,kind,fraction,n," * join([k * "," * k * "_ci95" for k in ks], ","))
    for m in ("Spores", "HSJ"), a in order(m)
        println(io, join([a["method"], a["config"], a["kind"], a["fraction"], a["n"],
            [string(a[k][1], ",", a[k][2]) for k in ks]...], ","))
    end
end

# --- per alternative: exact primal cost by index, and truncation by index -------
peralt = Dict{Tuple{String,String,Int},Vector{NTuple{3,Float64}}}()
for rep in reps, m in ("Spores", "HSJ"), c in readdir(joinpath(REP, rep, m))
    f = joinpath(REP, rep, m, c, "alternatives.csv")
    isfile(f) || continue
    for r in read_csv(f)
        push!(get!(peralt, (m, c, parse(Int, r["index"])), NTuple{3,Float64}[]),
            (num(r, "solve_time"), num(r, "simplex_iterations"), num(r, "progress")))
    end
end
open(joinpath(REP, "per_alternative.csv"), "w") do io
    println(io, "method,config,index,solve_time,solve_time_ci95,iterations,iterations_ci95,progress,progress_ci95")
    for k in sort(collect(keys(peralt)))
        v = peralt[k]
        t, i, p = mci(first.(v)), mci(getindex.(v, 2)), mci(last.(v))
        println(io, join([k..., t[1], t[2], i[1], i[2], p[1], p[2]], ","))
    end
end

# --- figures -------------------------------------------------------------------
const COLOR = Dict("Spores" => "#2a78d6", "HSJ" => "#eb6834")   # palette slots 1, 2
const SHAPE = Dict("time" => :circle, "iter" => :utriangle)
const NAME = Dict("Spores" => "SPORES", "HSJ" => "HSJ")
const KIND = Dict("time" => "time limit", "iter" => "iteration limit")
ink, muted, surface = "#2b2b2a", "#8a8984", "#fcfcfb"
base = (framestyle = :axes, grid = :y, gridalpha = 0.25, foreground_color_axis = muted,
    tickfontcolor = ink, guidefontcolor = ink, titlefontcolor = ink, background_color = surface,
    fontfamily = "Helvetica", titlefontsize = 11, guidefontsize = 9, tickfontsize = 8,
    legendfontsize = 8, titlelocation = :left, margin = 5Plots.mm)
mstyle(m, k) = (color = COLOR[m], markershape = SHAPE[k], markersize = 5,
    markerstrokecolor = surface, markerstrokewidth = 1.2, linecolor = COLOR[m])
limited(m, k) = [a for a in order(m) if a["kind"] == k]
save(fig, name) = (savefig(fig, joinpath(REP, name * ".png")); savefig(fig, joinpath(REP, name * ".pdf")))

# Figure 1: trade-off, mean progress and diversity against the share of exact time.
p1 = plot(; base..., xlims = (0, 1.05), ylims = (0, 1.05), legend = false,
    title = "Precision per alternative", xlabel = "Solver time, share of exact primal simplex",
    ylabel = "Mean progress (1 = exact)")
plot!(p1, [0, 1], [0, 1]; color = muted, linestyle = :dash, linewidth = 1.5)
p2 = plot(; base..., xlims = (0, 1.05), legend = :outerright, yscale = :log10,
    yticks = ([0.25, 0.5, 1, 2, 4, 8, 16], ["0.25", "0.5", "1", "2", "4", "8", "16"]),
    title = "Diversity of the final set", xlabel = "Solver time, share of exact primal simplex",
    ylabel = "Mean pairwise distance, vs exact (log)")
hline!(p2, [1.0]; color = muted, linestyle = :dash, linewidth = 1.5, label = "exact (left: progress ∝ time)")
for m in ("Spores", "HSJ"), k in ("time", "iter")
    A = limited(m, k)
    x = [a["time_share"][1] for a in A]
    xe = [a["time_share"][2] for a in A]
    scatter!(p1, x, [a["mean_progress"][1] for a in A]; xerror = xe,
        yerror = [a["mean_progress"][2] for a in A], mstyle(m, k)..., label = "")
    scatter!(p2, x, [a["diversity_vs_primal"][1] for a in A]; xerror = xe,
        mstyle(m, k)..., label = "$(NAME[m]), $(KIND[k])")
end
save(plot(p1, p2; layout = grid(1, 2; widths = [0.42, 0.58]), size = (1200, 440)), "fig_tradeoff")

# Figure 2: efficiency and speed-up against the limit, one panel per method.
panels = []
for m in ("Spores", "HSJ")
    p = plot(; base..., xscale = :log10, xticks = ([0.05, 0.1, 0.2, 0.5, 1, 2], ["0.05", "0.10", "0.20", "0.50", "1", "2"]),
        title = "$(NAME[m]): efficiency", xlabel = "Limit, multiple of the median exact alternative",
        ylabel = "Progress / time share", legend = m == "HSJ" ? :outerright : false, ylims = (0, 2.6))
    hline!(p, [1.0]; color = muted, linestyle = :dash, linewidth = 1.5, label = "break-even")
    for k in ("time", "iter")
        A = limited(m, k)
        scatter!(p, [a["fraction"] for a in A], [a["efficiency"][1] for a in A];
            yerror = [a["efficiency"][2] for a in A], mstyle(m, k)..., label = KIND[k])
    end
    push!(panels, p)
end
save(plot(panels...; layout = grid(1, 2; widths = [0.44, 0.56]), size = (1200, 420)), "fig_efficiency")

# Figure 3: exact cost of each alternative, by index (primal simplex, mean over repeats).
p = plot(; base..., title = "Exact primal simplex: solver time per alternative",
    xlabel = "Alternative", ylabel = "Solver time (s), mean over repeats", legend = :topright,
    xticks = 1:10)
for (j, m) in enumerate(("Spores", "HSJ"))
    idx = sort(unique(k[3] for k in keys(peralt) if k[1] == m && k[2] == "primal"))
    t = [mci(first.(peralt[(m, "primal", i)])) for i in idx]
    bar!(p, idx .+ (j - 1.5) * 0.38, first.(t); bar_width = 0.36, color = COLOR[m],
        linecolor = surface, linewidth = 2, label = NAME[m])
    scatter!(p, idx .+ (j - 1.5) * 0.38, first.(t); yerror = getindex.(t, 2), markersize = 0,
        color = ink, label = "")
end
save(plot(p; size = (900, 400)), "fig_alt_times")

# Figure 4: convergence profiles within single solves.
if isfile(joinpath(PROF, "profile.csv"))
    pr = read_csv(joinpath(PROF, "profile.csv"))
    q1 = plot(; base..., xlims = (0, 1), ylims = (-0.05, 1.08), legend = false,
        title = "Progress within one solve", xlabel = "Iterations, share of the full solve",
        ylabel = "Progress (1 = exact)")
    q2 = plot(; base..., xlims = (0, 1), ylims = (-0.05, 1.08), legend = :outerright,
        title = "Same, against solver time", xlabel = "Solver time, share of the full solve",
        ylabel = "Progress (1 = exact)")
    for q in (q1, q2)
        plot!(q, [0, 1], [0, 1]; color = muted, linestyle = :dash, linewidth = 1.5, label = "progress ∝ effort")
    end
    summ = NamedTuple[]
    for m in ("Spores", "HSJ")
        alts = sort(unique(parse(Int, r["alt"]) for r in pr if r["method"] == m))
        for (n, i) in enumerate(alts)
            R = sort([r for r in pr if r["method"] == m && parse(Int, r["alt"]) == i]; by = r -> num(r, "q"))
            xs = [0.0; [num(r, "iterations") / num(r, "full_iterations") for r in R]]
            ts = [0.0; [num(r, "solve_time") / num(r, "full_time") for r in R]]
            ys = [0.0; [num(r, "progress") for r in R]]
            w = clamp(log10(num(R[1], "full_iterations")) - 1.5, 0.6, 2.5)   # longer solves drawn thicker
            plot!(q1, xs, ys; color = COLOR[m], linewidth = w, alpha = 0.8, label = "")
            plot!(q2, ts, ys; color = COLOR[m], linewidth = w, alpha = 0.8,
                label = n == 1 ? "$(NAME[m]) (thicker = more iterations)" : "")
            at(q) = (r = [r for r in R if num(r, "q") == q]; isempty(r) ? NaN : num(only(r), "progress"))
            push!(summ, (method = m, alt = i, full_iterations = num(R[1], "full_iterations"),
                full_time = num(R[1], "full_time"), p10 = at(0.1), p25 = at(0.25), p50 = at(0.5),
                p75 = NaN, p90 = at(0.9)))
        end
    end
    save(plot(q1, q2; layout = grid(1, 2; widths = [0.42, 0.58]), size = (1200, 440)), "fig_profile")
    open(joinpath(REP, "profile_summary.csv"), "w") do io
        println(io, "method,alt,full_iterations,full_time,progress_at_10pct,progress_at_25pct,progress_at_50pct,progress_at_90pct")
        for s in summ
            println(io, join([s.method, s.alt, s.full_iterations, s.full_time, s.p10, s.p25, s.p50, s.p90], ","))
        end
    end
end

# --- console summary for the report -----------------------------------------------
for m in ("Spores", "HSJ")
    println("\n== $m ==")
    @printf("%-14s %3s %15s %15s %15s %15s %15s %7s %7s\n", "config", "n", "solver time", "speedup", "progress",
        "efficiency", "diversity", "trunc", "fallbk")
    for a in order(m)
        f(x, d = 2) = isnan(x[2]) ? @sprintf("%.*f", d, x[1]) : @sprintf("%.*f ± %.*f", d, x[1], d, x[2])
        @printf("%-14s %3d %15s %15s %15s %15s %15s %7.1f %7.1f\n", a["config"], a["n"], f(a["solver_time"]),
            f(a["speedup_vs_primal"]), f(a["mean_progress"], 3), f(a["efficiency"]), f(a["diversity_vs_primal"]),
            a["truncated"][1], a["fallbacks"][1])
    end
end
println("\nwrote aggregate.csv, per_alternative.csv, figures to $REP")
