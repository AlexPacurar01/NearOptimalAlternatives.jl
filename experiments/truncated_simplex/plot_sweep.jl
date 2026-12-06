# Plot a limit sweep made with run.jl: precision and diversity against the share
# of the exact solver time used. Reads <dir>/summary.csv, writes <dir>/sweep.png/.pdf.
#
#   julia --project=paper experiments/truncated_simplex/plot_sweep.jl [results dir]
#
# Uses the paper environment, which has Plots.
using Plots, Printf

const DIR = abspath(get(ARGS, 1, joinpath(@__DIR__, "results", "Norse_sweep")))
lines = readlines(joinpath(DIR, "summary.csv"))
header = split(lines[1], ",")
rows = [Dict(zip(header, split(l, ","))) for l in lines[2:end] if !isempty(l)]
num(r, k) = parse(Float64, r[k])

const COLOR = Dict("Spores" => "#2a78d6", "HSJ" => "#eb6834")   # palette slots 1, 2
const SHAPE = Dict("time" => :circle, "iter" => :utriangle)
const KINDNAME = Dict("time" => "time limit", "iter" => "iteration limit")
ink, muted = "#2b2b2a", "#8a8984"

common = (
    framestyle = :axes,
    grid = :y,
    gridalpha = 0.25,
    foreground_color_axis = muted,
    tickfontcolor = ink,
    guidefontcolor = ink,
    titlefontcolor = ink,
    background_color = "#fcfcfb",
    fontfamily = "Helvetica",
    titlefontsize = 11,
    guidefontsize = 9,
    tickfontsize = 8,
    legendfontsize = 8,
    titlelocation = :left,
    xlims = (0, 1.05),
    xticks = 0:0.2:1,
)

p1 = plot(;
    common...,
    ylims = (0, 1.05),
    title = "Precision per alternative",
    xlabel = "Solver time, share of exact primal simplex",
    ylabel = "Mean progress (1 = exact)",
    legend = false,
)
plot!(
    p1,
    [0, 1],
    [0, 1];
    color = muted,
    linestyle = :dash,
    linewidth = 1.5,
    label = "progress ∝ time",
)
p2 = plot(;
    common...,
    title = "Diversity of the final set",
    xlabel = "Solver time, share of exact primal simplex",
    ylabel = "Mean pairwise distance, vs exact (log)",
    legend = :outerright,
    # A ratio, and HSJ's spans 0.3 to ~20, so a log scale keeps SPORES readable.
    yscale = :log10,
    yticks = ([0.25, 0.5, 1, 2, 4, 8, 16], ["0.25", "0.5", "1", "2", "4", "8", "16"]),
)
hline!(
    p2,
    [1.0];
    color = muted,
    linestyle = :dash,
    linewidth = 1.5,
    label = "exact (left: progress ∝ time)",
)

for method in ("Spores", "HSJ"), kind in ("time", "iter")
    sel = [r for r in rows if r["method"] == method && r["kind"] == kind]
    isempty(sel) && continue
    x = [1 / num(r, "speedup_vs_primal") for r in sel]
    o = sortperm(x)
    lbl = "$(method == "Spores" ? "SPORES" : method), $(KINDNAME[kind])"
    style = (
        color = COLOR[method],
        markershape = SHAPE[kind],
        markersize = 5,
        markerstrokecolor = "#fcfcfb",
        markerstrokewidth = 1.5,
        # Markers only: a looser limit does not always use more time, because each run
        # follows its own path, so lines between points would suggest a false trend.
        seriestype = :scatter,
    )
    plot!(p1, x[o], [num(r, "mean_progress") for r in sel][o]; style..., label = lbl)
    plot!(p2, x[o], [num(r, "diversity_vs_primal") for r in sel][o]; style..., label = lbl)
end

fig = plot(
    p1,
    p2;
    layout = grid(1, 2; widths = [0.42, 0.58]),
    size = (1200, 440),
    margin = 5Plots.mm,
)
savefig(fig, joinpath(DIR, "sweep.png"))
savefig(fig, joinpath(DIR, "sweep.pdf"))
println("wrote ", joinpath(DIR, "sweep.png"))
