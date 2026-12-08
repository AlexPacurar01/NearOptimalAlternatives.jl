# First run on the server: step by step

This is the order of steps for the first session on the server. You check the setup,
run the smoke test to make sure everything works with Xpress, and then start the real
run with the default settings.
[SERVER.md](SERVER.md) explains every setting and output in detail.

All commands are for a Linux shell on the server.

## 0. Check the prerequisites (5 min)

```bash
julia --version          # needs 1.11.x
echo $XPRESSDIR          # must print the Xpress installation folder
ls $XPRESSDIR/lib | grep -i xprs   # the Xpress library must be there (libxprs.so)
git --version
```

- **No Julia, or a version other than 1.11:** install it with juliaup:
  ```bash
  curl -fsSL https://install.julialang.org | sh    # then open a new shell
  juliaup add 1.11 && juliaup default 1.11
  ```
- **`XPRESSDIR` is empty:** find where Xpress is installed and set it, e.g.
  `export XPRESSDIR=/opt/xpressmp`. Add that line to `~/.bashrc` so it stays set. If the
  license file is not in the default place, also set `XPAUTH_PATH=/path/to/xpauth.xpr`.
- **Internet:** the first setup downloads the Julia packages, so the server needs
  internet access for step 2.
- **The case:** the folder with the Tulipa input CSV files. It must be in the format of
  TulipaEnergyModel 0.23, the latest release.

## 1. Get the code (2 min)

```bash
git clone -b truncated-simplex-warm-start https://github.com/AlexPacurar01/NearOptimalAlternatives.jl.git
cd NearOptimalAlternatives.jl
```

Run every later command from this folder, the repository root.

## 2. Smoke test: does it work with Xpress? (about 15–30 min the first time)

```bash
bash experiments/truncated_simplex/server.sh smoke
```

**What it does:**

1. Installs the Julia packages and adds Xpress.jl. This is only slow the first time,
   when Julia compiles everything.
2. Runs the whole procedure on the small Norse case that ships with TulipaEnergyModel,
   with 3 alternatives and 1–2 s limits:
   - barrier;
   - one crossover iteration;
   - the self-check;
   - the alternatives;
   - the report.

**What to check when it is done:**

```bash
cat experiments/truncated_simplex/results/smoke_xpress/selfcheck.txt
cat experiments/truncated_simplex/results/smoke_xpress/base.csv
less experiments/truncated_simplex/results/smoke_xpress/report.md
```

| Check | Good | Problem |
|---|---|---|
| The command finished with `=== done` | yes | It stopped with an `ERROR`: see `log.txt` in the same folder |
| `selfcheck.txt`: "the stopped point can be read" | `PASS` | `FAIL`: Xpress points cannot be read; send me the files |
| `selfcheck.txt`: "satisfies all constraints" | `PASS`, or `FAIL` with "the starting basis is not primal feasible yet" | That `FAIL` is acceptable: with only 1 crossover iteration, simplex first repairs the basis |
| `selfcheck.txt`: "reloading the basis repeats the solve" | `PASS` | `FAIL`: the runs are less comparable, but results are still valid |
| `base.csv`, column `basis_saved` | `true` | `false`: every run starts without a basis; see "crossover" lines in `log.txt` |
| `base.csv`, column `crossover_in_barrier_solve` | `false` | `true`: this Xpress has no `XPRScrossoverlpsol`; it still works, using the fallback |
| `report.md` | tables with numbers | missing or empty |

**Go or no-go:** if the run finished and "the stopped point can be read" is `PASS`, the
setup works. Otherwise, stop here and send me the whole `smoke_xpress` folder,
especially `log.txt`, `selfcheck.txt` and `base.csv`.

## 3. Start the real run with the defaults (about 1.5 h)

Start it inside `tmux`, so it keeps running if the connection drops:

```bash
tmux new -s noa
NOA_DATA=/path/to/the/case bash experiments/truncated_simplex/server.sh
```

Detach with `Ctrl-b` then `d`, and reattach later with `tmux attach -t noa`.
Without tmux, use
`nohup env NOA_DATA=/path/to/the/case bash experiments/truncated_simplex/server.sh > run.out 2>&1 &`.

`NOA_DATA` is the only required setting. The defaults used:

| What | Default | Variable to change it |
|---|---|---|
| Methods | SPORES and HSJ | `NOA_METHODS` |
| Alternatives per method | 10 | `NOA_N_ALT` |
| Cost budget | 20% above the cost optimum | `NOA_EPS` |
| Barrier accuracy | Xpress's automatic tolerances | `NOA_BAR_GAPSTOP`, `NOA_BAR_PRIMALSTOP` |
| Barrier time limit (safety net; expected about 20 min) | 3600 s | `NOA_BASE_TIME` |
| Crossover iterations for the starting basis | 1 | `NOA_CROSSOVER_ITERS` |
| Simplex progress recorded at | 15, 30, 45, 60 s per alternative | `NOA_CHECKPOINTS` |
| Whole sets generated with | 30 s and 60 s per alternative | `NOA_LIMITS` |
| Bound for investments without a limit | 10 x their capacity at the cost optimum | `NOA_UB_FACTOR` |
| Threads | Xpress's default | `NOA_THREADS` |
| Results folder | `experiments/truncated_simplex/results/<case folder name>_server` | `NOA_SERVER_OUT` |

Optional on the first run:

- **`NOA_THREADS=<cores>`** makes the timings more predictable if other jobs share the
  server.
- **`NOA_BAR_GAPSTOP`** controls how accurately barrier solves the cost problem. If
  barrier normally needs a looser tolerance on this case, set it here, e.g.
  `NOA_BAR_GAPSTOP=1e-6`.

Example with both:

```bash
NOA_DATA=/path/to/the/case NOA_THREADS=32 NOA_BAR_GAPSTOP=1e-6 \
  bash experiments/truncated_simplex/server.sh
```

## 4. Follow it while it runs

```bash
tail -f experiments/truncated_simplex/results/<case>_server/log.txt
```

Replace `<case>` with the name of the case folder. The log lines, in order:

| Log line | Meaning | When |
|---|---|---|
| `building the case` / `... variables, ... constraints` | Tulipa builds the model | first minutes |
| `barrier: ..., cost ..., largest violation ...` | barrier finished | about 20 min in |
| `crossover (Xpress, at most 1 iterations): ...` then `basis saved ...` | the starting basis | right after barrier |
| `self-check: ...` | the same checks as in the smoke test | right after |
| `trajectory_Spores alt 1: 60.0 s, TIME_LIMIT, objective a -> b` | one alternative done | then about every minute |
| `pipeline_Spores_30.0 alt ...`, `pipeline_Spores_60.0 alt ...` | the whole-set runs | after the trajectory |
| the same for HSJ | | second half |
| `report written to ...` | finished | about 1.5 h in |

What to watch for:

- **The first alternative after "basis saved" may take longer**, or show
  `no feasible point` in its first checkpoints. With 1 crossover iteration, simplex
  first has to repair the basis.
- **`no feasible point, run stopped`** means simplex did not repair it even with 10
  extra slices. That run stops and the next one starts. If it happens for every run,
  the next attempt should use more crossover iterations, e.g. `NOA_CROSSOVER_ITERS=100`.

## 5. When it is done

Everything is in `experiments/truncated_simplex/results/<case>_server/`:

| File | Content |
|---|---|
| `report.md` | Read this first: the base solve, the self-check, the trajectory and pipeline tables |
| `log.txt` | The full log |
| `base.csv`, `selfcheck.txt` | The base solve and the self-check |
| `trajectory.csv`, `pipeline.csv`, `summary.csv`, `points/` | The raw data |

The whole folder is small. Copy it back for analysis:

```bash
# from your own computer
scp -r user@server:/path/to/NearOptimalAlternatives.jl/experiments/truncated_simplex/results/<case>_server .
```

To run again with different settings, use a new results folder, e.g.
`NOA_SERVER_OUT=experiments/truncated_simplex/results/run2`. The script refuses to
overwrite existing results unless `NOA_OVERWRITE=1`. Every run solves barrier again,
which takes about 20 min.

## Alternative: running from Julia instead of bash

Everything `server.sh` does can also be done from the Julia REPL. Start Julia in the
repository root, with the server environment. Set `XPRESSDIR` (and `XPAUTH_PATH` if
needed) in the shell **before** starting Julia:

```bash
cd NearOptimalAlternatives.jl
julia --project=experiments/truncated_simplex/server_env
```

**One-time setup**, the same as the first part of `server.sh`:

```julia
import Pkg
Pkg.instantiate()
Pkg.add("Xpress")      # only the first time
Pkg.precompile()
```

**Settings: one config file.** All settings are in
[server_config.jl](server_config.jl), with the same defaults as `server.sh` and a
comment on each. To configure a run, edit the values in that file. The `settings`
list at the top looks like this:

```julia
SMOKE = false                                 # true = the smoke test on Norse

settings = [
    "NOA_DATA" => "/path/to/the/case",       # the only one you must change
    "NOA_SOLVER" => "xpress",
    "NOA_THREADS" => nothing,                 # nothing = keep the script's default
    "NOA_N_ALT" => 10,
    "NOA_CHECKPOINTS" => "15,30,45,60",
    "NOA_LIMITS" => "30,60",
    "NOA_CROSSOVER_ITERS" => 1,
    ...
]
```

**Smoke test:** set `SMOKE = true` in the file. It then uses Norse, 3 alternatives
and 1–2 s limits, and writes to `results/smoke_xpress`. In a fresh Julia session:

```julia
include("experiments/truncated_simplex/server_config.jl")
```

**Real run with the defaults:** set `SMOKE = false` and `NOA_DATA` to the case
folder. Then, in a **new** Julia session:

```julia
include("experiments/truncated_simplex/server_config.jl")
```

**Another configuration:** copy the file, e.g. to `config_run2.jl`, so you keep a record
of what each run used. Change the values, and give it its own `NOA_SERVER_OUT`. Run it
in a new session:

```julia
include("experiments/truncated_simplex/config_run2.jl")
```

Common changes:

| To | Set in the config file |
|---|---|
| Give simplex 2 min per alternative | `"NOA_CHECKPOINTS" => "30,60,90,120"`, `"NOA_LIMITS" => "60,120"` |
| See what more than 1 min adds | `"NOA_CHECKPOINTS" => "15,30,60,120,300"` |
| Start from a better basis | `"NOA_CROSSOVER_ITERS" => 100` |
| Solve barrier faster, less accurately | `"NOA_BAR_GAPSTOP" => 1e-5` |
| Allow barrier more time | `"NOA_BASE_TIME" => 7200` |
| Fix the number of threads | `"NOA_THREADS" => 32` |
| Run one method, fewer alternatives | `"NOA_METHODS" => "Spores"`, `"NOA_N_ALT" => 5` |
| Only the trajectory (or only the pipeline) | `"NOA_MODES" => "trajectory"` |
| Skip the constraint check on every point | `"NOA_CHECK_FEAS" => 0` |
| Write results elsewhere | `"NOA_SERVER_OUT" => "experiments/truncated_simplex/results/run2"` |

Things to know:

- **Use a new Julia session for every run.** The settings are read once, when the
  script loads. Running a config twice in one session stops with an error that says so.
- **Only the config file counts:** `NOA_*` variables exported in the shell are ignored.
  The settings it uses are printed at the start.
- **There is no `log.txt` when running from the REPL:** the log goes to the screen.
  Everything else (`report.md`, the CSV files, `selfcheck.txt`, `base.csv`) is written
  the same way.
- **Run the REPL inside `tmux`,** so the run survives a dropped connection (step 3).

The same without the REPL, as one shell command that also keeps a log:

```bash
julia --project=experiments/truncated_simplex/server_env \
  experiments/truncated_simplex/server_config.jl 2>&1 | tee run_log.txt
```

Without the config file, the settings can also be set by hand: `ENV["NOA_..."] = "..."`
for each one, then `include("experiments/truncated_simplex/server.jl")` and `main()`.
In that case, set the three defaults `server.sh` normally provides:
`NOA_SOLVER = "xpress"`, `NOA_UB_FACTOR = "10"` and `NOA_BASE_TIME = "3600"`.

## If something goes wrong

| Symptom | What to do |
|---|---|
| `XPRESSDIR is not set` | Step 0 |
| The setup fails at `Pkg.add("Xpress")` | `XPRESSDIR` points to the wrong folder, or the server has no internet |
| An Xpress license error | Set `XPAUTH_PATH` to the license file |
| `DataValidationException` right at the start | The case is not in TulipaEnergyModel 0.23 format |
| `SPORES needs an upper bound` | `NOA_UB_FACTOR` was set to empty; remove that setting |
| `barrier (...) gave no solution` | Barrier hit the 1 h limit: raise `NOA_BASE_TIME`, or loosen `NOA_BAR_GAPSTOP` |
| `does not match JuMP's` | The direct point reader does not fit this Xpress.jl version: send me `log.txt` |
| Anything else | Send me `log.txt`, `selfcheck.txt` and `base.csv` |

[SERVER.md](SERVER.md), section 9, has more.
