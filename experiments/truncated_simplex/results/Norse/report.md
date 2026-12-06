# Truncated primal simplex: results

Data: `C:\Users\alexp\Desktop\NearOptimalAlternatives.jl-upstream-clean\paper\data\Norse`. Solver times are summed over the alternatives, as reported by the solver. Progress is the share of each subproblem's possible improvement that was achieved (1 = exact). Distances are Euclidean, in GW, between capacity vectors.

| Method | Config | Limit | Solver time (s) | Speed-up vs primal | Speed-up vs default | Truncated | Fallbacks | Mean progress | Min progress | Mean pairwise distance | vs primal | Distinct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| HSJ | default |  | 5.09 | 0.52 | 1.00 | 0/10 | 0 | 1.000 | 1.000 | 0.94 | 1.00 | 2/10 |
| HSJ | primal |  | 2.65 | 1.00 | 1.92 | 0/10 | 0 | 1.000 | 0.999 | 0.94 | 1.00 | 2/10 |
| HSJ | reliter_0.1 | 71 it | 0.26 | 10.27 | 19.75 | 10/10 | 0 | 0.041 | 0.014 | 7.13 | 7.61 | 10/10 |
| HSJ | reliter_0.25 | 178 it | 0.58 | 4.60 | 8.85 | 10/10 | 0 | 0.230 | 0.112 | 16.75 | 17.89 | 10/10 |
| HSJ | reliter_0.5 | 357 it | 1.13 | 2.34 | 4.49 | 10/10 | 0 | 0.333 | 0.192 | 13.17 | 14.06 | 10/10 |
| HSJ | reltime_0.1 | 0.0165 s | 0.19 | 14.08 | 27.07 | 10/10 | 0 | 0.024 | 0.006 | 4.28 | 4.57 | 10/10 |
| HSJ | reltime_0.25 | 0.0412 s | 0.43 | 6.11 | 11.76 | 10/10 | 0 | 0.134 | 0.043 | 16.41 | 17.52 | 10/10 |
| HSJ | reltime_0.5 | 0.0824 s | 0.84 | 3.14 | 6.04 | 10/10 | 0 | 0.297 | 0.173 | 15.08 | 16.10 | 10/10 |
| HSJ | reltime_0.75 | 0.124 s | 1.26 | 2.10 | 4.05 | 10/10 | 0 | 0.486 | 0.223 | 13.43 | 14.34 | 10/10 |
| Spores | default |  | 21.48 | 0.21 | 1.00 | 0/10 | 0 | 1.000 | 0.993 | 12.73 | 1.01 | 10/10 |
| Spores | primal |  | 4.55 | 1.00 | 4.72 | 0/10 | 0 | 1.002 | 0.998 | 12.65 | 1.00 | 10/10 |
| Spores | reliter_0.1 | 78 it | 0.29 | 15.72 | 74.24 | 10/10 | 0 | 0.085 | 0.013 | 9.57 | 0.76 | 10/10 |
| Spores | reliter_0.25 | 196 it | 0.86 | 5.32 | 25.11 | 10/10 | 0 | 0.255 | 0.069 | 20.42 | 1.61 | 10/10 |
| Spores | reliter_0.5 | 391 it | 1.35 | 3.37 | 15.93 | 10/10 | 0 | 0.391 | 0.152 | 17.54 | 1.39 | 10/10 |
| Spores | reltime_0.1 | 0.0281 s | 0.30 | 15.07 | 71.18 | 10/10 | 0 | 0.122 | 0.040 | 11.23 | 0.89 | 10/10 |
| Spores | reltime_0.25 | 0.0702 s | 0.73 | 6.26 | 29.57 | 10/10 | 0 | 0.261 | 0.079 | 20.75 | 1.64 | 10/10 |
| Spores | reltime_0.5 | 0.14 s | 1.43 | 3.19 | 15.05 | 10/10 | 0 | 0.348 | 0.143 | 15.14 | 1.20 | 10/10 |
| Spores | reltime_0.75 | 0.211 s | 2.13 | 2.14 | 10.09 | 10/10 | 0 | 0.593 | 0.290 | 14.19 | 1.12 | 10/10 |
