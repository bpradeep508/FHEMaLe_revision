# ADT optimization code (revised Sec. 4.4, Appendix C; response to R1.1)

The ADT (automated deployment/technique selection) program of Eqs. 22-29, solved two ways:

| Script | What it does | Writes |
|---|---|---|
| `exp3b_adt_pipeline.py` | Full ADT pipeline S1-S5: operator extraction, candidate generation (scheme x implementation x parameter set x node count x platform), calibration of L(n) = a + b/n on node counts {1,2,3}, constraint filtering (policy, security, memory, accuracy, latency), exact selection by enumeration, with a decision trace per candidate. Nine cases (SVM/LR/KNN, edge/cloud, L_max, exact-decision and 568-row batch variants). | `exp3b_results.json`, `exp3b_trace_<case>.json`, `exp3b_tables.tex` (Appendix C) |
| `exp6_adt_milp.py` | The same program as a binary ILP solved with HiGHS (`scipy.optimize.milp`). Part A (real, calibrated data): A1 MILP vs enumeration on the nine cases, A2 latency/energy Pareto fronts, A3 baselines (fixed library, greedy, compiler-style two-stage, random search). Part B (SYNTHETIC, labelled as such): operator-level implementation choice with an error budget, scaling up to 2.6e10 joint configurations. | `exp6_results.json` (and `exp6_partB_partial.json` while Part B runs) |
| `exp6_tables.py` | Turns `exp6_results.json` into the LaTeX tables of the paper. | `exp6_tables.tex` |

Inputs, all in this folder and all needed: `paper_tables.py` (measured latencies from manuscript Tables 5, 8, 9),
`exp2_results.json` (measured OpenFHE 1.4.2 key/ciphertext sizes), `exp5_results.json` (WDBC accuracy protocol).
`exp6_adt_milp.py` imports `exp3b_adt_pipeline.py`, so keep all files in one folder.
`reference_results/` holds the outputs used in the paper, for comparison.

## Requirements

* Python 3.9 or newer
* numpy and scipy >= 1.9 (`scipy.optimize.milp` is the HiGHS MILP solver; no separate solver install, no licence)
* `exp3b_adt_pipeline.py` needs only the Python standard library

Checked on 2026-12-04 in a fresh virtual environment: Python 3.13, numpy 2.5.5, scipy 1.18.1.

## Run steps (local machine)

```bash
cd adt_optimization
python3 -m venv venv && source venv/bin/activate      # optional, any Python env works
pip install numpy "scipy>=1.9"

python exp3b_adt_pipeline.py                          # < 1 s
EXP6_PART_B=skip python exp6_adt_milp.py              # Part A only, a few seconds
python exp6_tables.py                                 # LaTeX tables

EXP6_MILP_TIME_LIMIT=900 python exp6_adt_milp.py     # full run, Part A + Part B (~12 min, ~11.5 GB RAM)
python exp6_tables.py
```

On Windows PowerShell, use `$env:EXP6_PART_B="skip"; python exp6_adt_milp.py` for the Part A only run.

## Run steps (Google Colab)

1. Upload every file of this folder (the six inputs and scripts) to the Colab session (Files pane, or `from google.colab import files; files.upload()`).
2. In cells:
```python
!python exp3b_adt_pipeline.py
!EXP6_PART_B=skip python exp6_adt_milp.py   # Part A only
!EXP6_MILP_TIME_LIMIT=900 python exp6_adt_milp.py   # full run with Part B (needs a high-RAM runtime)
!python exp6_tables.py
```
Colab already has numpy and scipy. The scripts ignore the `-f kernel.json` argument Colab adds, so `%run` also works.

## Runtime and memory

| Step | Time | Peak RAM |
|---|---|---|
| `exp3b_adt_pipeline.py` | 0.2 s | < 100 MB |
| `exp6_adt_milp.py`, Part A only | 2.5 s | < 200 MB |
| `exp6_adt_milp.py`, Part A + B | 11 min 21 s (one core) | 11.5 GB |

Part B peaks at about 11.5 GB on the largest grid point (K=12, N_max=64). Free Colab (about 12.7 GB) is too tight;
use a high-RAM runtime or a machine with 16 GB or more.

Solver time limit: each Part B MILP is capped at 300 s by default (the setting used for the paper). One instance
(K=12, N_max=64, seed 1) needed 290 s for the paper run and 311 s on the verification machine, so on a slower
machine it stops at the limit with "Time limit reached" and a non-optimal incumbent; its heuristic ratios then come
out below 1 and `check_against_reference.py` reports 3 differences for `B_synthetic_scaling[19]`. Set
`EXP6_MILP_TIME_LIMIT=900` (seconds) to avoid this; with it the instance solves to optimality and matches the
reference (greedy 1.023, two-stage 1.000, exact-only 1.502).

Part B saves each finished instance to `exp6_partB_partial.json` and skips finished instances when restarted,
so an interrupted run continues where it stopped. Delete that file to start Part B from scratch.
The grid point K=12, N_max=128 is left out of the grid because it needed more than 15 GB RAM.

## Expected output

`exp3b_adt_pipeline.py` and `exp6_adt_milp.py` (A1) choose the same configuration in all nine cases:

| Case | Chosen | Predicted latency (min) |
|---|---|---|
| SVM_Edge | TFHE / OpenFHE-C++ / STD128-GINX / 11 nodes | 4.82 |
| LR_Edge | TFHE / OpenFHE-C++ / STD128-GINX / 11 nodes | 9.58 |
| KNN_Edge | TFHE / OpenFHE-C++-KMax / STD128-GINX / 11 nodes | 18.76 |
| SVM_Cloud | CKKS / OpenFHE / depth50-unpacked / 1 node | 0.30 |
| KNN_Cloud | TFHE / OpenFHE-C++-KMax / STD128-GINX / 1 node | 42.0 |
| SVM_Edge_Lmax10_minNodes | TFHE / OpenFHE-C++ / 5 nodes | 8.47 |
| KNN_Edge_Lmax60_minNodes | TFHE / OpenFHE-C++-KMax / 3 nodes | 51.43 |
| SVM_Cloud_exact | TFHE / OpenFHE-C++ / 1 node | 15.77 |
| SVM_Edge_batch568 | TFHE / OpenFHE-C++ / 11 nodes | 4.82 |

Every `same_as_enumeration` field in `exp6_results.json` is `true`. All choices, objective values, Pareto
fronts and baseline values match `reference_results/` exactly; only the timing fields (`*_ms`, `*_s`) change
from machine to machine. In Part B, the MILP and the enumeration agree wherever the enumeration finishes
(`milp_equals_enum`), and for the larger instances the enumeration is stopped after 20 s and its full
time is extrapolated (`enum_s_full_extrapolated`).

To compare a fresh run with the stored one, ignoring timings:
```bash
python check_against_reference.py
```
