# Pending runs for the revised FHEMaLe manuscript

Every red `[PENDING ...]` / `[AUTHOR CHECK ...]` mark in `tj-template-ap.tex` is listed here with the command that
resolves it. The main build instructions (OpenFHE, node programs, `keygen_client`, `ckks_svm --revised --packed`,
`tools/repeat_runs.py`) are in `code_revision/FHEMaLe_code_revision.zip` (README sections 1-3); the files here add
what that package did not cover.

## Build the two C++ probes (cloud machine and one Raspberry Pi)

```bash
cd pending_runs && mkdir build && cd build
cmake .. -DOpenFHE_DIR=/usr/local/lib/OpenFHE      # path of your installed OpenFHE
make -j4                                            # syntax-checked against OpenFHE v1.4.2 and v1.6.1 with -Wall -Werror
```

## Run list (in priority order)

| # | Red mark in the paper | Where | Command | Machine |
|---|---|---|---|---|
| 1 | KNN K-Max n = 9, 10, 11 (and 4-7); "8 vs 11 nodes" | KNN edge table, "Node count for KNN", ADT decision table, baselines table, Trace 2 | rebuild KNN node programs for each n, then `python3 node_sweep.py run --workload knn_kmax --n 9 --reps 3 -- ./knn_node1_kmax` (repeat for each n) | Pi cluster |
| 2 | SVM OpenFHE-C++ on 5 nodes (out-of-sample test) | Trace 1, ADT decision table | `python3 node_sweep.py run --workload svm_cpp --n 5 --warmup 2 --reps 10 -- ./svm_node1` | Pi cluster |
| 3 | SVM/LR node sweep n = 4-10 | SVM/LR edge table | same as 2 with `--workload svm_cpp` / `lr_cpp` and each n | Pi cluster |
| 4 | after 1-3: refit and validation | calibration table, traces, Pareto table | `python3 node_sweep.py report` (prints medians, LaTeX rows, a+b/n and a+b/n+cn fits with APE) | any |
| 5 | CKKS depth-50 public/relin key sizes and peak RSS | CKKS sizes table, row 50* | `for d in 50; do ./ckks_resource_probe 0 $d; done` | cloud (H1) |
| 6 | rotation / EvalSum time, B = 16 footprint (126 MB check) | per-workload CKKS table | `./ckks_resource_probe 16 8 10` | cloud and one Pi |
| 7 | levels per operator, n_tmp | per-workload CKKS table | add `std::cout << ct->GetLevel()` after each operator in `ckks-main` svm/lr, run with `--revised --packed`; n_tmp = (peak RSS - keys - data)/ct size from 6 | cloud |
| 8 | CKKS SVM/LR on one Pi; cloud CKKS at depth 8/7 | "Where the ADT matters" | `python3 tools/repeat_runs.py --warmup 2 --reps 10 --out ckks_svm_pi.json -- ./ckks_svm --revised --packed --data <file>` (and `ckks_lr`) | one Pi, then cloud |
| 9 | TFHE key serialized size; Appendix A TFHE parameters | "Choice of Library" bullet, Appendix A | `./tfhe_key_sizes` and `./keygen_client <dir>` | cloud |
| 10 | Software versions, OS, switch model, H1 machine | Experimental Setup, hardware table | `bash collect_versions.sh <openfhe source dir> > versions_$(hostname).txt` | H1, H2, one Pi |
| 11 | PCA inside folds; accuracy on 11 PCA features; TFHE KNN accuracy | Dataset and protocol, S3, apsig table, Trace 2 | `pip install numpy scikit-learn && python3 wdbc_pc11_infold.py > wdbc_pc11_infold.json` (seconds) | any (Colab ok) |
| 12 | NN architecture and accuracy | Appendix C (Neural Network Details) | fill from your NN code; accuracy with the same 5-fold protocol | you |
| 13 | CKKS accuracy on WDBC folds | S3 | run `ckks_svm/ckks_lr --revised --packed --weights w.txt` on each test fold (weights from the fold's training part) | cloud |
| opt | EVA comparison, NuFHE/Python re-timing, energy with USB meter | Sec. 2, "Solution quality", Pareto | optional; delete the red note if not done | |

`node_sweep.py` already contains the measurements of the first submission, so `report` works before any new run and
reproduces the paper's calibration (SVM: a = 1.78, b = 33.45, APE 16.2 % at n = 11).

## Result already obtained here (item 11, not yet in the paper)

`wdbc_pc11_infold.py` (this container, scikit-learn models, f = 3):

| | PCA inside folds | PCA on all rows (old pc11) |
|---|---|---|
| SVM 16-bit accuracy | 97.5 % | 97.4 % |
| LR 16-bit accuracy | 98.1 % | 97.9 % |
| KNN (K = 3, Manhattan) 16-bit accuracy | 96.7 % | 96.5 % |
| LR approx. sigmoid: label agreement with sign(DF) | 100 % | 100 % |
| LR AUC: plaintext / approx. sigmoid | 0.995 / 0.975 | 0.995 / 0.976 |

So the PCA leak changes accuracy by about 0.2 points. These numbers come from scikit-learn models trained here,
not from your trained weights, and they differ from the 0.936 / 0.940 now in Sec. 4.4 (which came from the 10
mean features). Decide which model the paper reports and make S3, the apsig table and the trace text consistent.
