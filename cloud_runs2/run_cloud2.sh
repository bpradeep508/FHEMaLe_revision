#!/usr/bin/env bash
# run_cloud2.sh -- remaining server items, in order (about 30-60 min). Results: results2_<host>/ and .tar.gz.
#   bash run_cloud2.sh                      (NN step skipped)
#   NN_WEIGHTS=/path/to/folder bash run_cloud2.sh   (hidden size read from the weight files)
# ResNet-20 is separate and takes hours: resnet20/resnet20_accuracy.sh (README).
set -uo pipefail
cd "$(dirname "$0")"
[ -x build/ckks_eval ] || { echo "build first (README)"; exit 1; }
OUT=results2_$(hostname); mkdir -p "$OUT"
echo "== 1/5 CKKS parameter sets (Appendix A: dnum, secret/error distribution, security level)"
./build/ckks_params_print | tee "$OUT/ckks_params.txt"
echo "== 2/5 TFHE parameters (Appendix A: error distributions) with this machine's OpenFHE"
./build/tfhe_params_print | tee "$OUT/tfhe_params.txt"
echo "== 3/5 peak memory vs OpenMP threads (decides the key-switching term of Eq. 9)"
for t in 1 4 8 $(nproc); do
  OMP_NUM_THREADS=$t ./build/ckks_eval --model svm --depth 50 --unpacked --weights data/svm_seed0_fold0_weights.txt \
     --test data/svm_seed0_fold0_test.csv --max-rows 1 --warmup 0 > "$OUT/mem_d50_unpacked_t$t.txt"
  OMP_NUM_THREADS=$t ./build/ckks_eval --model svm --depth 8 --weights data/svm_seed0_fold0_weights.txt \
     --test data/svm_seed0_fold0_test.csv --max-rows 1 --warmup 0 > "$OUT/mem_d8_packed_t$t.txt"
  echo "threads $t: d50 unpacked $(grep 'peak RSS of the run' "$OUT/mem_d50_unpacked_t$t.txt"); d8 packed $(grep 'peak RSS of the run' "$OUT/mem_d8_packed_t$t.txt")"
done | tee "$OUT/mem_vs_threads.txt"
echo "== 4/5 CKKS KNN: peak memory and n_tmp (per-workload table, KNN row), 4 training samples as in the cloud table"
(cd knn_ckks && ../build/knn_ckks_mem 4 heart_failure_clinical_records_dataset.csv) > "$OUT/knn_ckks_4train.txt" 2>&1
grep -E "^\[memory\]|Total time|Predicted" "$OUT/knn_ckks_4train.txt"
echo "== 5/5 3-layer NN accuracy (Appendix B)"
if [ -n "${HIDDEN:-}${NN_WEIGHTS:-}" ]; then python3 nn_infold.py ${HIDDEN:+--hidden "$HIDDEN"} ${NN_WEIGHTS:+--weights-dir "$NN_WEIGHTS"} | tee "$OUT/nn_infold.json"
else echo "skipped: set HIDDEN=<hidden units> (and NN_WEIGHTS=<folder with your 4 weight files>)"; fi
tar czf "$OUT.tar.gz" "$OUT"; echo "done: send $OUT.tar.gz"
