#!/usr/bin/env bash
# resnet20_accuracy.sh -- Appendix B, ResNet-20 (cloud, CKKS): parameters, plaintext accuracy on all 10,000 CIFAR-10
# test images, and encrypted top-1 accuracy on the first N test images, for
#   (a) normalized input (patched LowMemoryFHEResNet20; what the pretrained model expects) and
#   (b) raw input (the original repository's preprocessing, i.e. the configuration behind the 527 s of Table 20).
# usage: bash resnet20_accuracy.sh <work dir> [N normalized, default 20] [N raw, default 5]
# Needs: >= 32 GB RAM, ~40 GB disk, internet (OpenFHE 1.4.2 source, CIFAR-10, pretrained weights). Several hours:
# about 7-10 min per encrypted image on the i7-12700K. Send back <work dir>/resnet20_summary.txt.
set -euo pipefail
W=$(realpath -m "$1"); N=${2:-20}; NR=${3:-5}
HERE=$(cd "$(dirname "$0")" && pwd); J=$(nproc)
mkdir -p "$W"; cd "$W"
# 1. OpenFHE 1.4.2 in the work dir (the patched code targets 1.4.2; your system OpenFHE is not touched)
if [ ! -d openfhe-install ]; then
  git clone -q --depth 1 --branch v1.4.2 https://github.com/openfheorg/openfhe-development.git openfhe-src
  cmake -S openfhe-src -B openfhe-build -DCMAKE_BUILD_TYPE=Release -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF \
        -DBUILD_BENCHMARKS=OFF -DWITH_OPENMP=ON -DCMAKE_INSTALL_PREFIX="$W/openfhe-install"
  cmake --build openfhe-build -j"$J" && cmake --install openfhe-build
fi
export LD_LIBRARY_PATH="$W/openfhe-install/lib:${LD_LIBRARY_PATH:-}"
# 2. patched LowMemoryFHEResNet20 (Rovida & Leporati, MIT; changes listed in PATCHED.md)
[ -d lm ] || { unzip -q "$HERE/LowMemoryFHEResNet20-patched.zip" -d lmzip && mv lmzip/LowMemoryFHEResNet20-patched lm; }
cmake -S lm -B lm/build -DCMAKE_BUILD_TYPE=Release -DOpenFHE_DIR="$W/openfhe-install/lib/OpenFHE" >/dev/null
cmake --build lm/build -j"$J"
# 3. data and pretrained weights
[ -f cifar-10-batches-bin/test_batch.bin ] || { curl -L -o c.tgz https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz && tar xzf c.tgz; }
[ -f cifar10_resnet20-4118986f.pt ] || curl -L -o cifar10_resnet20-4118986f.pt \
   https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt
mkdir -p lm/cifar
python3 - cifar-10-batches-bin/test_batch.bin lm/cifar "$N" <<'PY'
import sys
d = open(sys.argv[1], "rb").read(); out = sys.argv[2]; n = int(sys.argv[3])
with open(out + "/labels.txt", "w") as lab:
    for i in range(n):
        r = d[i * 3073:(i + 1) * 3073]; px = r[1:]
        rgb = bytes(b for p in range(1024) for b in (px[p], px[1024 + p], px[2048 + p]))
        open(f"{out}/img{i:03d}.ppm", "wb").write(b"P6\n32 32\n255\n" + rgb)
        lab.write(f"{r[0]}\n")
PY
S="$W/resnet20_summary.txt"; : > "$S"
# 4. plaintext accuracy, all 10,000 test images, raw vs normalized input
echo "== plaintext (numpy), 10000 test images" | tee -a "$S"
python3 lm/tools/plain_r20.py cifar10_resnet20-4118986f.pt cifar-10-batches-bin/test_batch.bin 10000 | tail -1 | tee -a "$S"
# 5. keys (set 1 = the parameter set of the timings), then encrypted inference
cd lm/build
[ -d ../keys_exp1 ] || /usr/bin/time -v ./LowMemoryFHEResNet20 generate_keys 1 > ../keygen_exp1.log 2>&1
g++ -O2 -std=c++17 -fopenmp ../tools/param_probe.cpp -o param_probe -I"$W/openfhe-install/include/openfhe" \
    -I"$W/openfhe-install/include/openfhe/core" -I"$W/openfhe-install/include/openfhe/pke" \
    -I"$W/openfhe-install/include/openfhe/binfhe" -L"$W/openfhe-install/lib" -lOPENFHEpke -lOPENFHEcore -lOPENFHEbinfhe \
  && ./param_probe 2>&1 | grep -E "exp1" | sed 's/^/params: /' | tee -a "$S" || echo "params: param_probe failed" | tee -a "$S"
grep -E "Maximum resident|Elapsed" ../keygen_exp1.log | sed 's/^/keygen: /' | tee -a "$S" || true
run () {  # $1 = tag, $2 = count, $3 = extra option
  local ok=0
  for i in $(seq 0 $(( $2 - 1 ))); do
    f=$(printf "cifar/img%03d.ppm" $i); lab=$(sed -n "$((i + 1))p" ../cifar/labels.txt)
    /usr/bin/time -v ./LowMemoryFHEResNet20 load_keys 1 input $f verbose 1 $3 > ../run_$1_$i.log 2>&1
    logits=$(grep FHE_LOGITS ../run_$1_$i.log | sed 's/.*FHE_LOGITS: *//')
    pred=$(python3 -c "import re,sys; v=[float(x) for x in re.findall(r'-?\d+\.\d+', sys.argv[1])[:10]]; print(v.index(max(v)) if len(v)==10 else -1)" "$logits")
    [ "$pred" = "$lab" ] && ok=$((ok + 1))
    echo "$1 img$i label=$lab pred=$pred $(grep -E 'whole circuit|Maximum resident' ../run_$1_$i.log | tr -s ' ' | tr '\n' ' ')" | tee -a "$S"
  done
  echo "== $1: encrypted top-1 $ok / $2" | tee -a "$S"
}
run normalized "$N" ""
run raw_input "$NR" raw_input
echo "done: send $S"
