#!/usr/bin/env bash
# collect_versions.sh -- fills the red [PENDING] versions in "Experimental Setup" and Table "Hardware and
# software used in all experiments" (R1.5). Run it on the cloud machine (H1), the client (H2) and one
# Raspberry Pi (H3); paste the output into the table.
#   bash collect_versions.sh [path to openfhe-development source or install prefix]  > versions_$(hostname).txt
set -u
OFHE=${1:-/usr/local}
echo "== host: $(hostname)"
echo "== CPU";  lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|CPU max MHz" 2>/dev/null
grep -m1 -E "Model|Hardware" /proc/cpuinfo 2>/dev/null          # Raspberry Pi model line
echo "== RAM";  free -g | awk 'NR==2{print $2" GB"}'
echo "== OS";   (grep PRETTY_NAME /etc/os-release | cut -d= -f2) ; uname -r
echo "== compiler"; g++ --version | head -1; cmake --version 2>/dev/null | head -1
echo "== OpenFHE"
for f in "$OFHE/include/openfhe/core/config_core.h" "$OFHE/build/src/core/config_core.h" "$OFHE/src/core/config_core.h"; do
  [ -f "$f" ] && grep -E "OPENFHE_VERSION|MATHBACKEND|NATIVEINT|WITH_OPENMP|CMAKE_BUILD_TYPE" "$f"
done
grep -h -E "set\(OPENFHE_VERSION_(MAJOR|MINOR|PATCH)" "$OFHE/CMakeLists.txt" 2>/dev/null
echo "== Python packages"
python3 - <<'PY'
import importlib
for m in ["openfhe", "nufhe", "fabric", "paramiko", "numpy", "scipy", "sklearn", "pyopencl", "reikna"]:
    try:
        mod = importlib.import_module(m); print(m, getattr(mod, "__version__", "installed (no __version__)"))
    except Exception as e:
        print(m, "not installed")
PY
echo "== OpenCL devices (NuFHE)"; (clinfo -l 2>/dev/null || echo "clinfo not installed")
echo "== network"; (ethtool eth0 2>/dev/null | grep -E "Speed|Duplex") || echo "ethtool unavailable (record the switch model by hand)"
echo "== OpenMP threads"; echo "OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}, nproc=$(nproc)"
