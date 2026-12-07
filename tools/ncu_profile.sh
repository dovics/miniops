#!/usr/bin/env bash
# Nsight Compute profiling helper for the CUDA kernels.
#
# Two profiles, chosen by the kernel's bottleneck class:
#   memory-bound (softmax, layernorm, elementwise):
#       memory workload analysis — the kernel should sit near the DRAM roof
#   compute-bound (matmul, attention inner loop):
#       SOL + the tensor/mma pipeline sections
#
# Usage:
#   tools/ncu_profile.sh softmax forward
#   tools/ncu_profile.sh softmax backward
#   tools/ncu_profile.sh softmax forward --full
#
# NOTE on permissions: on GeForce drivers `ncu` refuses perf counters by default
# with ERR_NVGPUCTRPERM.  Fix once, as root, then reboot:
#
#   echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' \
#       | sudo tee /etc/modprobe.d/nvidia-profiling.conf
#   sudo update-initramfs -u && sudo reboot
#
# Or run this script with sudo, which is enough on some driver versions.
set -euo pipefail

OP=${1:?usage: ncu_profile.sh <op> <phase> [ncu args...]}
PHASE=${2:-forward}
shift 2 || true

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PYTHON:-"$REPO_ROOT/.venv/bin/python"}
# The profiled process needs miniops importable and ninja on PATH (torch's JIT
# extension build shells out to it).
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$REPO_ROOT/.venv/bin:$PATH"

case "$OP" in
  softmax)  SCRIPT="$REPO_ROOT/benches/_ncu_softmax.py" ;;
  *)        echo "no profiling driver for op '$OP'" >&2; exit 2 ;;
esac

# Four read/write bytes per element is the defining property of a memory-bound
# kernel like softmax: knowing the achieved DRAM throughput tells you how far
# from the roof you are.
MEMORY_METRICS="gpu__time_duration.sum,\
dram__bytes_read.sum,\
dram__bytes_write.sum,\
gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,\
launch__registers_per_thread,\
launch__occupancy_limit_registers,\
sm__throughput.avg.pct_of_peak_sustained_elapsed"

if [[ "${*:-}" == *"--full"* ]]; then
  exec ncu --target-processes all --set full \
    --kernel-name "regex:softmax${PHASE^}Cached|softmax${PHASE^}Streaming" \
    "$PY" "$SCRIPT"
fi

exec ncu --target-processes all \
  --kernel-name "regex:softmax${PHASE^}Cached|softmax${PHASE^}Streaming" \
  --launch-count 1 \
  --metrics "$MEMORY_METRICS" \
  "$PY" "$SCRIPT"
