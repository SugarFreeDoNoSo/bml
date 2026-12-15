#!/usr/bin/env bash
# Disposable Debian build container with Python, g++, git and curl. No cloud API.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
export JOBS=4 BMLX_WORKERS=4
if (( $# > 1 )) || [[ $# == 1 && $1 != --fusion && $1 != --long ]]; then
    echo "usage: run_l1.sh [--fusion|--long]" >&2
    exit 2
fi
mark() { echo "STAGE $SECONDS $*"; }
trap 'mark "failure at $LINENO"; tail -n 18 build.log >&2 || true' ERR
mkdir weights
[[ ${1:-} != --long ]] || export JOBS="${BMLX_PANEL_CPUS:-14}"
mark "setup $(g++ -dumpfullversion)"
grep -m1 'model name' /proc/cpuinfo || true
echo "L1D_BYTES $(getconf LEVEL1_DCACHE_SIZE || true)"
cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max || true
download() {
    local base=https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/3491e7cd686ae33d406931faf76db98fc6cb9c06
    curl -fsSL --retry 4 --retry-all-errors --connect-timeout 30 --speed-limit 51200 --speed-time 120 \
         -o "weights/$1" "$base/$1" || return 1
    mark "download $1 $(stat -c %s "weights/$1")"
}
pids=()
while read -r _ file; do
    download "$file" &
    pids+=("$!")
done < "$src/weights.sha256"
python3 -m pip install -q --disable-pip-version-check cmake==3.31.6
if ! command -v rustc >/dev/null; then
    curl --retry 3 -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.98.1
    source "$HOME/.cargo/env"
fi
rustc --version
mark build
bash "$src/build.sh" >build.log 2>&1
mark dag
bash "$src/build_dag.sh" >>build.log 2>&1
grep -E '^(L1_TEST|FUSED_TEST|FUSED_DISPATCH) ' build.log
sha256sum bmlx-stage bmlx-dag
objdump -d bmlx-stage | awk '/vpmaddubsw.*ymm/{a++} /vpmaddubsw.*zmm/{b++} END{print "MADDUBSW ymm=" a,"zmm=" b}'
for pid in "${pids[@]}"; do wait "$pid"; done
mark compile
bash "$src/compile_full.sh" weights model >>build.log 2>&1
grep '\.gguf: OK$' build.log
./bmlx-dag model/core.bmlx 20 >model/graph.dag
sha256sum model/{graph.dag,core.bmlx,experts/manifest.json}
mark resident
if [[ ${1:-} == --long ]]; then
    python3 -u "$src/long_bench.py"
else
    python3 -u "$src/l1_bench.py" "$@"
fi
mark done
