#!/usr/bin/env bash
# Run after build.sh in the same disposable working directory.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
rustc --edition 2021 --test "$src/dag.rs" -o test-dag
./test-dag
rustc --edition 2021 -O "$src/dag.rs" -o bmlx-dag
tmp=$(mktemp -d)
cp llama/src/{llama-model-loader.cpp,models/qwen4exp.cpp} "$tmp/"
restore() {
    cp "$tmp/llama-model-loader.cpp" llama/src/
    cp "$tmp/qwen4exp.cpp" llama/src/models/
    rm -rf "$tmp"
}
trap restore EXIT
python3 "$src/native_patch.py" llama
python3 "$src/dag_patch.py" llama
cmake --build build --target llama -j"${JOBS:-2}"
cp build/src/libllama.a libdag.a
extra=()
if [[ "${BMLX_KERNEL_DIAGNOSTIC:-0}" = 1 ]]; then
    extra=(-I llama/ggml/src "$src/sgemm_probe.cpp" -Wl,--wrap=llamafile_sgemm)
fi
g++ "${extra[@]}" -DBMLX_WORKERS="${BMLX_WORKERS:-4}" -O3 -std=c++17 -I llama/ggml/include -I llama/include \
    -DBMLX_GRAPH_ONLY -DBMLX_DAG -ffunction-sections -fdata-sections \
    "$src/main.cpp" "$src/core_runtime.cpp" -o bmlx-stage -static-libstdc++ -static-libgcc \
    -Wl,--gc-sections libdag.a -Wl,--start-group libgraph-base.a build/ggml/src/libggml{,-cpu}.a \
    -Wl,--end-group -ldl -lpthread
nm bmlx-stage > "$tmp/symbols"
if grep -E 'gguf_(init|write|set_|add_|get_meta)' "$tmp/symbols"; then exit 1; fi
sha256sum bmlx-stage bmlx-dag
g++ -DBMLX_WORKERS="${BMLX_WORKERS:-4}" -O2 -std=c++17 -I llama/ggml/include \
    "$src/test_peer.cpp" -o test-peer -Wl,--start-group libgraph-base.a \
    build/ggml/src/libggml{,-cpu}.a -Wl,--end-group -ldl -pthread
timeout 20 ./test-peer
g++ -DBMLX_GRAPH_ONLY -O3 -std=c++17 -I llama/ggml/include \
    "$src/test_optimized.cpp" -o test-optimized -Wl,--start-group libgraph-base.a \
    build/ggml/src/libggml{,-cpu}.a -Wl,--end-group -ldl -pthread
timeout 30 ./test-optimized
g++ -DBMLX_WORKERS="${BMLX_WORKERS:-4}" -O2 -std=c++17 -I llama/ggml/include \
    "$src/test_responses.cpp" -o test-responses -pthread
timeout 20 ./test-responses
g++ -O2 -std=c++17 "$src/test_admission.cpp" -o test-admission
timeout 20 ./test-admission
g++ -DBMLX_WORKERS="${BMLX_WORKERS:-4}" -O2 -std=c++17 -I llama/ggml/include \
    "$src/test_overlap.cpp" -o test-overlap -Wl,--start-group libgraph-base.a \
    build/ggml/src/libggml{,-cpu}.a -Wl,--end-group -ldl -pthread
timeout 20 ./test-overlap
g++ -O3 -std=c++17 -I llama/ggml/include "$src/head_probe.cpp" -o head-probe \
    -Wl,--start-group libgraph-base.a build/ggml/src/libggml{,-cpu}.a -Wl,--end-group -ldl -pthread
g++ -O3 -std=c++17 -I llama/ggml/include "$src/test_l1.cpp" -o test-l1 \
    -Wl,--start-group build/ggml/src/*.a -Wl,--end-group -ldl -pthread
timeout 45 ./test-l1
g++ -O3 -std=c++17 -I llama/ggml/include "$src/test_fused.cpp" -o test-fused \
    -Wl,--start-group build/ggml/src/*.a -Wl,--end-group -ldl -pthread
timeout 45 ./test-fused
