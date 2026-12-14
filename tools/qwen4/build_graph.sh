#!/usr/bin/env bash
# Run after build.sh, with the same BMLX_WORKERS. Retain the control executable.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
cp llama/src/{llama-model-loader.cpp,models/qwen4exp.cpp} "$tmp/"
restore() {
    cp "$tmp/llama-model-loader.cpp" llama/src/
    cp "$tmp/qwen4exp.cpp" llama/src/models/
    rm -rf "$tmp"
}
trap restore EXIT
python3 "$src/native_patch.py" llama
cmake --build build --target llama -j"${JOBS:-2}"
cp build/src/libllama.a libgraph.a
cp build/ggml/src/libggml-base.a libgraph-base.a
ar t libgraph-base.a | grep -x 'gguf.cpp.o'
ar d libgraph-base.a gguf.cpp.o
flags=(-DBMLX_WORKERS="${BMLX_WORKERS:-4}" -O3 -std=c++17 -I llama/ggml/include -I llama/include)
libs=(-Wl,--start-group libgraph-base.a build/ggml/src/libggml{,-cpu}.a -Wl,--end-group -ldl -lpthread)
g++ "${flags[@]}" -DBMLX_GRAPH_ONLY -ffunction-sections -fdata-sections \
    "$src/main.cpp" "$src/core_runtime.cpp" -o bmlx-graph -static-libstdc++ -static-libgcc \
    -Wl,--gc-sections libgraph.a "${libs[@]}"
nm bmlx-graph > "$tmp/symbols"
if grep -E 'gguf_(init|write|set_|add_|get_meta)' "$tmp/symbols"; then
    echo "unexpected GGUF dependency" >&2
    exit 1
fi
sha256sum bmlx-graph
g++ "${flags[@]}" "$src/test_core.cpp" "$src/core_runtime.cpp" -o test_core "${libs[@]}"
./test_core "$tmp/test.bmlx"
