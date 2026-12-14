#!/usr/bin/env bash
# Execute in a disposable build directory. No AWS calls.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
pin=0f8f3d7b93ffb4db5b0ab5b159fe94b13d6593c9
if [[ ! -d llama ]]; then
    git init -q llama
    git -C llama fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$pin"
    git -C llama checkout --detach FETCH_HEAD
fi
test "$(git -C llama rev-parse HEAD)" = "$pin"
python3 "$src/patch.py" llama
cmake -S llama -B build -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG -ffunction-sections -fdata-sections" -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG"
cmake --build build --target llama -j"${JOBS:-2}"
count=${BMLX_WORKERS:-4}
case "$count" in 4|16) ;; *) echo "BMLX_WORKERS must be 4 or 16" >&2; exit 2;; esac
flags=(-DBMLX_WORKERS="$count" -O3 -std=c++17 -I llama/ggml/include -I llama/include)
libs=(-Wl,--start-group build/ggml/src/*.a -Wl,--end-group -ldl -lpthread)
g++ "${flags[@]}" "$src/compile.cpp" -o bmlx-compile "${libs[@]}"
g++ "${flags[@]}" "$src/core_compile.cpp" -o bmlx-core-compile "${libs[@]}"
g++ "${flags[@]}" "$src/worker.cpp" -o worker -static-libstdc++ -static-libgcc "${libs[@]}"
g++ "${flags[@]}" "$src/main.cpp" -o coord build/src/libllama.a "${libs[@]}"
g++ "${flags[@]}" "$src/test_wire.cpp" -o test_wire "${libs[@]}"
./test_wire
sha256sum worker coord bmlx-compile
if [[ ${BMLX_BUILD_PROBE:-0} == 1 ]]; then
    g++ "${flags[@]}" "$src/main.cpp" "$src/logit_probe.cpp" -o probe \
        -static-libstdc++ -static-libgcc -Wl,--wrap=llama_get_logits_ith \
        build/src/libllama.a "${libs[@]}"
    sha256sum probe
fi
bash "$src/build_graph.sh"
