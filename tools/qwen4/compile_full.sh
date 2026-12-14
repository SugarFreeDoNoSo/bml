#!/usr/bin/env bash
# Build an offline deployment. Publish only the experts/ subtree to S3.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
[[ $# == 2 ]] || { echo "usage: $0 GGUF_DIRECTORY NEW_OUTPUT_DIRECTORY" >&2; exit 2; }
input=$(cd "$1" && pwd)
mkdir "$2"
out=$(cd "$2" && pwd)
bash "$src/compile_bank.sh" "$input" "$out/experts"
shards=()
while read -r hash name; do
    shards+=("$input/$name")
done < "$src/weights.sha256"
digest=$(sha256sum "$out/experts/manifest.json" | cut -d' ' -f1)
./bmlx-core-compile "$out/core.bmlx" "$digest" "${shards[@]}"
(cd "$out" && sha256sum core.bmlx >core.sha256)
printf '{"workers":%d,"format":"BMLXQ4G1","manifest":"%s"}\n' "${BMLX_WORKERS:-4}" "$digest" > "$out/plan.json"
