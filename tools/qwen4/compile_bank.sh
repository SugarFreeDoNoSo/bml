#!/usr/bin/env bash
# Use a new directory per build. Neither compilation nor sealing needs AWS.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
if [[ $# -ne 2 ]]; then
    echo "usage: $0 GGUF_DIRECTORY NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
input=$(cd "$1" && pwd)
(cd "$input" && sha256sum -c "$src/weights.sha256")
shards=()
while read -r hash name; do
    shards+=("$input/$name")
done < "$src/weights.sha256"
./bmlx-compile "$2" "${shards[@]}"
python3 "$src/s3_artifacts.py" seal "$2" --workers "${BMLX_WORKERS:-4}"
