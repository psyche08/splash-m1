#!/bin/zsh
set -euo pipefail
set -o noclobber
source_dir=${0:A:h}
output=${1:A}
weights=${2:A}
files=()
for kind in code prose steps think prose_zh ctx_short ctx_long; do
  files+=("$source_dir/prompts/$kind.tokens")
done
{
  date -Iseconds
  sw_vers
  sysctl -n machdep.cpu.brand_string
  shasum -a 256 "$weights/model.json" "$output/profile" "$output/splash.metallib"
} > "$output/environment.log"
"$output/profile" "$output/splash.metallib" "$weights" --verify-rows all --activations bf16 \
  --kv-format int8 --ple-memory 215M --prompt-tokens 4096 --answer-tokens 160 --cycles 160 \
  --widths 1 --attribute off --prompt "${(j:,:)files}" > "$output/cycles.log" 2> "$output/driver.log"
python3 "$source_dir/replay.py" "$output"
