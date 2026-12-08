#!/bin/zsh
set -euo pipefail
source_dir=${0:A:h}
repo=${source_dir:h:h:h}
output=${1:A}
mkdir "$output"
cd "$repo"
{
  git rev-parse HEAD
  git status --short
  xcrun -sdk macosx clang++ --version
} > "$output/build-environment.log"
python3 "$source_dir/prepare.py" "$repo" "$output"
xcrun -sdk macosx clang++ -std=c++20 -O3 -Wall -Wextra -Werror \
  -Iruntime -Iruntime/model -mmacosx-version-min=26.4 -DSPLASH_RUNTIME_INSTRUMENTATION=1 \
  -c "$output/RuntimeT2.cpp" -o "$output/runtime.o"
xcrun -sdk macosx clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
  -Iruntime -Idev -mmacosx-version-min=26.4 -fobjc-arc "$output/ProfileT2.mm" \
  build/engine/metal/MetalBackendInstrumented.o "$output/runtime.o" build/engine/libsplash.a \
  -framework Foundation -framework Metal -framework IOKit -framework IOSurface -framework Accelerate \
  -o "$output/profile"
shasum -a 256 "$output/profile" "$output/RuntimeT2.cpp" "$output/ProfileT2.mm" \
  build/engine/libsplash.a build/splash.metallib "$source_dir"/prompts/*.tokens > "$output/sha256.txt"
cp build/splash.metallib "$output/splash.metallib"
