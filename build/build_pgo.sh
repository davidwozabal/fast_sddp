#!/usr/bin/env bash
# Profile-guided build of the Python extension in place (python/fast_sddp), with a fresh profile.
#
# setup.py makes profile-guided builds by default (FSDDP_PGO=auto, docs/dev/BUILDING.md, section 1):
# an instrumented build of the extension and of Coin-OR, the workload build/pgo_workload.py on it,
# llvm-profdata merge into build/pgo/auto-<key>.profdata, then the optimized build; later builds
# of the same sources, compiler and settings reuse the profile. This script removes the profiles
# and requires the profile-guided build (FSDDP_PGO=on: a missing clang, llvm-profdata or numpy
# stops it instead of building without a profile).
#
# Usage (from any directory):
#   bash build/build_pgo.sh
#
# Environment variables (optional): PYTHON (default python3); those of setup.py and
# build/build_coin_unix.sh, for example FSDDP_NATIVE=1, COIN_VARIANT, COIN_SRC_DIR, COIN_OFFLINE,
# LLVM_PROFDATA.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
cd "$REPO_ROOT"
rm -rf build/pgo
START=$SECONDS
FSDDP_PGO=on "$PYTHON" setup.py build_ext --inplace
echo "=== done in $(( SECONDS - START )) s; profile: $(ls build/pgo/auto-*.profdata)"
