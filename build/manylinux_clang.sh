#!/usr/bin/env bash
# Prepares a manylinux container for the fastest wheel build (cibuildwheel before-all on Linux):
# clang and clang++ (the compiler of the extension and of Coin-OR), llvm-profdata of the same LLVM
# (profile-guided optimization) and lld (the ThinLTO links: the bitcode archives of Coin-OR and the
# extension's objects, also without the gold plugin). The manylinux_2_28 images (AlmaLinux 8) have
# them in AppStream as clang, llvm and lld. setup.py runs with FSDDP_PGO=on in the wheel builds,
# so a missing tool stops the build instead of producing slower wheels.

set -euo pipefail

if command -v dnf >/dev/null 2>&1; then
    dnf -y install clang llvm lld
elif command -v yum >/dev/null 2>&1; then
    yum -y install clang llvm lld
else
    echo "manylinux_clang.sh: no dnf or yum in this image" >&2
    exit 1
fi

clang++ --version
command -v llvm-profdata
ld.lld --version
