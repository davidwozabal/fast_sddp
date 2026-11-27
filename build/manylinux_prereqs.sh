#!/usr/bin/env bash
# Prepares a manylinux container for the fast-sddp wheel build (cibuildwheel before-all on Linux).
#
# The extension links libstdc++ statically when it uses mimalloc (see src/mimalloc_override.cpp
# and docs/dev/BUILDING.md, "Performance-relevant build choices"), so the compiler needs a
# libstdc++.a. The manylinux_2_28 images (AlmaLinux 8, GCC toolset) may lack it; the system
# package libstdc++-static provides it (in the PowerTools repository on AlmaLinux 8). Installation
# failures are not fatal here: setup.py checks for libstdc++.a and stops with a clear message.
#
# Untested: written without access to a manylinux container; check the first CI run.

set -uo pipefail

CXX_BIN="${CXX:-g++}"
have_static() {
    local f
    f=$("$CXX_BIN" -print-file-name=libstdc++.a 2>/dev/null) || return 1
    [ "${f#/}" != "$f" ] && [ -e "$f" ]
}

if have_static; then
    echo "libstdc++.a: $("$CXX_BIN" -print-file-name=libstdc++.a)"
    exit 0
fi

# The images name the active GCC toolset root in DEVTOOLSET_ROOTPATH (/opt/rh/<toolset>/root).
TOOLSET=""
if [ -n "${DEVTOOLSET_ROOTPATH:-}" ]; then
    TOOLSET=$(basename "$(dirname "$DEVTOOLSET_ROOTPATH")")
fi

if command -v dnf >/dev/null 2>&1; then
    { [ -n "$TOOLSET" ] && dnf -y install "$TOOLSET-libstdc++-devel" && have_static; } \
        || dnf -y install libstdc++-static \
        || dnf -y --enablerepo=powertools install libstdc++-static \
        || dnf -y --enablerepo=crb install libstdc++-static \
        || true
elif command -v yum >/dev/null 2>&1; then
    yum -y install libstdc++-static || true
fi

if have_static; then
    echo "libstdc++.a: $("$CXX_BIN" -print-file-name=libstdc++.a)"
else
    echo "warning: no static libstdc++ for $CXX_BIN; a mimalloc build of the extension will fail" >&2
fi
