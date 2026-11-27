#!/usr/bin/env bash
# Builds mimalloc (pinned release) for the fast-sddp extension on macOS and Linux and installs it
# into a prefix. setup.py uses it when FSDDP_MIMALLOC names that prefix.
#
# Usage:
#   bash build/build_mimalloc_unix.sh [prefix]
#
# Environment variables (all optional):
#   MIMALLOC_PREFIX   install prefix if no argument is given (default: $COIN_PREFIX/mimalloc when
#                     COIN_PREFIX is set, else <COIN_ROOT>/mimalloc, i.e. .coin/mimalloc in the
#                     repository; the Makefile looks there too)
#   MIMALLOC_TAG      release tag (default v3.4.5, the version Homebrew shipped when this was
#                     written)
#   MIMALLOC_WORK_DIR directory for sources and build tree (default: a fresh temporary directory)
#   JOBS              parallel build jobs (default: number of CPUs)
#   MIMALLOC_REBUILD=1  rebuild even if the prefix already holds this exact build
#
# What is built depends on the platform, because the C++ runtime is shared differently:
#
# * macOS: one object file lib/mimalloc.o with MI_OVERRIDE=ON, the configuration of Homebrew's
#   mimalloc. Linked into the extension, it defines operator new/delete for the extension and, when
#   the extension is loaded, registers mimalloc as the default malloc zone of the process. libc++ is
#   a shared library on macOS whose exported template instances (std::string growth, to_string,
#   streams) allocate with its own operator new, i.e. with malloc; with the zone override that
#   malloc is mimalloc too, so memory can be freed on either side.
# * Linux: a static library lib/libmimalloc.a with MI_OVERRIDE=OFF: it defines only the mi_*
#   functions, never malloc/free. setup.py compiles src/mimalloc_override.cpp (operator new/delete
#   on top of mi_new/mi_free) into the extension, links libstdc++ statically and keeps every symbol
#   but the module's init function local, so the replacement applies to the extension's own C++
#   code only and Python's allocator and other extensions are untouched (docs/dev/BUILDING.md,
#   "Performance-relevant build choices"). Thread-local storage uses the local-dynamic model,
#   which works in a library loaded with dlopen (initial-exec, mimalloc's default, takes a slot
#   of the static TLS block that may already be exhausted when Python loads the module).
#   Architecture-specific code generation is switched off (mimalloc enables -march=armv8.1-a on
#   arm64 by default, which would crash on ARMv8.0 machines such as the Raspberry Pi 4 or
#   first-generation Graviton).
#
# Requirements: a C compiler, CMake 3.18+, curl, tar.

set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -n "${COIN_PREFIX:-}" ]; then
    DEFAULT_PREFIX="$COIN_PREFIX/mimalloc"
else
    DEFAULT_PREFIX="${COIN_ROOT:-$REPO_ROOT/.coin}/mimalloc"
fi
PREFIX="${1:-${MIMALLOC_PREFIX:-$DEFAULT_PREFIX}}"
MIMALLOC_TAG="${MIMALLOC_TAG:-v3.4.5}"

if [ -z "${JOBS:-}" ]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS=$(nproc)
    else
        JOBS=$(sysctl -n hw.ncpu 2>/dev/null || echo 4)
    fi
fi

COMMON=(
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_INSTALL_PREFIX="$PREFIX"
    -DCMAKE_INSTALL_LIBDIR=lib
    -DMI_INSTALL_TOPLEVEL=ON
    -DMI_BUILD_SHARED=OFF
    -DMI_BUILD_TESTS=OFF
)
case "$(uname -s)" in
    Darwin)
        export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-11.0}"
        KIND="object-override"
        CONFIG=(-DMI_OVERRIDE=ON -DMI_BUILD_OBJECT=ON -DMI_BUILD_STATIC=ON
                -DCMAKE_OSX_ARCHITECTURES="$(uname -m)")
        ;;
    *)
        KIND="static-no-override"
        CONFIG=(-DMI_OVERRIDE=OFF -DMI_BUILD_OBJECT=OFF -DMI_BUILD_STATIC=ON
                -DMI_LOCAL_DYNAMIC_TLS=ON -DMI_NO_OPT_ARCH=ON)
        ;;
esac

# The stamp makes an identical second request a no-op (cheap with a cached prefix in CI).
STAMP="$PREFIX/share/fsddp-mimalloc-stamp"
STAMP_TEXT="mimalloc=$MIMALLOC_TAG kind=$KIND macos=${MACOSX_DEPLOYMENT_TARGET:-}"
if [ "${MIMALLOC_REBUILD:-0}" != "1" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$STAMP_TEXT" ]; then
    echo "mimalloc already built in $PREFIX ($STAMP_TEXT); MIMALLOC_REBUILD=1 rebuilds"
    exit 0
fi

if [ -z "${MIMALLOC_WORK_DIR:-}" ]; then
    MIMALLOC_WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/fsddp-mimalloc.XXXXXX")
    trap 'rm -rf "$MIMALLOC_WORK_DIR"' EXIT
fi
mkdir -p "$MIMALLOC_WORK_DIR"

echo "=== mimalloc build"
echo "  release   $MIMALLOC_TAG"
echo "  kind      $KIND"
echo "  prefix    $PREFIX"
echo "  work dir  $MIMALLOC_WORK_DIR"

SRC="$MIMALLOC_WORK_DIR/mimalloc"
rm -rf "$SRC" "$MIMALLOC_WORK_DIR/build"
mkdir -p "$SRC"
curl -fsSL --retry 3 "https://github.com/microsoft/mimalloc/archive/refs/tags/$MIMALLOC_TAG.tar.gz" \
    | tar -xz -C "$SRC" --strip-components=1

cmake -S "$SRC" -B "$MIMALLOC_WORK_DIR/build" "${COMMON[@]}" "${CONFIG[@]}"
cmake --build "$MIMALLOC_WORK_DIR/build" --parallel "$JOBS"
rm -rf "$PREFIX/include/mimalloc"*.h "$PREFIX/lib/libmimalloc"* "$PREFIX/lib/mimalloc.o" "$PREFIX/lib/cmake/mimalloc"
cmake --install "$MIMALLOC_WORK_DIR/build"
mkdir -p "$PREFIX/share"
echo "$STAMP_TEXT" > "$STAMP"

echo
echo "=== Installed into $PREFIX"
ls -l "$PREFIX/lib/"
