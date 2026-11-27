#!/usr/bin/env bash
# Builds CoinUtils and Clp as optimized static libraries (macOS and Linux) and installs them into a
# prefix. fast-sddp links these archives statically, so the extension module and the C++ binaries
# have no run-time dependency on Coin-OR. The versions are pinned in build/coin_versions.txt. The
# Makefile, setup.py and CMakeLists.txt run this script themselves when no COIN_PREFIX is given.
#
# Usage:
#   bash build/build_coin_unix.sh [options] [prefix]
#
#   prefix          install prefix. Default: $COIN_PREFIX, else the repository-local prefix of
#                   these settings, <COIN_ROOT>/<variant>-<tuning>-<key>, where <tuning> is
#                   "native" or "portable" (plus "-lto", "-pgogen" or "-pgo" for those variants)
#                   and <key> a hash of the stamp text (versions, compiler, flags, a hash of this
#                   script).
#   --print-prefix  print the prefix and exit (nothing is built)
#   --print-name    print the last path component of the repository-local prefix and exit
#   --print-stamp   print the stamp text of these settings and exit
#   --force         rebuild even if the prefix holds this build, and replace a Coin-OR
#                   installation that was not made by this script (same as COIN_REBUILD=1)
#
# Environment variables (all optional):
#   COIN_VARIANT    variant of build/coin_versions.txt (default: the variant on its "default" line)
#   COINUTILS_REF, CLP_REF
#                   override the refs of the variant: a release tag (releases/2.11.13) or a full
#                   commit hash. The prefix name then starts with "custom".
#   COIN_SRC_DIR    local sources, searched before any download: a tarball <Repo>-<ref>.tar.gz
#                   (the ref with "/" replaced by "-", as in .coin/src), or a directory <Repo>/
#                   that is either a git clone holding the ref (exported with "git archive", so
#                   uncommitted changes and build files in the clone do not matter) or an
#                   unpacked source tree
#   COINUTILS_SRC, CLP_SRC
#                   the source of one package (tarball, git clone or source tree); an error if
#                   it cannot provide the ref
#   COIN_OFFLINE=1  never download; stop if a source is not available locally
#   COIN_ROOT       directory of the repository-local prefixes and of the download cache
#                   <COIN_ROOT>/src (default: .coin in the repository)
#   COIN_WORK_DIR   directory for sources, build trees and the build log (default: a temporary
#                   directory, removed after a successful build); must not contain spaces
#   CC, CXX         compilers (default cc and c++)
#   NATIVE=1        tune for the build machine (-mcpu=native on arm64, -march=native otherwise).
#                   Never for wheels or binaries that run on other machines.
#   EXTRA_FLAGS     further compiler flags for C and C++ (for example -arch x86_64)
#   COIN_LTO=1      clang only: compile Coin-OR to ThinLTO bitcode (-flto=thin), so that the link
#                   of the extension or a test binary optimizes across Clp and fast-sddp
#   COIN_PGO        clang only: "generate" instruments Coin-OR (-fprofile-instr-generate);
#                   "use:<file.profdata>" optimizes with a merged profile (-fprofile-instr-use).
#                   build/build_pgo.sh runs the whole profile-guided build.
#   COIN_VERBOSE=1  show the full compiler output (it always goes to the build log)
#   JOBS            parallel make jobs (default: number of CPUs)
#   SUDO            command prefix for writing into the prefix (default: sudo if not writable)
#   COIN_REBUILD=1  as --force
#
# Flags: -O3 -fPIC -DNDEBUG (plus -fno-semantic-interposition with GCC, the tuning above and
# EXTRA_FLAGS). configure always runs with these flags only. Link-time optimization flags never
# reach it (they are refused in CFLAGS, CXXFLAGS and EXTRA_FLAGS): an earlier Coin-OR build with
# -flto among its configure flags produced unoptimized code, and LP solves were about 2.7 times
# slower. The COIN_LTO and COIN_PGO variants add their flags to the compiler commands of the make
# step only. After the build, every compile command in the build log must contain -O3 (and the
# variant's flags); with COIN_LTO a bitcode object is also checked for functions compiled without
# optimization.
# LAPACK, BLAS, zlib, bzlib, readline and the optional third-party packages are disabled, so the
# archives depend only on the C++ runtime and libm.
#
# Layouts: the release tags hold project trees (Clp/Clp/src next to a top-level configure that
# builds every package directory it finds), so the CoinUtils package is placed inside the Clp
# tree and both are configured and built in one pass. The master branches hold one package each
# (src/ at the top); CoinUtils is built and installed first, then Clp against it. Both are
# installed into a staging directory first, then copied into the prefix: headers to
# include/coin (releases) or include/coin-or (master), archives to lib/, the stamp file to
# share/fsddp-coin-stamp. An earlier installation of this script in the prefix is replaced.
#
# Requirements: a C/C++ compiler, make, tar, and curl unless all sources are local (all present
# in the manylinux images and on macOS with the Xcode command line tools); git for COIN_SRC_DIR
# clones.

set -euo pipefail
# Called from make: variables of the calling make (CXXFLAGS=... on its command line, its job
# server) must not reach the Coin-OR makefiles.
unset MAKEFLAGS MFLAGS MAKELEVEL MAKEOVERRIDES

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(dirname "$SCRIPT_DIR")
VERSIONS_FILE="$SCRIPT_DIR/coin_versions.txt"

die() { echo "build_coin_unix.sh: error: $*" >&2; exit 1; }

ACTION=build
PREFIX_ARG=""
while [ $# -gt 0 ]; do
    case "$1" in
        --print-prefix) ACTION=print-prefix ;;
        --print-name)   ACTION=print-name ;;
        --print-stamp)  ACTION=print-stamp ;;
        --force)        COIN_REBUILD=1 ;;
        -h|--help)      sed -n '2,/^$/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 0 ;;
        -*)             die "unknown option $1 (see --help)" ;;
        *)              [ -z "$PREFIX_ARG" ] || die "more than one prefix given"
                        PREFIX_ARG=$1 ;;
    esac
    shift
done

# ------------------------------------------------------------------------------------------------
# Pinned versions
# ------------------------------------------------------------------------------------------------
[ -f "$VERSIONS_FILE" ] || die "$VERSIONS_FILE is missing"

# Prints the fields after the first one of the first non-comment line whose first field is $1.
pin_lookup() {
    awk -v key="$1" '$1 !~ /^#/ && $1 == key { $1 = ""; sub(/^[ \t]+/, ""); print; exit }' \
        "$VERSIONS_FILE"
}

VARIANT=${COIN_VARIANT:-$(pin_lookup default)}
[ -n "$VARIANT" ] || die "no default variant in $VERSIONS_FILE"
PIN=$(pin_lookup "$VARIANT")
[ -n "$PIN" ] && [ "$VARIANT" != default ] || die "variant '$VARIANT' is not in $VERSIONS_FILE"
read -r PIN_COINUTILS PIN_CLP _ <<< "$PIN"
COINUTILS_REF=${COINUTILS_REF:-$PIN_COINUTILS}
CLP_REF=${CLP_REF:-$PIN_CLP}
LABEL=$VARIANT
if [ "$COINUTILS_REF" != "$PIN_COINUTILS" ] || [ "$CLP_REF" != "$PIN_CLP" ]; then
    LABEL=custom
fi
for ref in "$COINUTILS_REF" "$CLP_REF"; do
    [[ "$ref" =~ ^[A-Za-z0-9._/-]+$ ]] || die "invalid ref '$ref'"
done

# ------------------------------------------------------------------------------------------------
# Compiler and flags
# ------------------------------------------------------------------------------------------------
CC=${CC:-cc}
CXX=${CXX:-c++}
NATIVE=${NATIVE:-0}
EXTRA_FLAGS=${EXTRA_FLAGS:-}

# The version line of a compiler, independent of the name it is called by ("gcc version 13.3.0
# (...)" for g++ and c++ alike, "Apple clang version 17.0.0 (...)").
# shellcheck disable=SC2086  # $1 may hold a compiler with arguments
compiler_id() { $1 -v 2>&1 | grep -E '(^| )version [0-9]' | head -n 1; }
CXX_ID=$(compiler_id "$CXX" || true)
[ -n "$CXX_ID" ] || die "the C++ compiler '$CXX' does not run (set CXX)"
IS_GCC=0
IS_CLANG=0
case "$CXX_ID" in
    gcc\ version*) IS_GCC=1 ;;
    *clang\ version*) IS_CLANG=1 ;;
esac

case " ${CFLAGS:-} ${CXXFLAGS:-} ${EXTRA_FLAGS} " in
    *-flto*) die "link-time optimization flags must not reach the Coin-OR configure step (use COIN_LTO=1)" ;;
esac

OPT_FLAGS="-O3 -fPIC -DNDEBUG"
# GCC: with -fPIC it assumes that every global function may be replaced at load time (ELF symbol
# interposition) and then neither inlines nor specializes calls between Coin-OR's own global
# functions. The archives end up inside the extension with their symbols hidden, so nothing can
# interpose them, and -fno-semantic-interposition gives GCC back those optimizations. Clang
# already behaves like this by default.
if [ "$IS_GCC" = 1 ]; then
    OPT_FLAGS="$OPT_FLAGS -fno-semantic-interposition"
fi
TUNING=portable
if [ "$NATIVE" = "1" ]; then
    TUNING=native
    case "$(uname -m)" in
        arm64|aarch64) OPT_FLAGS="$OPT_FLAGS -mcpu=native" ;;
        *)             OPT_FLAGS="$OPT_FLAGS -march=native" ;;
    esac
fi
[ -z "$EXTRA_FLAGS" ] || OPT_FLAGS="$OPT_FLAGS $EXTRA_FLAGS"

hash_stdin() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum | cut -c1-10
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 | cut -c1-10
    else
        cksum | cut -d' ' -f1
    fi
}

# Flags of the make step only (variants); STAMP_EXTRA describes them in the stamp.
MAKE_EXTRA_FLAGS=""
STAMP_EXTRA=""
PGO_PROFILE=""
case "${COIN_LTO:-0}" in
    0|"") ;;
    1|thin)
        [ "$IS_CLANG" = 1 ] || die "COIN_LTO=1 needs clang (the compiler is: $CXX_ID)"
        MAKE_EXTRA_FLAGS="$MAKE_EXTRA_FLAGS -flto=thin"
        STAMP_EXTRA="$STAMP_EXTRA lto=thin"
        TUNING="$TUNING-lto" ;;
    *) die "COIN_LTO must be 0 or 1" ;;
esac
case "${COIN_PGO:-}" in
    "") ;;
    generate)
        [ "$IS_CLANG" = 1 ] || die "COIN_PGO needs clang (the compiler is: $CXX_ID)"
        MAKE_EXTRA_FLAGS="$MAKE_EXTRA_FLAGS -fprofile-instr-generate"
        STAMP_EXTRA="$STAMP_EXTRA pgo=generate"
        TUNING="$TUNING-pgogen" ;;
    use:*)
        [ "$IS_CLANG" = 1 ] || die "COIN_PGO needs clang (the compiler is: $CXX_ID)"
        PGO_PROFILE=${COIN_PGO#use:}
        [ -f "$PGO_PROFILE" ] || die "COIN_PGO: profile $PGO_PROFILE does not exist"
        # The flag is added below, with a copy of the profile in the work directory (whose path
        # has no spaces); the stamp records the profile's hash, not its path.
        STAMP_EXTRA="$STAMP_EXTRA pgo=use:$(hash_stdin < "$PGO_PROFILE")"
        TUNING="$TUNING-pgo" ;;
    *) die "COIN_PGO must be empty, 'generate' or 'use:<file.profdata>'" ;;
esac

# macOS: the archives must not target a newer system than the extension that links them.
if [ "$(uname -s)" = "Darwin" ]; then
    export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-11.0}"
fi

# ------------------------------------------------------------------------------------------------
# Stamp and prefix
# ------------------------------------------------------------------------------------------------
# The stamp records what a prefix holds; an identical request is a no-op (cheap with a cached
# prefix in CI), and its hash names the repository-local prefix. "recipe" is a hash of this
# script, so that a changed configure option or build step gets a new prefix as well.
STAMP_TEXT="CoinUtils=$COINUTILS_REF
Clp=$CLP_REF
compiler=$CXX_ID
system=$(uname -s) $(uname -m)
flags=$OPT_FLAGS${STAMP_EXTRA}
macos=${MACOSX_DEPLOYMENT_TARGET:-}
recipe=$(hash_stdin < "${BASH_SOURCE[0]}")"
KEY=$(printf '%s\n' "$STAMP_TEXT" | hash_stdin)
NAME="$LABEL-$TUNING-$KEY"
COIN_ROOT=${COIN_ROOT:-$REPO_ROOT/.coin}

if [ -n "$PREFIX_ARG" ]; then
    PREFIX=$PREFIX_ARG
elif [ -n "${COIN_PREFIX:-}" ]; then
    PREFIX=$COIN_PREFIX
else
    PREFIX="$COIN_ROOT/$NAME"
fi

case "$ACTION" in
    print-prefix) printf '%s\n' "$PREFIX"; exit 0 ;;
    print-name)   printf '%s\n' "$NAME"; exit 0 ;;
    print-stamp)  printf '%s\n' "$STAMP_TEXT"; exit 0 ;;
esac

case "$PREFIX" in /*) ;; *) PREFIX="$(pwd)/$PREFIX" ;; esac
STAMP="$PREFIX/share/fsddp-coin-stamp"
if [ "${COIN_REBUILD:-0}" != "1" ] && [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$STAMP_TEXT" ] \
        && [ -f "$PREFIX/lib/libClp.a" ] && [ -f "$PREFIX/lib/libCoinUtils.a" ]; then
    echo "Coin-OR $COINUTILS_REF / $CLP_REF already built in $PREFIX; --force rebuilds"
    exit 0
fi
# A Coin-OR installation that this script did not make (no stamp) is never replaced silently.
if [ "${COIN_REBUILD:-0}" != "1" ] && [ ! -f "$STAMP" ] \
        && { [ -e "$PREFIX/lib/libClp.a" ] || [ -e "$PREFIX/include/coin-or" ] || [ -e "$PREFIX/include/coin" ]; }; then
    die "$PREFIX holds a Coin-OR installation that build_coin_unix.sh did not make; give another prefix or replace it with --force"
fi

if [ -z "${JOBS:-}" ]; then
    if command -v nproc >/dev/null 2>&1; then
        JOBS=$(nproc)
    else
        JOBS=$(sysctl -n hw.ncpu 2>/dev/null || echo 4)
    fi
fi

if [ -z "${SUDO+set}" ]; then
    mkdir -p "$PREFIX" 2>/dev/null || true
    if [ -w "$PREFIX" ]; then
        SUDO=""
    else
        SUDO="sudo"
    fi
fi

WORK_IS_TEMP=0
if [ -z "${COIN_WORK_DIR:-}" ]; then
    COIN_WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/fsddp-coin.XXXXXX")
    WORK_IS_TEMP=1
fi
case "$COIN_WORK_DIR" in *" "*) die "COIN_WORK_DIR must not contain spaces: $COIN_WORK_DIR" ;; esac
mkdir -p "$COIN_WORK_DIR"
COIN_WORK_DIR=$(cd "$COIN_WORK_DIR" && pwd)
LOG="$COIN_WORK_DIR/build.log"
: > "$LOG"
if [ -n "$PGO_PROFILE" ]; then
    cp "$PGO_PROFILE" "$COIN_WORK_DIR/coin.profdata"
    MAKE_EXTRA_FLAGS="$MAKE_EXTRA_FLAGS -fprofile-instr-use=$COIN_WORK_DIR/coin.profdata"
fi
SUCCESS=0
finish() {
    if [ "$SUCCESS" = 1 ]; then
        [ "$WORK_IS_TEMP" = 0 ] || rm -rf "$COIN_WORK_DIR"
    else
        echo "build_coin_unix.sh: the build failed; sources, build trees and the log are in $COIN_WORK_DIR" >&2
        if [ -s "$LOG" ]; then
            echo "--- last lines of $LOG:" >&2
            tail -n 40 "$LOG" >&2
        fi
    fi
}
trap finish EXIT

# Downloads go to <COIN_ROOT>/src, where later builds (other flags, other variants) find them.
DOWNLOAD_DIR="$COIN_ROOT/src"
if ! mkdir -p "$DOWNLOAD_DIR" 2>/dev/null || [ ! -w "$DOWNLOAD_DIR" ]; then
    DOWNLOAD_DIR="$COIN_WORK_DIR/downloads"
fi

START=$SECONDS
echo "=== Coin-OR static build"
echo "  variant     $LABEL"
echo "  CoinUtils   $COINUTILS_REF"
echo "  Clp         $CLP_REF"
echo "  prefix      $PREFIX"
echo "  compiler    $CXX ($CXX_ID)"
echo "  flags       $OPT_FLAGS${MAKE_EXTRA_FLAGS:+ (make step:$MAKE_EXTRA_FLAGS)}"
echo "  jobs        $JOBS"
echo "  log         $LOG"

# ------------------------------------------------------------------------------------------------
# Sources
# ------------------------------------------------------------------------------------------------
tarball_name() { printf '%s-%s.tar.gz' "$1" "$(printf '%s' "$2" | tr '/' '-')"; }
is_commit() { [[ "$1" =~ ^[0-9a-f]{40}$ ]]; }

# Release tags: the version in the tree's configure.ac must be the tag's version.
check_version() {
    local repo=$1 ref=$2 tree=$3 want have
    case "$ref" in
        releases/*)
            want=${ref#releases/}
            have=$(sed -n 's/^AC_INIT(\[[^]]*\],\[\([^]]*\)\].*/\1/p' "$tree/configure.ac" 2>/dev/null | head -n 1)
            if [ "$have" != "$want" ]; then
                echo "  $repo: the source has version '${have:-unknown}', not $want" >&2
                return 1
            fi ;;
    esac
}

# Unpacks repository $1 at ref $2 from the local source $3 (tarball, git clone or source tree)
# into the directory $4. Returns 1 if $3 cannot provide the ref.
use_source() {
    local repo=$1 ref=$2 src=$3 dest=$4 rev
    rm -rf "$dest"
    mkdir -p "$dest"
    if [ -f "$src" ]; then
        echo "  $repo $ref: $src"
        tar -xzf "$src" -C "$dest" --strip-components=1 || { echo "  cannot unpack $src" >&2; return 1; }
    elif [ -e "$src/.git" ]; then
        rev=$(git -C "$src" rev-parse --verify --quiet "$ref^{commit}" 2>/dev/null) \
            || rev=$(git -C "$src" rev-parse --verify --quiet "refs/tags/$ref^{commit}" 2>/dev/null) \
            || { echo "  $repo: the clone $src does not contain $ref" >&2; return 1; }
        echo "  $repo $ref: git archive $rev of $src"
        git -C "$src" archive --format=tar "$rev" | tar -xf - -C "$dest"
    elif [ -d "$src" ]; then
        echo "  $repo $ref: source tree $src (used as it is)"
        if is_commit "$ref"; then
            echo "  warning: the commit of a plain source tree cannot be checked" >&2
        fi
        (cd "$src" && tar -cf - .) | tar -xf - -C "$dest"
    else
        return 1
    fi
    check_version "$repo" "$ref" "$dest"
}

download() {
    local repo=$1 ref=$2 out=$3 url
    if is_commit "$ref"; then
        url="https://github.com/coin-or/$repo/archive/$ref.tar.gz"
    else
        url="https://github.com/coin-or/$repo/archive/refs/tags/$ref.tar.gz"
    fi
    echo "  downloading $url"
    command -v curl >/dev/null 2>&1 || die "curl is needed to download $url (or provide the sources, see COIN_SRC_DIR)"
    curl -fsSL --retry 3 -o "$out.part.$$" "$url" || { rm -f "$out.part.$$"; die "download of $url failed"; }
    mv "$out.part.$$" "$out"
}

# Places the source tree of repository $1 at ref $2 in directory $3: explicit source variable,
# then COIN_SRC_DIR, then the download cache, then a download.
get_source() {
    local repo=$1 ref=$2 dest=$3 var explicit cand cached
    var="$(printf '%s' "$repo" | tr '[:lower:]' '[:upper:]')_SRC"
    explicit=${!var:-}
    if [ -n "$explicit" ]; then
        use_source "$repo" "$ref" "$explicit" "$dest" || die "$var=$explicit does not provide $repo $ref"
        return
    fi
    if [ -n "${COIN_SRC_DIR:-}" ]; then
        for cand in "$COIN_SRC_DIR/$(tarball_name "$repo" "$ref")" "$COIN_SRC_DIR/$repo"; do
            [ -e "$cand" ] || continue
            if use_source "$repo" "$ref" "$cand" "$dest"; then
                return
            fi
        done
    fi
    cached="$DOWNLOAD_DIR/$(tarball_name "$repo" "$ref")"
    if [ -f "$cached" ] && use_source "$repo" "$ref" "$cached" "$dest"; then
        return
    fi
    [ "${COIN_OFFLINE:-0}" != "1" ] || die "no local source of $repo $ref (COIN_OFFLINE=1; see COIN_SRC_DIR)"
    download "$repo" "$ref" "$cached"
    use_source "$repo" "$ref" "$cached" "$dest" || die "the download of $repo $ref is not usable"
}

echo
echo ">>> sources"
SRC="$COIN_WORK_DIR/src"
get_source CoinUtils "$COINUTILS_REF" "$SRC/CoinUtils"
get_source Clp "$CLP_REF" "$SRC/Clp"

if [ -f "$SRC/Clp/Clp/src/ClpSimplex.cpp" ] && [ -f "$SRC/CoinUtils/CoinUtils/src/CoinFinite.cpp" ]; then
    LAYOUT=project
elif [ -f "$SRC/Clp/src/ClpSimplex.cpp" ] && [ -f "$SRC/CoinUtils/src/CoinFinite.cpp" ]; then
    LAYOUT=package
else
    die "CoinUtils $COINUTILS_REF and Clp $CLP_REF do not have a known source layout (a release pair or a master pair)"
fi

# ------------------------------------------------------------------------------------------------
# Configure, build, check
# ------------------------------------------------------------------------------------------------
STAGE="$COIN_WORK_DIR/stage"
rm -rf "$STAGE"
CONF_COMMON=(--prefix="$STAGE" --disable-shared --enable-static --disable-dependency-tracking
             CC="$CC" CXX="$CXX" CFLAGS="$OPT_FLAGS" CXXFLAGS="$OPT_FLAGS")
if [ "${COIN_LTO:-0}" != 0 ] && [ "$(uname -s)" != "Darwin" ]; then
    # Archives of bitcode objects need LLVM's archiver for their symbol index (macOS's ar and
    # ranlib read bitcode themselves), of the compiler's LLVM: LLVM_AR and LLVM_RANLIB, else the
    # tools next to the resolved compiler (/usr/lib/llvm-<n>/bin on Debian and Ubuntu, whose PATH
    # may hold only versioned names), else <tool>-<major version> or <tool> on the PATH.
    llvm_tool() {
        local first dir major
        # shellcheck disable=SC2086
        set -- $CXX
        first=$(command -v "$1" 2>/dev/null || true)
        if [ -n "$first" ]; then
            dir=$(dirname "$(readlink -f "$first" 2>/dev/null || printf '%s' "$first")")
            if [ -x "$dir/$TOOL" ]; then printf '%s\n' "$dir/$TOOL"; return; fi
        fi
        # shellcheck disable=SC2086
        major=$($CXX -dumpversion 2>/dev/null | cut -d. -f1)
        if [ -n "$major" ] && command -v "$TOOL-$major" >/dev/null 2>&1; then
            printf '%s\n' "$TOOL-$major"; return
        fi
        command -v "$TOOL" 2>/dev/null || true
    }
    LLVM_AR=${LLVM_AR:-$(TOOL=llvm-ar llvm_tool)}
    LLVM_RANLIB=${LLVM_RANLIB:-$(TOOL=llvm-ranlib llvm_tool)}
    [ -n "$LLVM_AR" ] && [ -n "$LLVM_RANLIB" ] \
        || die "COIN_LTO=1 needs llvm-ar and llvm-ranlib of the compiler's LLVM (next to $CXX, as <tool>-<version> or <tool> on the PATH, or LLVM_AR and LLVM_RANLIB)"
    echo "  archiver    $LLVM_AR"
    CONF_COMMON+=(AR="$LLVM_AR" RANLIB="$LLVM_RANLIB")
fi
MAKE_VARS=(V=1)
if [ -n "$MAKE_EXTRA_FLAGS" ]; then
    # The variant's flags extend the compiler commands; CXXFLAGS of the generated makefiles also
    # carries the packages' own defines (-DCOINUTILS_BUILD, -DCLP_BUILD) and stays as configured.
    MAKE_VARS+=(CC="$CC$MAKE_EXTRA_FLAGS" CXX="$CXX$MAKE_EXTRA_FLAGS")
fi
# pkg-config must not find other Coin-OR or third-party packages on the system.
NO_PC="$COIN_WORK_DIR/no-pkgconfig"
mkdir -p "$NO_PC"

# Runs a command with its output in the log (and on the terminal with COIN_VERBOSE=1).
logged() {
    echo "+ $*" >> "$LOG"
    if [ "${COIN_VERBOSE:-0}" = "1" ]; then
        "$@" 2>&1 | tee -a "$LOG"
    else
        "$@" >> "$LOG" 2>&1
    fi
}

configure_pkg() {
    echo "  configure $1"
    shift
    logged env PKG_CONFIG_PATH= PKG_CONFIG_LIBDIR="$NO_PC" "$@"
}

# The flags the generated makefiles compile with must contain -O3 (guards against the
# unoptimized fallback described above).
check_makefile() {
    local mf
    for mf in "$@"; do
        if ! grep -E '^CXXFLAGS = .*-O3' "$mf" >/dev/null; then
            echo "error: $mf does not compile with -O3:" >&2
            grep -E '^CXXFLAGS = ' "$mf" >&2 || true
            exit 1
        fi
    done
}

build_pkg() {
    echo "  build $1 (make -j$JOBS)"
    logged make -j"$JOBS" "${MAKE_VARS[@]}"
    logged make install "${MAKE_VARS[@]}"
}

DISABLE_COMMON=(--without-lapack --without-glpk --without-asl --without-sample --without-netlib)
echo
echo ">>> build ($LAYOUT layout; output in $LOG)"
if [ "$LAYOUT" = project ]; then
    # The repository root of CoinUtils is a wrapper project; its package directory CoinUtils/ is
    # what Clp's top-level configure expects next to Clp/.
    mv "$SRC/CoinUtils/CoinUtils" "$SRC/Clp/CoinUtils"
    mkdir -p "$SRC/Clp/build"
    cd "$SRC/Clp/build"
    configure_pkg "CoinUtils and Clp" ../configure "${CONF_COMMON[@]}" "${DISABLE_COMMON[@]}" \
        --disable-zlib --disable-bzlib --without-blas --without-mumps \
        --disable-amd-libcheck --disable-cholmod-libcheck
    check_makefile CoinUtils/src/Makefile Clp/src/Makefile
    build_pkg "CoinUtils and Clp"
else
    mkdir -p "$SRC/CoinUtils/build"
    cd "$SRC/CoinUtils/build"
    configure_pkg CoinUtils ../configure "${CONF_COMMON[@]}" "${DISABLE_COMMON[@]}" \
        --disable-zlib --disable-bzlib --disable-readline
    check_makefile src/Makefile
    build_pkg CoinUtils
    mkdir -p "$SRC/Clp/build"
    cd "$SRC/Clp/build"
    configure_pkg Clp ../configure "${CONF_COMMON[@]}" \
        --disable-readline --without-osi --without-ositests --without-sample --without-netlib \
        --without-glpk --without-amd --without-cholmod --without-mumps \
        --with-coinutils-lflags="-L$STAGE/lib -lCoinUtils" \
        --with-coinutils-cflags="-I$STAGE/include/coin-or"
    check_makefile src/Makefile
    build_pkg Clp
fi
cd "$COIN_WORK_DIR"

# Every compile command of the build must carry -O3 and the flags of the variant.
COMPILES=$(grep -E '(--mode=compile|libtool: compile:).* -c .*\.cpp' "$LOG" || true)
N_COMPILES=$(printf '%s\n' "$COMPILES" | grep -c . || true)
[ "$N_COMPILES" -ge 50 ] || die "found only $N_COMPILES compile commands in $LOG"
for flag in -O3 $MAKE_EXTRA_FLAGS; do
    MISSING=$(printf '%s\n' "$COMPILES" | grep -cvF -- " $flag" || true)
    [ "$MISSING" = 0 ] || die "$MISSING of $N_COMPILES compile commands lack $flag (see $LOG)"
done
echo "  checked: $N_COMPILES compile commands with -O3${MAKE_EXTRA_FLAGS:+ and$MAKE_EXTRA_FLAGS}"

[ -f "$STAGE/lib/libClp.a" ] && [ -f "$STAGE/lib/libCoinUtils.a" ] || die "the build installed no libClp.a / libCoinUtils.a"

# ThinLTO: an archive member must be bitcode without functions marked "optnone" (the attribute
# clang puts on every function compiled at -O0). One function is exempt: with profile
# instrumentation (COIN_PGO=generate) Apple's clang defines the hook __llvm_profile_runtime_user
# in every object, always optnone, whatever the optimization level.
if [ -n "${COIN_LTO:-}" ] && [ "${COIN_LTO}" != 0 ]; then
    mkdir -p "$COIN_WORK_DIR/lto-check"
    (cd "$COIN_WORK_DIR/lto-check" && ar x "$STAGE/lib/libClp.a" ClpSimplexDual.o)
    # shellcheck disable=SC2086
    IR=$($CXX -x ir -S -emit-llvm -Xclang -disable-llvm-passes \
        "$COIN_WORK_DIR/lto-check/ClpSimplexDual.o" -o - 2>/dev/null) \
        || die "ClpSimplexDual.o in libClp.a is not LLVM bitcode"
    # The functions defined with an attribute group (#N, the last one in the header of the
    # definition) that holds optnone, without the exempt hook.
    OPTNONE=$(printf '%s\n' "$IR" | awk '
        /^define / {
            name = $0; sub(/^[^@]*@/, "", name); sub(/\(.*/, "", name); gsub(/"/, "", name)
            head = $0; sub(/\{.*/, "", head); group = ""
            while (match(head, /#[0-9]+/)) { group = substr(head, RSTART, RLENGTH); head = substr(head, RSTART + RLENGTH) }
            if (group != "") group_of[name] = group
        }
        /^attributes #[0-9]+ = / && / optnone/ { optnone[$2] = 1 }
        END { for (f in group_of) if ((group_of[f] in optnone) && f != "__llvm_profile_runtime_user") print f }')
    if [ -n "$OPTNONE" ]; then
        die "ClpSimplexDual.o in libClp.a holds unoptimized (optnone) functions: $(printf '%s\n' "$OPTNONE" | head -3 | tr '\n' ' ')"
    fi
    echo "  checked: libClp.a holds optimized bitcode (ClpSimplexDual.o)"
fi

# ------------------------------------------------------------------------------------------------
# Install into the prefix
# ------------------------------------------------------------------------------------------------
# The libtool archives (.la) only describe the staging directory and are not installed; the
# pkg-config files are rewritten for the prefix.
find "$STAGE/lib" -name '*.la' -exec rm -f {} +
for pc in "$STAGE"/lib/pkgconfig/*.pc; do
    [ -f "$pc" ] || continue
    awk -v stage="$STAGE" -v prefix="$PREFIX" \
        '{ while ((i = index($0, stage)) > 0) $0 = substr($0, 1, i - 1) prefix substr($0, i + length(stage)); print }' \
        "$pc" > "$pc.new" && mv "$pc.new" "$pc"
done

# Remove an earlier installation of this script (only its Coin-OR files), so that no stale
# headers (include/coin-or of a master build next to include/coin of a release) remain. The stamp
# says "incomplete" until the copy has finished: such a prefix is rebuilt by the next run.
$SUDO mkdir -p "$PREFIX/share"
printf 'incomplete\n' | $SUDO tee "$STAMP" >/dev/null
$SUDO rm -rf "$PREFIX/include/coin" "$PREFIX/include/coin-or" \
    "$PREFIX"/lib/libClp* "$PREFIX"/lib/libCoinUtils* "$PREFIX"/lib/libOsi* \
    "$PREFIX"/lib/pkgconfig/clp*.pc "$PREFIX"/lib/pkgconfig/coinutils*.pc \
    "$PREFIX"/lib/pkgconfig/osi*.pc "$PREFIX/bin/clp" "$PREFIX/share/coin"
(cd "$STAGE" && tar -cf - .) | $SUDO tar -xf - -C "$PREFIX"
printf '%s\n' "$STAMP_TEXT" | $SUDO tee "$STAMP" >/dev/null
SUCCESS=1

echo
echo "=== Installed in $(( SECONDS - START )) s"
ls -l "$PREFIX"/lib/libClp.a "$PREFIX"/lib/libCoinUtils.a
if [ -d "$PREFIX/include/coin-or" ]; then
    echo "headers: $PREFIX/include/coin-or"
else
    echo "headers: $PREFIX/include/coin"
fi
