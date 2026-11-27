#!/usr/bin/env bash
# Builds the StOpt SDDP runner (stopt_sddp.cpp) against a StOpt build. Usage: stopt/build.sh
# Env: STOPT_SRC   StOpt source tree (headers, geners-1.11.0/), required
#      STOPT_BUILD StOpt build directory (lib/libStOpt.so or .dylib, lib/libgeners.so or .dylib), required
#      STOPT_BIN   the runner executable to write (default benchmarks/stopt/build/stopt_sddp)
#      CXX         C++ compiler (default g++, on macOS clang++)
#      COIN_PREFIX a Clp/CoinUtils installation (include/coin, lib/libClp.a, lib/libCoinUtils.a), linked
#                  statically (default: the system's, -lClp -lCoinUtils with headers in /usr/include/coin)
#      EIGEN_INCLUDE  Eigen 3.4 headers (default /usr/include/eigen3, on macOS Homebrew's eigen@3)
# Linux: Eigen, Clp/CoinUtils, Boost and nlohmann-json come from the system (Ubuntu packages, see README.md).
# macOS: Boost, nlohmann-json, eigen@3 and libomp from Homebrew, Clp from COIN_PREFIX (see README.md).
# The StOpt revision (git short hash of STOPT_SRC) is compiled in and written to every result ("version").
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${STOPT_SRC:?set STOPT_SRC to the StOpt source tree}"
: "${STOPT_BUILD:?set STOPT_BUILD to the StOpt build directory}"
BIN=${STOPT_BIN:-$HERE/build/stopt_sddp}
mkdir -p "$(dirname "$BIN")"
GIT=$(git -C "$STOPT_SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)
if [ "$(uname)" = Darwin ]; then
    BREW=$(brew --prefix)
    CXX=${CXX:-clang++}
    EIGEN_INCLUDE=${EIGEN_INCLUDE:-$(brew --prefix eigen@3)/include/eigen3}
    OMP=$(brew --prefix libomp)
    OMP_CFLAGS=(-Xpreprocessor -fopenmp -isystem "$OMP/include")
    OMP_LIBS=(-L"$OMP/lib" -lomp)
    SYS_INC=(-isystem "$BREW/include")
    SYS_LIB=(-L"$BREW/lib")
else
    CXX=${CXX:-g++}
    EIGEN_INCLUDE=${EIGEN_INCLUDE:-/usr/include/eigen3}
    OMP_CFLAGS=(-fopenmp)
    OMP_LIBS=(-fopenmp)
    SYS_INC=()
    SYS_LIB=()
fi
if [ -n "$COIN_PREFIX" ]; then
    COIN_INC=(-isystem "$COIN_PREFIX/include/coin")
    COIN_LIBS=("$COIN_PREFIX/lib/libClp.a" "$COIN_PREFIX/lib/libCoinUtils.a")
else
    COIN_INC=(-isystem /usr/include/coin)
    COIN_LIBS=(-lClp -lCoinUtils)
fi
"$CXX" -std=c++17 -O2 -DNDEBUG -DSTOPT_GIT="\"$GIT\"" -DBOOST_DISABLE_ASSERTS "${OMP_CFLAGS[@]}" -Wall -Wno-sign-compare \
    -Wno-unused-parameter \
    -I"$STOPT_SRC" -I"$STOPT_SRC/geners-1.11.0" -isystem "$EIGEN_INCLUDE" "${COIN_INC[@]}" "${SYS_INC[@]}" \
    "$HERE/stopt_sddp.cpp" -o "$BIN.new" \
    -L"$STOPT_BUILD/lib" -Wl,-rpath,"$STOPT_BUILD/lib" -lStOpt -lgeners "${SYS_LIB[@]}" \
    "${COIN_LIBS[@]}" -lboost_timer -lboost_chrono -lboost_serialization -lz -lbz2 "${OMP_LIBS[@]}"
mv -f "$BIN.new" "$BIN"   # atomic replace (running processes keep the old inode)
echo "built $BIN (StOpt $GIT)"
