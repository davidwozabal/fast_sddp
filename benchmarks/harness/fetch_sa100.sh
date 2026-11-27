#!/usr/bin/env bash
# Fetches MSPPy's Markov chain SA100 of the Brazilian hydro-thermal example (Ding, Ahmed and Shapiro; MSPPy,
# BSD 3-Clause, https://github.com/lingquant/msppy, commit bdb10ef7, doc/source/examples/hydro_thermal/data/
# SA100: Markov_states_<t>.csv and transition_matrix_<t>.csv, 120 stages, 100 states per stage after the
# root, about 23 MB) into $BENCH_DATA/msppy_sa100/ (not committed), by a sparse git checkout of that commit.
# The case brazil_sa100 (cases/brazil_sa100.py) reads it from there.
# Usage: harness/fetch_sa100.sh   Env: BENCH_DATA (default benchmarks/data)
set -e
BENCH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DEST=${BENCH_DATA:-$BENCH/data}/msppy_sa100
COMMIT=bdb10ef7a674a673d7838c3efc7ec58c33e431aa
FOLDER=doc/source/examples/hydro_thermal/data/SA100
if [ -f "$DEST/transition_matrix_119.csv" ]; then echo "already there: $DEST"; exit 0; fi
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
git clone -q --filter=blob:none --no-checkout https://github.com/lingquant/msppy.git "$TMP/msppy"
git -C "$TMP/msppy" sparse-checkout set --no-cone "/$FOLDER/"
git -C "$TMP/msppy" checkout -q "$COMMIT"
mkdir -p "$DEST"
cp "$TMP/msppy/$FOLDER"/*.csv "$DEST/"
echo "$COMMIT $FOLDER" > "$DEST/SOURCE"
echo "fetched $(ls "$DEST"/*.csv | wc -l | tr -d ' ') files to $DEST"
