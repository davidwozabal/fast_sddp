#!/usr/bin/env bash
# Julia with the benchmark project. Usage: sddpjl/jl.sh <threads> <script> <args...>
# Env: JULIA (default: julia on PATH; the results were made with Julia 1.12.7), JULIA_PROJECT (default:
#      this directory, whose Project.toml / Manifest.toml pin SDDP.jl and its solvers), JULIA_DEPOT_PATH
#      (Julia's own; optional).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
th=$1; shift
exec "${JULIA:-julia}" --project="${JULIA_PROJECT:-$HERE}" --threads="$th" "$@"
