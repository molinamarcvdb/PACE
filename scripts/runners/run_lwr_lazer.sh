#!/usr/bin/env bash
# Run from the package root of a fresh source snapshot. No existing results
# or sources are reset. Runtime and upstream native build must already exist.
set -euo pipefail

pace_stage=${1:?Usage: bash scripts/runners/run_lwr_lazer_server.sh preflight|study OUTPUT_DIR}
pace_output=${2:?Provide a fresh absolute output directory}
case "$pace_output" in /*) ;; *) printf 'OUTPUT_DIR must be absolute\n' >&2; exit 2 ;; esac
pace_project=${PACE_PROJECT:-<repo>}
pace_python=${PACE_NATIVE_RUNTIME:-$pace_project/native/lazer_demo/.build/runtime/bin/python}
pace_upstream=${PACE_LAZER_ROOT:-$pace_project/native/lazer_demo/.build/upstream}
pace_sage=${PACE_SAGE:-sage}
pace_sizes=${PACE_COMMITTEE_SIZES:-4}
pace_clients=${PACE_CLIENTS:-50,200}
pace_dimensions=${PACE_DIMENSIONS:-1024,10766}
pace_repetitions=${PACE_REPETITIONS:-3}
pace_timeout=${PACE_PHASE_TIMEOUT:-7200}

source /opt/rh/gcc-toolset-13/enable
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
mkdir -p "$pace_output"
pace_log=$pace_output/$pace_stage.log
if [[ -e $pace_log ]]; then
    printf 'Refusing to overwrite %s\n' "$pace_log" >&2
    exit 2
fi
exec > >(tee "$pace_log") 2>&1
printf 'Stage %s, UTC %s\n' "$pace_stage" "$(date -u +%FT%TZ)"
hostname
"$pace_python" --version

case "$pace_stage" in
  preflight)
    "$pace_python" -m unittest discover -s tests -p test_opalwr_seed_proof.py -v
    "$pace_python" -m unittest discover -s tests -p test_opalwr_integration.py -v
    nice -n 10 "$pace_python" scripts/benchmarks/benchmark_lwr_lazer.py --prepare \
      --profiles "$pace_output/profiles" --committee-sizes "$pace_sizes" \
      --lazer-root "$pace_upstream" --sage "$pace_sage" --timeout "$pace_timeout"
    nice -n 10 "$pace_python" -X faulthandler scripts/benchmarks/benchmark_lwr_lazer.py --smoke \
      --profiles "$pace_output/profiles" --committee-sizes 4 --clients 2 --dimensions 64 \
      --noise-std 0 --warmups 0 --repetitions 1 --client-workers 2 \
      --timeout "$pace_timeout" --output "$pace_output/preflight.json"
    ;;
  study)
    test -f "$pace_output/preflight.json"
    nice -n 10 "$pace_python" -X faulthandler scripts/benchmarks/benchmark_lwr_lazer.py \
      --profiles "$pace_output/profiles" --committee-sizes "$pace_sizes" \
      --clients "$pace_clients" --dimensions "$pace_dimensions" \
      --noise-std 1.324 --warmups 1 --repetitions "$pace_repetitions" --client-workers 2 \
      --timeout "$pace_timeout" --output "$pace_output/study.json"
    ;;
  *) printf 'Unknown stage: %s\n' "$pace_stage" >&2; exit 2 ;;
esac
printf 'Completed %s, UTC %s\n' "$pace_stage" "$(date -u +%FT%TZ)"
