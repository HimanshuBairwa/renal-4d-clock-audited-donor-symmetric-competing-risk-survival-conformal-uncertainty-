#!/usr/bin/env bash
# Run on an institution-approved Linux host with a local, unsynced STAR workspace.
set -euo pipefail
umask 077
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
python=${A100_PYTHON:-python3}

case ${1:-} in
    check)
        exec "$python" -I -B "$here/run_v7.py" --mode smoke --device cuda --bf16
        ;;
    train|render)
        : "${PAN_OPTN_WORK:?Set an approved absolute private work root on this host}"
        : "${A100_RUN_ID:?Set a UTC run ID, e.g. date -u +%Y%m%dT%H%M%SZ}"
        if [[ $PAN_OPTN_WORK != /* || ! $A100_RUN_ID =~ ^[0-9]{8}T[0-9]{6}Z(-[A-Za-z0-9_-]+)?$ ]]; then
            printf '%s\n' 'Expected an absolute private root and a UTC run identifier' >&2
            exit 2
        fi
        export PAN_OPTN_WORK
        run="$PAN_OPTN_WORK/v7-sota/$A100_RUN_ID"
        if [[ $1 == render ]]; then
            exec "$python" -I -B "$here/v8_publication_suite.py" render-a100 --approved-run "$run"
        fi
        : "${A100_V6_CACHE:?Set the approved read-only v6 cache}"
        : "${A100_AUDIT_ZIP:?Set the approved audit ZIP}"
        : "${A100_STAR_ZIP_1:?Set approved STAR archive 1}"
        : "${A100_STAR_ZIP_2:?Set approved STAR archive 2}"
        : "${A100_STAR_ZIP_3:?Set approved STAR archive 3}"
        : "${A100_STAR_ZIP_4:?Set approved STAR archive 4}"
        exec "$python" -I -B "$here/run_v7.py" --mode train_a100 --device cuda --bf16 --seeds 5 --no-public --renal-only \
            --work-dir "$run" --v6-cache "$A100_V6_CACHE" --audit-zip "$A100_AUDIT_ZIP" \
            --star-archives "$A100_STAR_ZIP_1" "$A100_STAR_ZIP_2" "$A100_STAR_ZIP_3" "$A100_STAR_ZIP_4"
        ;;
    *)
        printf '%s\n' 'Usage: bash launch_a100_renal.sh check|train|render' >&2
        exit 2
        ;;
esac
