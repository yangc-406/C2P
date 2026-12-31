#!/bin/bash
# Usage:
#   bash run_all.sh                        # run all datasets under config/
#   bash run_all.sh hotpotqa 2wiki         # run specified datasets only

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Determine dataset list
if [ $# -gt 0 ]; then
    DATASETS=("$@")
else
    DATASETS=()
    for d in "${SCRIPT_DIR}"/config/*/; do
        name=$(basename "$d")
        [ -f "$d/config.json" ] && DATASETS+=("$name")
    done
fi

if [ ${#DATASETS[@]} -eq 0 ]; then
    echo "No datasets found."
    exit 1
fi

echo "=========================================="
echo "  Datasets to run: ${DATASETS[*]}"
echo "=========================================="

declare -A STATUS
FAILED=0

for ds in "${DATASETS[@]}"; do
    echo ""
    echo ">>>>>>>>>> Starting dataset: ${ds} <<<<<<<<<<"
    if bash "${SCRIPT_DIR}/run_and_evaluate.sh" "$ds"; then
        STATUS[$ds]="SUCCESS"
    else
        STATUS[$ds]="FAILED (exit $?)"
        FAILED=$((FAILED + 1))
    fi
    echo "<<<<<<<<<< Finished dataset: ${ds} >>>>>>>>>>"
done

# Summary
echo ""
echo "=========================================="
echo "  Summary"
echo "=========================================="
for ds in "${DATASETS[@]}"; do
    printf "  %-20s %s\n" "$ds" "${STATUS[$ds]}"
done
echo "=========================================="

if [ $FAILED -gt 0 ]; then
    echo "  ${FAILED}/${#DATASETS[@]} dataset(s) FAILED."
    exit 1
else
    echo "  All ${#DATASETS[@]} dataset(s) succeeded."
    exit 0
fi
