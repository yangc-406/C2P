#!/bin/bash
# Usage:
#   bash run_and_evaluate.sh hotpotqa                       # config name
#   bash run_and_evaluate.sh /absolute/path/to/config.json  # absolute path

set -e

CONFIG_ARG=${1:?Please provide config name or absolute path to config.json}
shift
RESUME_DIR=""
EXPECT_RESUME_DIR=0
for arg in "$@"; do
    if [ "${EXPECT_RESUME_DIR}" = "1" ]; then
        RESUME_DIR="${arg}"
        EXPECT_RESUME_DIR=0
        continue
    fi
    case "${arg}" in
        --resume_dir)
            EXPECT_RESUME_DIR=1
            ;;
        --resume_dir=*)
            RESUME_DIR="${arg#--resume_dir=}"
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Resolve config file path (same logic as main.py)
if [ -f "${CONFIG_ARG}" ]; then
    CONFIG_FILE="${CONFIG_ARG}"
elif [ -f "${SCRIPT_DIR}/config/${CONFIG_ARG}/config.json" ]; then
    CONFIG_FILE="${SCRIPT_DIR}/config/${CONFIG_ARG}/config.json"
elif [ -f "${SCRIPT_DIR}/../config/${CONFIG_ARG}/config.json" ]; then
    CONFIG_FILE="${SCRIPT_DIR}/../config/${CONFIG_ARG}/config.json"
else
    echo "Config file not found for: ${CONFIG_ARG}"
    exit 1
fi
OUTPUT_DIR=$(python3 -c "import json, os; cfg=json.load(open('${CONFIG_FILE}')); out=cfg['output_dir']; print(out if os.path.isabs(out) else os.path.abspath(os.path.join('${SCRIPT_DIR}', out)))")

# Run main.py (pass the same argument, main.py handles both formats)
echo "=== Running main.py with config: ${CONFIG_ARG} ==="
python3 "${SCRIPT_DIR}/main.py" -c "${CONFIG_ARG}" "$@"

# Find the newest purely-numeric subdirectory (avoid delta0.01 etc.)
if [ -n "${RESUME_DIR}" ]; then
    RESULT_DIR="${RESUME_DIR}"
else
    AFTER=$(ls "${OUTPUT_DIR}" | grep -E '^[0-9]+$' | sort -n | tail -1)
    if [ -z "${AFTER}" ]; then
        echo "No numeric subdirectory found in ${OUTPUT_DIR}"
        exit 1
    fi
    RESULT_DIR="${OUTPUT_DIR}/${AFTER}"
fi

echo "=== main.py finished. Output dir: ${RESULT_DIR} ==="

# Run evaluate
echo "=== Running evaluate_.py on ${RESULT_DIR} ==="
python3 "${SCRIPT_DIR}/evaluate_.py" --dir "${RESULT_DIR}"

echo "=== Done. Results saved to ${RESULT_DIR}/result.tsv ==="
