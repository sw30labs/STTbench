#!/usr/bin/env bash
#
# start.sh — bootstrap + run the STTbench (transcription_cost_compare) tool.
#
# Ensures a conda environment named "sttbench" exists with the project's
# dependencies installed, then runs the tool. All extra args are forwarded
# to transcription_cost_compare.py, e.g.:
#
#   ./start.sh                          # sweep + plot
#   ./start.sh --input meeting.mp4      # cost a real recording
#   ./start.sh --token-mode --wpm 160   # token-billed mode
#
set -euo pipefail

ENV_NAME="sttbench"
PYTHON_VERSION="3.12"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ_FILE="${SCRIPT_DIR}/requirements.txt"
MAIN_SCRIPT="${SCRIPT_DIR}/transcription_cost_compare.py"

# --- locate conda -----------------------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
    echo "[start] ERROR: conda not found on PATH." >&2
    echo "[start] Install Miniconda/Anaconda first: https://docs.conda.io/en/latest/miniconda.html" >&2
    exit 1
fi

# Make `conda activate` usable inside this non-interactive script.
CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# --- create env if missing --------------------------------------------------
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "[start] conda env '${ENV_NAME}' already exists."
else
    echo "[start] creating conda env '${ENV_NAME}' (python ${PYTHON_VERSION})..."
    conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
fi

# --- activate ---------------------------------------------------------------
echo "[start] activating '${ENV_NAME}'..."
conda activate "${ENV_NAME}"

# --- install requirements ---------------------------------------------------
if [[ -f "${REQ_FILE}" ]]; then
    echo "[start] installing requirements from ${REQ_FILE}..."
    python -m pip install --upgrade pip
    python -m pip install -r "${REQ_FILE}"
else
    echo "[start] WARNING: no requirements.txt found at ${REQ_FILE}; skipping." >&2
fi

# --- warn about ffmpeg (system dependency, not pip) -------------------------
if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "[start] NOTE: ffmpeg not on PATH — needed only to cost a real recording." >&2
    echo "[start]       macOS:  brew install ffmpeg" >&2
    echo "[start]       Ubuntu: sudo apt-get install -y ffmpeg" >&2
fi

# --- run --------------------------------------------------------------------
echo "[start] running transcription_cost_compare.py ..."
exec python "${MAIN_SCRIPT}" "$@"
