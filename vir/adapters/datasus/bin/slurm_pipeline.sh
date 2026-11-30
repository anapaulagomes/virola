#!/bin/bash
#SBATCH --job-name=virola_pipeline
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=YOUR_EMAIL@example.com
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=72:00:00
#SBATCH --output=logs/pipeline_%j.out
#SBATCH --error=logs/pipeline_%j.err

# Usage (from the repo root; Slurm does not create the log directory):
#   mkdir -p logs
#   sbatch vir/adapters/datasus/bin/slurm_pipeline.sh
#   sbatch --export=ALL,EXTRA_ARGS="--skip-clean" vir/adapters/datasus/bin/slurm_pipeline.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# sbatch runs a spooled copy of this script, so BASH_SOURCE does not point at the repo;
# submit from the repo root and SLURM_SUBMIT_DIR is the project root.
PROJ_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../../../.." && pwd)}"
CITIES_FILE="$PROJ_ROOT/vir/adapters/datasus/bin/cities.txt"

export NUMBER_OF_THREADS="${SLURM_CPUS_PER_TASK:-16}"

mkdir -p "$PROJ_ROOT/logs"

cd "$PROJ_ROOT"

# Under Slurm, run on node-local scratch: see slurm_workdir.sh.
source "$PROJ_ROOT/vir/adapters/datasus/bin/slurm_workdir.sh"
slurm_load_env
slurm_workdir_enter

# `vir pipeline run` reads terminologies and embeddings from virola.db, the raw export from
# RAW_DATA_DIR (left on the shared filesystem) and, with --skip-clean, the cleaned interim files.
slurm_workdir_stage_in virola.db virola.db.wal
if [[ " ${EXTRA_ARGS:-} " == *" --skip-clean "* ]]; then
    slurm_workdir_stage_in "interim/cleaned_*.parquet"
else
    slurm_workdir_stage_out "interim/cleaned_*.parquet"
fi
# It writes runs to virola.db plus their per-record parquet in runs/, and the prepared datasets
# that `vir validate ablation` reads later.
slurm_workdir_stage_out virola.db virola.db.wal runs "processed/prepared_*.parquet" outputs

echo "========================================================"
echo "Job:     ${SLURM_JOB_ID:-local}"
echo "CPUs:    $NUMBER_OF_THREADS"
echo "Node:    ${SLURMD_NODENAME:-local}"
echo "Data:    ${DATA_DIR:-$PROJ_ROOT/data}"
echo "Started: $(date)"
echo "========================================================"

source "${UV_PROJECT_ENVIRONMENT:-$PROJ_ROOT/.venv}/bin/activate"

FAILED=()

while IFS= read -r city || [[ -n "$city" ]]; do
    [[ -z "$city" ]] && continue

    echo ""
    echo "------------------------------------------------------------"
    echo "Running: $city  ($(date))"
    echo "------------------------------------------------------------"

    if uv run --active vir pipeline run "$city" ${EXTRA_ARGS:-}; then
        echo "✓ $city done"
    else
        echo "✗ $city failed" >&2
        FAILED+=("$city")
    fi
done < "$CITIES_FILE"

echo ""
echo "========================================================"
echo "Finished: $(date)"

if [[ ${#FAILED[@]} -gt 0 ]]; then
    echo "Failed cities: ${FAILED[*]}" >&2
    exit 1
fi

echo "All cities completed successfully."
