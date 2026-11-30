# Helpers sourced by the SLURM scripts in this directory (from $PROJ_ROOT, because sbatch runs a
# spooled copy of the calling script).
#
# On the FU Berlin HPC, /scratch is shared across nodes, has no backup and is slow for many small
# I/O operations. DuckDB does many small random reads and writes and allows a single writer per
# file, so a job must not run on the shared virola.db. Under Slurm (SLURM_JOB_ID set) each job runs
# in its own work dir on node-local scratch instead:
#   - DATA_DIR points at <work dir>/data; slurm_workdir_stage_in copies the inputs the job reads.
#   - RAW_DATA_DIR keeps pointing at the shared raw data.
#   - At exit the outputs registered with slurm_workdir_stage_out are copied to
#     <shared DATA_DIR>/results/<job name>_<job id>/ and the work dir is removed. The shared
#     virola.db is never overwritten; merging results back is a separate step.
# Outside Slurm only slurm_load_env has an effect.

# Root of the node-local scratch; overridable for tests.
LOCALSCRATCH_ROOT="${LOCALSCRATCH_ROOT:-/localscratch}"
# Output dirs with at least this many files are copied back as a single tar archive.
SLURM_WORKDIR_TAR_MIN_FILES="${SLURM_WORKDIR_TAR_MIN_FILES:-100}"
SLURM_WORKDIR_OUTPUTS=()

# Source $PROJ_ROOT/.env, keeping the CPU count Slurm allocated: in bash an empty `VAR=` line in
# .env overwrites the value Slurm exported.
slurm_load_env() {
    local scheduler_cpus="${SLURM_CPUS_PER_TASK:-}"
    if [[ -f "$PROJ_ROOT/.env" ]]; then
        set -a
        source "$PROJ_ROOT/.env"
        set +a
    fi
    if [[ -n "${SLURM_JOB_ID:-}" && -n "$scheduler_cpus" ]]; then
        export SLURM_CPUS_PER_TASK="$scheduler_cpus"
        export NUMBER_OF_THREADS="$scheduler_cpus"
    fi
}

# Move DATA_DIR to a per-job work dir on node-local scratch. Call after slurm_load_env.
slurm_workdir_enter() {
    [[ -n "${SLURM_JOB_ID:-}" ]] || return 0

    SHARED_DATA_DIR="${DATA_DIR:-$PROJ_ROOT/data}"
    if [[ "$SHARED_DATA_DIR" != /* ]]; then
        SHARED_DATA_DIR="$PROJ_ROOT/$SHARED_DATA_DIR"
    fi
    # RAW_DATA_DIR defaults to DATA_DIR/raw, so pin it to the shared copy before moving DATA_DIR.
    export RAW_DATA_DIR="${RAW_DATA_DIR:-$SHARED_DATA_DIR/raw}"

    SLURM_WORK_DIR="$LOCALSCRATCH_ROOT/${USER:-$(id -un)}/$SLURM_JOB_ID"
    SLURM_RESULTS_DIR="$SHARED_DATA_DIR/results/${SLURM_JOB_NAME:-slurm}_${SLURM_JOB_ID}"
    mkdir -p "$SLURM_WORK_DIR/data"
    trap _slurm_workdir_exit EXIT
    # Slurm sends SIGTERM on timeout or scancel; exit so the EXIT trap copies results back.
    trap 'exit 143' TERM
    export DATA_DIR="$SLURM_WORK_DIR/data"
}

# Copy inputs (globs relative to the shared DATA_DIR) into the work dir. Missing ones are skipped.
slurm_workdir_stage_in() {
    [[ -n "${SLURM_JOB_ID:-}" ]] || return 0
    local pattern
    for pattern in "$@"; do
        _slurm_workdir_copy "$SHARED_DATA_DIR" "$DATA_DIR" "$pattern" plain
    done
}

# Register outputs (globs relative to the work dir DATA_DIR) to copy to the results dir at exit.
slurm_workdir_stage_out() {
    [[ -n "${SLURM_JOB_ID:-}" ]] || return 0
    SLURM_WORKDIR_OUTPUTS+=("$@")
}

# Copy every match of a glob from one data dir to the same relative path in another. With mode
# "archive", a directory holding many files is written as <dir>.tar; empty directories are skipped.
_slurm_workdir_copy() {
    local source_root="$1" target_root="$2" pattern="$3" mode="$4"
    local matches match parent file_count
    matches="$(cd "$source_root" && compgen -G "$pattern")" || return 0
    while IFS= read -r match; do
        parent="$(dirname "$match")"
        if [[ -d "$source_root/$match" ]]; then
            file_count="$(find "$source_root/$match" -type f | wc -l | tr -d ' ')"
            [[ "$file_count" -gt 0 ]] || continue
            if [[ "$mode" == archive && "$file_count" -ge "$SLURM_WORKDIR_TAR_MIN_FILES" ]]; then
                mkdir -p "$target_root/$parent"
                tar -cf "$target_root/$match.tar" -C "$source_root/$parent" "$(basename "$match")"
                continue
            fi
        fi
        mkdir -p "$target_root/$parent"
        cp -R "$source_root/$match" "$target_root/$parent/"
    done <<< "$matches"
}

_slurm_workdir_exit() {
    local status=$?
    local pattern
    set +e
    trap - TERM
    if [[ ${#SLURM_WORKDIR_OUTPUTS[@]} -gt 0 ]]; then
        mkdir -p "$SLURM_RESULTS_DIR"
        for pattern in "${SLURM_WORKDIR_OUTPUTS[@]}"; do
            _slurm_workdir_copy "$DATA_DIR" "$SLURM_RESULTS_DIR" "$pattern" archive
        done
        echo "Results copied to $SLURM_RESULTS_DIR"
    fi
    if [[ -n "${SLURM_WORK_DIR:-}" ]]; then
        rm -rf "$SLURM_WORK_DIR"
    fi
    return "$status"
}
