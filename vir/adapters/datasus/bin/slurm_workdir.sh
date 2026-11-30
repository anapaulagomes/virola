# Helpers sourced by the SLURM scripts in this directory.
#
# Under Slurm each job runs in a work dir on node-local scratch, because DuckDB allows one
# writer per file and is slow on shared filesystems. At exit the registered outputs are copied
# to <shared DATA_DIR>/results/<job name>_<job id>/ and the work dir is removed. The shared
# virola.db is never overwritten. Outside Slurm only slurm_load_env has an effect.

LOCALSCRATCH_ROOT="${LOCALSCRATCH_ROOT:-/localscratch}"
# Output dirs with at least this many files are copied back as a single tar archive.
SLURM_WORKDIR_TAR_MIN_FILES="${SLURM_WORKDIR_TAR_MIN_FILES:-100}"
SLURM_WORKDIR_OUTPUTS=()

# Source .env, keeping the CPU count Slurm allocated (an empty `VAR=` line would blank it).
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
    # RAW_DATA_DIR defaults to DATA_DIR/raw: pin it before moving DATA_DIR.
    export RAW_DATA_DIR="${RAW_DATA_DIR:-$SHARED_DATA_DIR/raw}"

    SLURM_WORK_DIR="$LOCALSCRATCH_ROOT/${USER:-$(id -un)}/$SLURM_JOB_ID"
    SLURM_RESULTS_DIR="$SHARED_DATA_DIR/results/${SLURM_JOB_NAME:-slurm}_${SLURM_JOB_ID}"
    mkdir -p "$SLURM_WORK_DIR/data"
    trap _slurm_workdir_exit EXIT
    # Exit on SIGTERM (timeout, scancel) so the EXIT trap still copies results back.
    trap 'exit 143' TERM
    export DATA_DIR="$SLURM_WORK_DIR/data"
}

# Copy inputs (globs relative to the shared DATA_DIR) into the work dir.
slurm_workdir_stage_in() {
    [[ -n "${SLURM_JOB_ID:-}" ]] || return 0
    local pattern
    for pattern in "$@"; do
        _slurm_workdir_copy "$SHARED_DATA_DIR" "$DATA_DIR" "$pattern" plain
    done
}

# Register outputs (globs relative to DATA_DIR) to copy to the results dir at exit.
slurm_workdir_stage_out() {
    [[ -n "${SLURM_JOB_ID:-}" ]] || return 0
    SLURM_WORKDIR_OUTPUTS+=("$@")
}

# Copy glob matches between data dirs. In "archive" mode a directory with many files becomes
# <dir>.tar.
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
