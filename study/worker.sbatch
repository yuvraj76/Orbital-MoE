#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --no-requeue
set -euo pipefail

if [[ ! "${SLURM_JOB_ID:-}" =~ ^[0-9]+$ ]]; then
    echo "This worker must run through Slurm, not on the login node." >&2
    exit 2
fi
if [[ $# -ne 4 ]]; then
    echo "Expected mode, release directory, run directory, and Python interpreter." >&2
    exit 2
fi
mode="$1"
release_dir="$2"
run_dir="$3"
mpo_python="$4"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
cd "$release_dir"
case "$mode" in
    qualify)
        exec "$mpo_python" -B study_run.py qualify --run "$run_dir"
        ;;
    cell)
        if [[ ! "${SLURM_ARRAY_TASK_ID:-}" =~ ^[0-9]+$ ]]; then
            echo "Cell execution requires a numeric SLURM_ARRAY_TASK_ID." >&2
            exit 2
        fi
        exec "$mpo_python" -B study_run.py cell --run "$run_dir" --index "$SLURM_ARRAY_TASK_ID"
        ;;
    report)
        exec "$mpo_python" -B study_report.py --run "$run_dir"
        ;;
    *)
        echo "Unknown worker mode: $mode" >&2
        exit 2
        ;;
esac
