#!/usr/bin/env bash
# Single entry: environment, real C4, fourteen training runs, diagnostics, Harness, reports.
set -Eeuo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=60
env_name="${ENV_NAME:-ropa-paper}"
suite_root="${EXPERIMENT_ROOT:-$repo_dir/runs/paper-2x-3p5x-audit-v3-seed1234}"
action="${1:-all}"
case "$action" in all|plan|prepare|train|whitebox|harness|diagnostics|report|collect) ;; *) echo 'Unknown action'; exit 2;; esac
if [[ "$action" == all || "$action" == train ]]; then
  [[ "${ACKNOWLEDGE_PADDING:-0}" == 1 ]] || { echo 'Read scripts/paper/README.md; set ACKNOWLEDGE_PADDING=1 to accept the shared padding limitation.'; exit 2; }
fi
if [[ "$action" == all || "$action" == harness ]]; then
  [[ "${ALLOW_DATASET_CODE:-0}" == 1 ]] || { echo 'Set ALLOW_DATASET_CODE=1 to allow Harness legacy dataset loaders.'; exit 2; }
fi
command -v conda >/dev/null || { echo 'Install Conda first, then rerun from a terminal with conda available.'; exit 2; }
source "$(conda info --base)/etc/profile.d/conda.sh"
set +u
if conda activate "$env_name" 2>/dev/null; then
  if [[ ! -f "$CONDA_PREFIX/.ropa-paper-environment" ]]; then
    echo "Existing environment $env_name is not owned by this script. Choose a new ENV_NAME; no packages changed."
    exit 2
  fi
else
  conda create -n "$env_name" python=3.10 pip -y
  conda activate "$env_name"
  touch "$CONDA_PREFIX/.ropa-paper-environment"
fi
set -u
env_marker="$CONDA_PREFIX/.ropa-paper-installed"
if [[ ! -f "$env_marker" ]]; then
  export PIP_CONFIG_FILE=/dev/null PIP_EXTRA_INDEX_URL=""
  python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  python -m pip install -r requirements.txt -r requirements-data.txt -r requirements-eval.txt matplotlib==3.10.1
  python -m pip install -e .
  python -m pip check
  python -m unittest discover -s tests -p 'test_*.py'
  touch "$env_marker"
fi
# Never upgrade a running experiment environment on resume.
python -m pip check
python -c 'from pathlib import Path; import ropa; assert Path(ropa.__file__).resolve().parent == Path.cwd()/"ropa", "Environment points to another checkout; choose a new ENV_NAME."'
args=("$action" --root "$suite_root" --gpus "${GPUS:-0,1,2,3}")
[[ "${ACKNOWLEDGE_PADDING:-0}" != 1 ]] || args+=(--acknowledge-padding)
[[ "${ALLOW_DATASET_CODE:-0}" != 1 ]] || args+=(--allow-dataset-code)
python -m ropa.paper_suite "${args[@]}"
