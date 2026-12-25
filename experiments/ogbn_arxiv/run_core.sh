#!/bin/bash -l
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
# RTT, its matched comparisons and a guarded fine-tuned model on ogbn-arxiv: three training runs, one after another, in one job.
# Every run ends with a second look at RTT with a half and a quarter of its calibrated radius, beside the one-pass corrector.
#
#   bash experiments/ogbn_arxiv/run_core.sh smoke [DIRECTORY]    # small generated graph, checks the whole chain
#   bash experiments/ogbn_arxiv/run_core.sh pilot [DIRECTORY]    # ogbn-arxiv with reduced counts
#   bash experiments/ogbn_arxiv/run_core.sh full  [DIRECTORY]    # ogbn-arxiv with the counts of the paper
#
# On a cluster login node the script submits itself as one Slurm job with one GPU. Elsewhere, or inside a job, it runs in place.
# Follow it with   tail -f DIRECTORY/logs/*.out DIRECTORY/logs/*.err DIRECTORY/seed*/logs/*.out DIRECTORY/seed*/logs/*.err
# The same command with the same DIRECTORY resumes it, also after a time limit. The results of all runs are packed into
# DIRECTORY/outputs/minimal.zip (tables and summaries) and DIRECTORY/outputs/full.zip (everything).
#
#   SEEDS="1 2 3"   WORKERS=2 processes on the GPU   DEVICE=cuda   RTT_CONFIG=configs/arxiv_recommended.json
#   RTT_TIME=3-00:00:00   RTT_ACCOUNT, RTT_BASE, RTT_VENV, RTT_DATA_ROOT, RTT_GRAPH_NPZ and the module names as in run_rtt_iclr2027.sh
set -Eeuo pipefail
fail() { printf '[ERROR] %s\n' "$*" >&2; exit 1; }
mode="${1:-}"
case "$mode" in smoke|pilot|full) ;; *) sed -n '4,17p' "${BASH_SOURCE[0]}" | cut -c3-; exit 2 ;; esac
repo="${RTT_CODE_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
export RTT_CODE_DIR="$repo"
export RTT_BASE="${RTT_BASE:-/nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls}"
export RTT_VENV="${RTT_VENV:-$RTT_BASE/code/venv_arrhenius_gh200}"
export RTT_DATA_ROOT="${RTT_DATA_ROOT:-$RTT_BASE/datasets/ogb_cache}"
export RTT_GRAPH_NPZ="${RTT_GRAPH_NPZ:-$RTT_BASE/datasets/graph/rtt_ogbn_arxiv_graph.npz}"
if [[ -n "${2:-}" ]]; then out="$2"; elif [[ -d "$RTT_BASE" ]]; then out="$RTT_BASE/outputs/RTT_core_$mode"; else out="$repo/outputs/ogbn_arxiv_core_$mode"; fi
mkdir -p -- "$out/logs" "$out/outputs"
out="$(cd -- "$out" && pwd -P)"

if [[ -z "${SLURM_JOB_ID:-}" ]] && command -v sbatch >/dev/null; then
  job=$(sbatch --parsable --account="${RTT_ACCOUNT:-naiss2025-5-643-gpu}" --partition=gpu --ntasks=1 --cpus-per-task=16 --mem=110G \
    --gpus=1 --time="${RTT_TIME:-3-00:00:00}" --job-name="rtt_core_$mode" --chdir="$repo" --export=ALL \
    --output="$out/logs/job_%j.out" --error="$out/logs/job_%j.err" "$repo/experiments/ogbn_arxiv/run_core.sh" "$mode" "$out")
  printf 'Submitted job %s\nFollow it with: tail -f %s/logs/*.out %s/logs/*.err\n' "$job" "$out" "$out"
  exit 0
fi
if [[ -n "${SLURM_JOB_ID:-}" ]] && type module >/dev/null 2>&1; then
  module --force purge
  module load "${RTT_BUILD_MODULE:-GPU/buildenv-nvhpc/25.9-cu13.0}" "${RTT_PYTHON_MODULE:-GPU/Python/3.13.5-bare-gcc-2025b-eb}"
fi
python="$RTT_VENV/bin/python"
[[ -x "$python" ]] || python="$(command -v python3)" || fail "No Python found"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
cd -- "$repo"

config="${RTT_CONFIG:-$repo/configs/arxiv_recommended.json}"
if [[ "$mode" == smoke ]]; then
  data=(--dataset_kind synthetic --scale preflight --device "${DEVICE:-auto}")
  radius=(--dataset_kind synthetic --sizes 64 --calls 4 --device "${DEVICE:-cpu}")
  seeds="${SEEDS:-1}"
else
  data=(--dataset_name ogbn-arxiv --dataset_root "$RTT_DATA_ROOT" --graph_npz "$RTT_GRAPH_NPZ" --scale "$mode" --device "${DEVICE:-cuda}")
  radius=(--dataset_name ogbn-arxiv --dataset_root "$RTT_DATA_ROOT" --rtt_graph_npz "$RTT_GRAPH_NPZ" --device "${DEVICE:-cuda}"
          --sizes 4096 --calls "${RTT_RADIUS_CALLS:-512}")
  seeds="${SEEDS:-1 2 3}"
  if [[ ! -f "$RTT_GRAPH_NPZ" ]]; then
    mkdir -p -- "$(dirname -- "$RTT_GRAPH_NPZ")"
    "$python" -u run_rtt_iclr2027_arrhenius.py --prepare_dataset_only --out_dir "$out/prepare" --dataset_kind cached --dataset_name ogbn-arxiv \
      --dataset_root "$RTT_DATA_ROOT" --rtt_graph_npz "$RTT_GRAPH_NPZ" --config "$config"
  fi
fi
for seed in $seeds; do
  "$python" -u scripts/run_native_local.py --suite "$out/seed$seed" --seed "$seed" --config "$config" "${data[@]}" --core --also ft_pct \
    --workers "${WORKERS:-2}" --threads "${THREADS:-8}" --audit_shard "${RTT_AUDIT_SHARD:-128}" --audit_component_shard "${RTT_COMPONENT_SHARD:-512}"
  if [[ ! -f "$out/seed$seed/098_RADIUS/radius.csv" ]]; then
    "$python" -u scripts/audit_call_size.py --suite "$out/seed$seed" --radius 1 0.5 0.25 --workers "${WORKERS:-2}" "${radius[@]}"
  fi
done
"$python" - "$out" $seeds <<'PY'
import sys, zipfile
from pathlib import Path
out, seeds = Path(sys.argv[1]), sys.argv[2:]
for name in ("minimal.zip", "full.zip"):
    with zipfile.ZipFile(out / "outputs" / name, "w", zipfile.ZIP_DEFLATED) as target:
        for seed in seeds:
            with zipfile.ZipFile(out / f"seed{seed}/outputs/{name}") as source:
                for item in source.namelist():
                    target.writestr(f"seed{seed}/{item}", source.read(item))
            for item in ("radius.csv", "records.jsonl.gz")[:1 if name == "minimal.zip" else 2]:
                target.write(out / f"seed{seed}/098_RADIUS" / item, f"seed{seed}/098_RADIUS/{item}")
    print(out / "outputs" / name)
PY
