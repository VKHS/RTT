#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
# The measured study of results/arxiv_cs2019, from download to report, on one machine.
#
#   bash experiments/arxiv_cs2019/run_native.sh [SUITE_DIRECTORY] [extra options of run_native_local.py]
#
# Running it again resumes the suite. Follow it with  tail -f SUITE/logs/*.out SUITE/logs/*.err
# The results are packed into SUITE/outputs/minimal.zip and SUITE/outputs/full.zip.
#   WORKERS=2   parallel worker processes      DATA=...   where the release files are kept
set -Eeuo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
suite="${1:-$repo/outputs/arxiv_cs2019/native}"
[[ $# -gt 0 ]] && shift
data="${DATA:-$repo/data/arxiv_cs2019}"
options='{"k": 7, "min_class": 80}'

python "$repo/run_rtt_iclr2027_arrhenius.py" --prepare_dataset_only --scale full \
  --config "$repo/experiments/arxiv_cs2019/native_config.json" \
  --dataset_name arxiv-cs2019 --dataset_root "$data" --dataset_options "$options"
python "$repo/scripts/run_native_local.py" --suite "$suite" \
  --config "$repo/experiments/arxiv_cs2019/native_config.json" \
  --dataset_name arxiv-cs2019 --dataset_root "$data" --dataset_options "$options" \
  --workers "${WORKERS:-2}" --audit_shard 64 --audit_component_shard 80 --dev_shard 24 "$@"
python "$repo/scripts/audit_call_size.py" --suite "$suite" --workers "${WORKERS:-2}" \
  --dataset_name arxiv-cs2019 --dataset_root "$data" --dataset_options "$options"
