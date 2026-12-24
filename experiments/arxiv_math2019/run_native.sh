#!/usr/bin/env bash
# The measured study of results/arxiv_math2019: three training runs, one after another, on one machine.
#
#   bash experiments/arxiv_math2019/run_native.sh [DIRECTORY] [extra options of run_native_local.py]
#
# Each training run is a suite of its own, DIRECTORY/seed1 to seed3. Running the script again resumes it.
# Follow it with  tail -f DIRECTORY/seed*/logs/*.out DIRECTORY/seed*/logs/*.err
# The results are packed into DIRECTORY/seed*/outputs/minimal.zip and full.zip.
#   SEEDS="1 2 3"   WORKERS=2   parallel worker processes      DATA=...   where the release files are kept
set -Eeuo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
base="${1:-$repo/outputs/arxiv_math2019}"
[[ $# -gt 0 ]] && shift
data="${DATA:-$repo/data/arxiv_cs2019}"
config="$repo/experiments/arxiv_math2019/native_config.json"
graph=(--dataset_name arxiv-cs2019 --dataset_root "$data" --dataset_options '{"archive": "math", "k": 5, "min_class": 80}')

python "$repo/run_rtt_iclr2027_arrhenius.py" --prepare_dataset_only --scale full --config "$config" "${graph[@]}"
for seed in ${SEEDS:-1 2 3}; do
  python "$repo/scripts/run_native_local.py" --suite "$base/seed$seed" --seed "$seed" --config "$config" "${graph[@]}" \
    --core --also ft_same_labels ft_pct --workers "${WORKERS:-2}" --audit_shard 32 --audit_component_shard 40 "$@"
done
