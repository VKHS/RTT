# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The one-job launcher of the ogbn-arxiv core study, with a fake scheduler and a fake Python; nothing is submitted or trained."""
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/ogbn_arxiv/run_core.sh"
FAKE_PYTHON = '''#!/usr/bin/env bash
if [[ "$1" == - ]]; then exec {python} "$@"; fi
printf '%s\\n' "$*" >> {log}
suite=""; graph=""; radius=""
while [[ $# -gt 0 ]]; do
  case "$1" in --suite) suite="$2" ;; --rtt_graph_npz) graph="$2" ;; --radius) radius=1 ;; esac
  shift
done
if [[ -n "$radius" ]]; then
  mkdir -p "$suite/098_RADIUS"
  touch "$suite/098_RADIUS/radius.csv" "$suite/098_RADIUS/records.jsonl.gz"
elif [[ -n "$graph" ]]; then
  touch "$graph"
elif [[ -n "$suite" ]]; then
  mkdir -p "$suite/outputs"
  {python} -c "import sys, zipfile; [zipfile.ZipFile(f'{{sys.argv[1]}}/outputs/{{n}}.zip', 'w').writestr('report.txt', n) for n in ('minimal', 'full')]" "$suite"
fi
'''


def run(tmp_path, *arguments, **settings):
    environment = {k: v for k, v in os.environ.items() if not k.startswith(("RTT_", "SLURM_"))}
    environment |= {"RTT_BASE": str(tmp_path / "base"), "PATH": f"{tmp_path / 'bin'}:{environment['PATH']}", **settings}
    return subprocess.run(["bash", str(SCRIPT), *arguments], capture_output=True, text=True, env=environment)


def executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def test_login_node_submits_one_job_and_trains_nothing(tmp_path):
    log = tmp_path / "submitted"
    executable(tmp_path / "bin/sbatch", f"#!/usr/bin/env bash\nprintf '%s\\n' \"$*\" >> {log}\necho 4711\n")
    done = run(tmp_path, "full", str(tmp_path / "study"), RTT_ACCOUNT="my-account")
    assert done.returncode == 0, done.stderr
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and "Submitted job 4711" in done.stdout
    for part in ("--account=my-account", "--partition=gpu", "--gpus=1", f"--output={tmp_path}/study/logs/job_%j.out",
                 f"--error={tmp_path}/study/logs/job_%j.err", f"run_core.sh full {tmp_path}/study"):
        assert part in lines[0], part
    assert not list((tmp_path / "study").glob("seed*"))


def test_job_prepares_the_graph_once_chains_the_seeds_and_packs_two_archives(tmp_path):
    log, venv = tmp_path / "called", tmp_path / "venv"
    executable(venv / "bin/python", FAKE_PYTHON.format(python=sys.executable, log=log))
    settings = {"RTT_VENV": str(venv), "RTT_GRAPH_NPZ": str(tmp_path / "graph/arxiv.npz"), "SLURM_JOB_ID": "1", "SEEDS": "1 2"}
    for expected in (5, 7):                                          # the second time the graph and the radius audits are there
        done = run(tmp_path, "pilot", str(tmp_path / "study"), **settings)
        assert done.returncode == 0, done.stderr
        assert len(log.read_text().splitlines()) == expected
    prepare, first, first_radius, second, second_radius, *_ = log.read_text().splitlines()
    assert "--prepare_dataset_only" in prepare and "--dataset_name ogbn-arxiv" in prepare
    for seed, line in ((1, first), (2, second)):
        assert f"--suite {tmp_path}/study/seed{seed} --seed {seed} --config {ROOT}/configs/arxiv_recommended.json" in line
        assert "--scale pilot --device cuda --core --also ft_pct" in line
    for seed, line in ((1, first_radius), (2, second_radius)):
        assert f"--suite {tmp_path}/study/seed{seed} --radius 1 0.5 0.25" in line and "--device cuda --sizes 4096 --calls 512" in line
    for name, extra in (("minimal", ["radius.csv"]), ("full", ["radius.csv", "records.jsonl.gz"])):
        with zipfile.ZipFile(tmp_path / f"study/outputs/{name}.zip") as archive:
            assert archive.namelist() == [f"seed{s}/{item}" for s in (1, 2) for item in ("report.txt", *(f"098_RADIUS/{x}" for x in extra))]
            assert archive.read("seed2/report.txt") == name.encode()


def test_without_a_mode_it_explains_itself(tmp_path):
    done = run(tmp_path)
    assert done.returncode == 2 and "run_core.sh smoke [DIRECTORY]" in done.stdout and "set -E" not in done.stdout
