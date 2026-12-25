# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Equal seeds give equal models, in one process and across processes."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from rtt.core import api as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = dict(T=6, hidden=12, enc_hidden=16, att_dim=4, bank_size=4, adapter_hidden=8, open_first=2, b_window=2)


def digest(module) -> str:
    h = hashlib.sha256()
    for value in module.state_dict().values():
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("kind", ["bank", "adapter", "frontier"])
def test_seed_alone_decides_the_first_weights(kind):
    cfg = R.RTTConfig(proposal_kind=kind, **{**CFG, **({"open_first": 5, "b_window": 1} if kind == "frontier" else {})})
    built = []
    for noise, seed in ((0, 3), (1, 3), (0, 4)):
        torch.manual_seed(noise)                       # whatever ran before must not matter
        incumbent = R.TanhDiffusionIncumbent(5, 3, cfg, seed)
        built.append((digest(incumbent), digest(R.make_native_proposal(incumbent, cfg, seed))))
    assert built[0] == built[1]
    assert built[0][0] != built[2][0] and built[0][1] != built[2][1]


def test_construction_leaves_the_global_generator_alone():
    cfg = R.RTTConfig(**CFG)
    torch.manual_seed(8)
    expected = torch.rand(3)
    torch.manual_seed(8)
    R.make_native_proposal(R.TanhDiffusionIncumbent(5, 3, cfg, 1), cfg, 1)
    assert torch.equal(torch.rand(3), expected)


SCRIPT = """
import hashlib, sys, warnings
warnings.filterwarnings("ignore")
import torch
from rtt.core import api as R
torch.manual_seed(int(sys.argv[1]))
cfg = R.RTTConfig(T=6, hidden=12, enc_hidden=16, nq=48, open_first=5, b_window=1, inc_epochs=4, adapter_hidden=8,
                  proposal_kind="frontier", reserved_nodes=20, lr_schedule="cosine")
graph = R.synthetic_graph(n=1500, num_classes=3, num_features=6, seed=7, avg_degree=6)
env = R.BaseEnv(graph, R.make_data_roles(graph, cfg, seed=1), cfg, torch.device("cpu"))
incumbent = R.TanhDiffusionIncumbent(6, 3, cfg, 1)
R.train_incumbent(incumbent, env, env.roles, cfg, 1)
for p in incumbent.parameters():
    p.requires_grad_(False)
env.attach_incumbent(incumbent)
proposal = R.make_native_proposal(incumbent, cfg, 1)
heads = R.RTTHeads(R.feature_dim(3, 1, cfg.probes_per_sign), 3, 1, cfg)
registry = {"gamma": incumbent.gamma_delta(), "open_depths": cfg.open_depths(), "caps": R.uniform_caps(cfg)}
system = R.RTTSystem(incumbent, proposal, heads, registry, cfg, torch.device("cpu"))
R.train_native_proposal(system, env, cfg, 3, 2)
h = hashlib.sha256()
for module in (incumbent, proposal):
    for value in module.state_dict().values():
        h.update(value.detach().contiguous().numpy().tobytes())
print("DIGEST", h.hexdigest())
"""


def test_two_processes_train_the_same_models():
    """Hash randomisation and the state of the global generator differ between the two runs."""
    digests = []
    for hash_seed, noise in (("1", "5"), ("2", "6")):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(ROOT / "src"), "OMP_NUM_THREADS": "1"}
        out = subprocess.run([sys.executable, "-c", SCRIPT, noise], env=env, capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-2000:]
        digests.append(out.stdout.split("DIGEST")[-1].strip())
    assert digests[0] == digests[1]
