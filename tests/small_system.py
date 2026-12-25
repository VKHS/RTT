# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""A small tanh-diffusion system on a synthetic graph, shared by several test modules."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from rtt.core import api as R


def small_system(reference_dtype: str = "float64", hub: int = 0, adapter: bool = False, **overrides) -> SimpleNamespace:
    """``hub`` connects one node to that many others; ``adapter`` picks the residual-adapter proposal."""
    torch.manual_seed(5)
    cfg = R.RTTConfig(**{**dict(T=8, open_first=3, b_window=3, hidden=12, enc_hidden=16, att_dim=4, head_hidden=16,
                                bank_size=4, spectral_rank=4, spectral_rank_tight=8, probes_per_sign=4, nq=24,
                                reference_dtype=reference_dtype, proposal_kind="adapter" if adapter else "bank",
                                adapter_hidden=16), **overrides})
    n = 400
    graph = R.synthetic_graph(n=n, num_classes=3, num_features=6, seed=7, avg_degree=6)
    if hub:
        u, v = np.concatenate([graph.und_u, np.zeros(hub, np.int64)]), np.concatenate([graph.und_v, np.arange(1, hub + 1)])
        pairs = np.unique(np.stack([np.minimum(u, v), np.maximum(u, v)]), axis=1)
        graph.und_u, graph.und_v = pairs[0], pairs[1]
    roles = R.DataRoles(pools={name: np.arange(n) for name in ("fit", "dev19", "final19")}, notes=[])
    env = R.BaseEnv(graph, roles, cfg, torch.device("cpu"), suite_seed=3)
    inc = R.TanhDiffusionIncumbent(6, 3, cfg, seed=11)
    inc.freeze()
    inc.eval()
    for p in inc.parameters():
        p.requires_grad_(False)
    env.attach_incumbent(inc)
    proposal = R.make_native_proposal(inc, cfg, 2)
    heads = R.RTTHeads(R.feature_dim(3, len(cfg.open_depths()), cfg.probes_per_sign), 3, len(cfg.open_depths()), cfg)
    with torch.no_grad():
        proposal.log_scale.fill_(0.0)
        heads.post.lins[-1].bias.copy_(torch.tensor([1.0, -0.5, -0.5]))
    registry = {"gamma": inc.gamma_delta(), "open_depths": cfg.open_depths(), "caps": R.uniform_caps(cfg),
                "growth": np.ones(cfg.T + 1)}
    system = R.RTTSystem(inc, proposal, heads, registry, cfg, torch.device("cpu"))
    return SimpleNamespace(cfg=cfg, env=env, inc=inc, system=system, checker=R.Checker(system))
