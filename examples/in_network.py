#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""RTT inside a network, end to end on a small generated citation graph.

    python examples/in_network.py            # about two minutes on a laptop CPU

1. Train a 12-step graph diffusion on papers up to 2017 and freeze it.
2. Train a small network that estimates the labels from the hidden states, and heads that
   judge, without labels, how much a change of those states will help. The update moves the
   last hidden state towards the best prediction inside the budgets.
3. Calibrate the uncertainty of the heads on held-out papers, then serve calls. Every step
   is priced through the frozen layers that are still to come, and a separate checker
   recomputes the whole call before anything is released.
4. Only now run the frozen network a second time, to compare the certificate with the truth.

The gain depends on the network: 9 to 51 x 10^-3 nats per call over seeds 1 to 5. The
certificate stays above the exact value for all of them.

To try your own update, replace ``proposal``: any module with ``prepare_call(ctx)`` and
``candidates(state, depth, ctx) -> [2, nodes, width]`` works.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore", message=".*[Ss]parse.*")
from rtt.core import api as rtt  # noqa: E402


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calls", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1, help="of the network, the update and the heads")
    parser.add_argument("--fast", action="store_true", help="a few training steps and calls, for continuous integration")
    args = parser.parse_args(argv)
    calls, epochs, posterior, fit, calibration = (4, 20, 10, 4, 12) if args.fast else (args.calls, 200, 300, 120, 64)
    start, seed = time.time(), args.seed
    rtt.set_global_seeds(seed)

    # 1. The frozen network.
    cfg = rtt.RTTConfig(T=12, hidden=32, enc_hidden=48, nq=256, open_first=11, inc_epochs=epochs,
                        proposal_kind="frontier", adapter_hidden=64, head_hidden=32, row_trim_nats=16.0,
                        lr_schedule="cosine", reserved_nodes=100, degree_edge_drop=0.2, edge_dropout=0.1)
    device = torch.device("cpu")
    graph = rtt.synthetic_graph(n=6000, num_classes=5, num_features=16, seed=3, homophily=0.55, noise=2.2)
    roles = rtt.make_data_roles(graph, cfg, seed=1)
    env = rtt.BaseEnv(graph, roles, cfg, device)
    network = rtt.TanhDiffusionIncumbent(graph.num_features, graph.num_classes, cfg, seed)
    rtt.train_incumbent(network, env, roles, cfg, seed)
    rtt.fit_temperature(network, env, roles.pools["temp18"], cfg)
    for p in network.parameters():
        p.requires_grad_(False)
    env.attach_incumbent(network)

    # 2. The learned update, and the heads that decide how much of it to admit.
    proposal = rtt.make_native_proposal(network, cfg, seed)
    registry = {"gamma": network.gamma_delta(), "open_depths": cfg.open_depths(), "caps_train": rtt.uniform_caps(cfg),
                "caps": rtt.uniform_caps(cfg), "probes": rtt.make_probes(cfg.hidden, cfg.probes_per_sign, 1)}
    depths = len(cfg.open_depths())
    heads = rtt.RTTHeads(rtt.feature_dim(graph.num_classes, depths, cfg.probes_per_sign), graph.num_classes, depths, cfg)
    system = rtt.RTTSystem(network, proposal, heads, registry, cfg, device)
    rtt.train_native_proposal(system, env, cfg, posterior, seed + 1)
    system.role_thr = rtt.compute_role_thresholds(system, env, cfg, 8)
    rtt.train_heads(system, env, cfg, fit, seed + 2)
    # The uncertainty radius comes from papers of 2018; the last depth gets the whole error level.
    member = rtt.member_by_name("m4_25zeta")
    radii = rtt.calibrate_member(system, env, cfg, member, "caps", {11: 1.0}, calibration, "example")["radii"]

    # 3. and 4. Serve, then compare with a second rollout and with the labels.
    checker = rtt.Checker(system)
    policy = rtt.PolicySpec(name="rtt", H_plus=0.05, H_row=1.0, radii={int(k): v for k, v in radii.items()})
    gains, bounds, exact, modes = [], [], [], []
    for index in range(calls):
        call = env.build(env.generator.make("example", "final19", "mixture", index))
        with torch.no_grad():
            served, _, certificate, _ = rtt.serve(system, checker, call, policy)
        system.prepare_call(call)                                             # the second rollout, for this comparison
        before, after = (torch.log_softmax(z.double(), 1) for z in (call.inc_logits[call.q_idx], served))
        row = torch.arange(len(call.y_q))
        gains.append(float((after - before)[row, call.y_q].mean()))
        exact.append(float((before - after).max(1).values.mean()))
        bounds.append(certificate.damage_bound)
        modes.append(certificate.mode)
    gains, exact, bounds = map(np.asarray, (gains, exact, bounds))
    released = sum(mode in ("R1", "R2") for mode in modes)
    print(f"\n{calls} calls of {cfg.nq} papers from 2019; budget 0.05 nats per call, 1 nat per paper")
    print(f"released                          {released} of {calls}")
    print(f"gain on the true labels           {1e3 * gains.mean():+.1f} x 10^-3 nats per call "
          f"(worst call {1e3 * gains.min():+.1f})")
    print(f"worst possible loss, certified    {bounds.max():.4f} nats")
    print(f"worst possible loss, exact        {exact.max():.4f} nats")
    print(f"certificates below the truth      {int((bounds < exact).sum())}        ({time.time() - start:.0f} s)")
    assert (bounds >= exact).all() and bounds.max() <= policy.H_plus
    return {"gain": gains, "certified": bounds, "exact": exact, "modes": modes}


if __name__ == "__main__":
    main()
