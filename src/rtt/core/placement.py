# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fitting-only efficiency replay and budget placement."""
from __future__ import annotations

from ._imports import (
    Dict,
    List,
    math,
    np,
    time,
    torch,
)
from . import api as _api

# ----------------------------------------------------------------------------
# efficiency placement of caps, growth proxies, admissibility gate
# ----------------------------------------------------------------------------

def seeded_growth_ratios(system: _api.RTTSystem, ctx: _api.CallContext, H_row: float) -> Dict[int, np.ndarray]:
    """Growth-proxy data (App. 'Per-row budgets during execution'): the provisional tube
    with cap-seeded provisional factors along the incumbent trajectory, seeded with a
    unit radius at state depth j and propagated to T.  Returns {j: r_T / r_j per row}."""
    cfg = system.cfg
    inc = system.inc
    T = cfg.T
    seed_r = cfg.provisional_seed_frac * (H_row if math.isfinite(H_row) else 1.0) / system.gamma
    W = inc.weight()
    out: Dict[int, np.ndarray] = {}
    with torch.no_grad():
        Ls = {}
        for j in range(cfg.open_first, T):
            _, Z = inc.transition(ctx.inc_states[j], ctx.H0, ctx.op, W, ctx, j, return_pre=True)
            rho = ctx.op.mm(torch.full((ctx.n,), seed_r, dtype=torch.float32, device=Z.device))
            L, _, _ = _api.interval_factors(Z, rho, system.split_prov, inc.activation, torch.float32,
                                            need_curvature=False, spectral=cfg.spectral_bound)
            Ls[j] = L
        for j0 in range(cfg.open_first, T + 1):
            r = torch.ones(ctx.n, dtype=torch.float32, device=ctx.H0.device)
            for j in range(j0, T):
                r = _api.tube_step(ctx.op, r, Ls[j], ctx.keep(j + 1), None, inc.alpha, inc.tau)
            out[j0] = r.cpu().numpy()
    return out


STEP_GRID = 32          # step lengths tried at the last depth, where the remainder is not quadratic


def replay_cells(system: _api.RTTSystem, ctx: _api.CallContext, info: dict):
    """Net gain and charge of the best single-candidate step of every role block at one open depth.

    A step t * D^m on the rows of one block is scored with the full-loss slope and the
    remainder of the gate's objective, and billed as the gate bills it: the contract at the
    early depths, the smaller of contract and envelope in the window, and the exact one-sided
    price at the last depth. ``placement_charge="contract"`` keeps the first release's rule,
    which billed the contract at every depth.
    """
    cfg, inc = system.cfg, system.inc
    K, l, rows, roles = cfg.K_roles, info["l"], info["rows"], info["roles"]
    D = info["D"].to(torch.float64)                                         # [M, n, d]
    M = D.shape[0]
    norms = torch.linalg.norm(D, dim=2).t()                                 # [n, M]

    def per_block(values):
        return torch.zeros(K, M, dtype=torch.float64, device=D.device).index_add(0, roles, values)
    g_true = _api.true_slope_field(system, ctx, l, info["Hbar"])[rows].to(torch.float64)
    slope = per_block(torch.einsum("mnd,nd->nm", D, g_true))
    contract = per_block(info["lam"][rows].to(torch.float64).view(-1, 1) * norms)
    curvature = per_block(info["xi"][rows].to(torch.float64).view(-1, 1) * norms * norms)
    kind = cfg.depth_kind(l) if cfg.placement_charge == "certified" else "contract"
    w, blocks = ctx.w64[ctx.q_idx].view(-1, 1), list(range(K))
    if kind == "last":
        U = system._last_depth_U(ctx, rows, roles, info["D"], blocks)       # [nq, C, K M]
        z = inc.logits(info["Hbar"])[ctx.q_idx].to(torch.float64)
        mean = (torch.softmax(z, 1).unsqueeze(2) * U).sum(1)
        low, base = U.min(1).values, torch.logsumexp(z, 1, keepdim=True)
        net, charge = -torch.ones(K, M, dtype=torch.float64, device=D.device), torch.zeros(K, M, dtype=torch.float64, device=D.device)
        for step in range(1, STEP_GRID + 1):
            t = step / STEP_GRID
            lift = torch.logsumexp(z.unsqueeze(2) + t * U, 1) - base
            value = -slope * t - (w * (lift - t * mean)).sum(0).view(K, M) / cfg.omega
            better = value > net
            net = torch.where(better, value, net)
            charge = torch.where(better, (w * (lift - t * low)).sum(0).view(K, M), charge)
    else:
        q = 0.5 * (1.0 + cfg.rho_D) / cfg.omega * curvature
        t = torch.where(q > 0, -slope / (2.0 * q).clamp_min(1e-300), torch.ones_like(q)).clamp(0.0, 1.0)
        net, charge = -slope * t - q * t * t, contract * t
        if kind == "window":
            U, p = system._window_U(ctx, l, info["Hbar"], rows, roles, info["D"], blocks)
            envelope = (w * ((p.unsqueeze(2) * U).sum(1) - U.min(1).values)).sum(0).view(K, M)
            charge = torch.minimum(charge, envelope * t + 0.5 * curvature * t * t)
    net = torch.where((contract > 0) & (slope < 0), net, torch.zeros_like(net)).clamp_min(0.0)
    best, where = net.max(1)
    paid = charge.gather(1, where.view(-1, 1)).squeeze(1)
    return best.cpu().numpy(), torch.where(best > 0, paid, torch.zeros_like(paid)).cpu().numpy()


def run_placement(system: _api.RTTSystem, env: _api.BaseEnv, cfg: _api.RTTConfig, episodes: int, seed: int) -> dict:
    """Efficiency placement.  On replayed fitting episodes (policy executed with uniform
    caps), every (depth, role) cell is scored by the gain per certified nat of its best
    single-candidate step (``replay_cells``).  Caps are then water-filled in order of
    efficiency until the expected per-call spend reaches expected_spend_frac * H+."""
    K = cfg.K_roles
    T = cfg.T
    gain = np.zeros((T, K))
    spend = np.zeros((T, K))
    real_gain = np.zeros((T, K))
    real_spend = np.zeros((T, K))
    ratios: Dict[int, List[np.ndarray]] = {l: [] for l in range(T + 1)}
    Lgm: Dict[int, List[float]] = {l: [] for l in cfg.open_depths()}
    spec = _api.PolicySpec(name="placement", kind="rtt", H_plus=cfg.H_plus, H_row=cfg.H_row, caps_key="caps_train")
    gen = env.generator
    t0 = time.time()
    for s in range(episodes):
        ctx = env.build(gen.make("placement", "fit", "mixture", s))
        system.prepare_call(ctx, time_prefix=False)

        def hook(info):
            best_gain, paid = replay_cells(system, ctx, info)
            gain[info["l"]] += best_gain
            spend[info["l"]] += paid

        def post(info):
            l = info["l"]
            g_true = _api.true_slope_field(system, ctx, l, info["Hbar"])[info["rows"]]
            D = info["D"]
            roles = info["roles"]
            t = info["t"]
            lam_rows = info["lam"][info["rows"]]
            for k in info["active"]:
                sel = roles == k
                vk = torch.einsum("m,mnd->nd", torch.from_numpy(t[k].astype(np.float32)).to(D.device), D[:, sel])
                real_spend[l, k] += float((lam_rows[sel] * torch.linalg.norm(vk, dim=1)).sum().item())
                real_gain[l, k] += -float((vk * g_true[sel]).sum().item())

        res = system.run(ctx, spec, hook=hook, post_hook=post)
        if s < max(1, min(episodes, cfg.growth_calls)):
            for j, rr in seeded_growth_ratios(system, ctx, cfg.H_row).items():
                ratios.setdefault(j, []).append(rr)
        for l, rec in res.records.items():
            if rec.L_gm == rec.L_gm:
                Lgm.setdefault(l, []).append(rec.L_gm)
        if (s + 1) % max(1, episodes // 10) == 0:
            _api.log(f"[PLACEMENT] replay {s+1}/{episodes} ({time.time()-t0:.0f}s)")
    eff = np.where(spend > 0, gain / np.maximum(spend, 1e-300), -np.inf)
    growth = np.ones(T + 1)
    for l in range(T + 1):
        if ratios.get(l):
            growth[l] = float(np.quantile(np.concatenate(ratios[l]), cfg.growth_quantile))
    Lbar = {l: float(np.quantile(v, cfg.growth_quantile)) for l, v in Lgm.items() if v}
    Pi = _api.scalar_growth({l: Lbar.get(l, system.w_norm) for l in range(T)}, cfg.alpha, cfg.tau, T)
    admissible = {l: bool(Pi.get(l, 1.0) <= cfg.Pi_max) for l in cfg.open_depths()}
    budget = cfg.expected_spend_frac * cfg.H_plus
    per_call_spend = spend / max(1, episodes)
    cells = [(eff[l, k], l, k) for l in cfg.open_depths() for k in range(K)
             if admissible.get(l, False) and np.isfinite(eff[l, k]) and eff[l, k] > 0]
    cells.sort(reverse=True)
    caps = np.zeros((T, K))
    used = 0.0
    water = None
    for e, l, k in cells:
        s_ = per_call_spend[l, k]
        if used + s_ <= budget or used == 0.0:
            caps[l, k] = cfg.cap_max
            used += s_
        else:
            frac = max(0.0, (budget - used) / max(s_, 1e-300))
            if frac > 0:
                caps[l, k] = cfg.cap_max * min(1.0, frac)
                used += s_ * min(1.0, frac)
            water = e
            break
    caps_spend = np.zeros((T, K))
    smax = spend[cfg.open_first:].max() if spend[cfg.open_first:].size else 0.0
    if smax > 0:
        for l in cfg.open_depths():
            if admissible.get(l, False):
                caps_spend[l] = cfg.cap_max * spend[l] / smax
    tot = caps * per_call_spend
    ssum = float(tot.sum())
    share = {l: (float(tot[l].sum() / ssum) if ssum > 0 else 0.0) for l in cfg.open_depths()}
    tot_s = caps_spend * per_call_spend
    ssum_s = float(tot_s.sum())
    share_spend = {l: (float(tot_s[l].sum() / ssum_s) if ssum_s > 0 else 0.0) for l in cfg.open_depths()}
    return {"caps": caps, "caps_spend": caps_spend, "growth": growth, "trust_share": share,
            "trust_share_spend": share_spend, "efficiency": eff, "gain": gain, "spend": spend,
            "realized_gain": real_gain, "realized_spend": real_spend,
            "admissible": admissible, "Pi": Pi, "Lbar_q95": Lbar, "water_level": water,
            "expected_spend_used": used, "episodes": episodes}

