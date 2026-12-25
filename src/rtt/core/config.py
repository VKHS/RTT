# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Method configuration, registered members, and explicit design choices."""
from __future__ import annotations

from ._imports import (
    Dict,
    List,
    Optional,
    Path,
    Tuple,
    copy,
    dataclass,
    dataclasses,
    math,
)
from . import api as _api

# ----------------------------------------------------------------------------
# Registered configuration (Table 7 and Sections 2-4 of the manuscript)
# ----------------------------------------------------------------------------

@dataclass
class RTTConfig:
    # --- incumbent (Sec. 2.2, Table 7) ---
    T: int = 32
    alpha: float = 0.1
    tau: float = 0.9
    w_spec: float = 1.6                 # ||W||_2 of the transport (registered checkpoint property)
    hidden: int = 256                   # state width d (not specified in the manuscript)
    enc_hidden: int = 512
    enc_dropout: float = 0.2
    head_dropout: float = 0.1
    activation: str = "tanh"            # 'tanh' (main family) or 'identity' (APPNP-type linear diffusion)
    inc_epochs: int = 600
    inc_lr: float = 2e-3
    inc_wd: float = 5e-4
    inc_label_smoothing: float = 0.05
    inc_patience: int = 80
    inc_holdout_frac: float = 0.05
    inc_eval_every: int = 5
    temp_min: float = 0.05
    temp_max: float = 20.0
    use_node_year: bool = False

    # --- budgets and contract (Table 7) ---
    H_plus: float = 0.05                # per-call one-sided budget (selected member 25*zeta)
    H_row: float = 1.0                  # per-node floor, nats
    zeta: float = 0.002                 # registered regression tolerance
    p_star: float = 0.02                # regression-rate target
    delta: float = 0.05                 # statistical level
    delta_cov: float = 0.1              # nominal fixed-member trajectory miscoverage
    K_roles: int = 8
    b_window: int = 4
    M_cand: int = 2
    open_first: int = 16                # open depths open_first..T-1
    row_trim: float = 0.8               # Delta-bar
    row_trim_nats: float = 0.0          # > 0: Delta-bar = row_trim_nats / Gamma_Delta, the same terminal effect on any incumbent
    exact_row_price: bool = True        # a row's last step is certified by its exact one-sided price (False: Gamma * radius)
    omega: float = 0.9                  # safety factor
    rho_D: float = 1e-3                 # curvature inflation
    rho_x: float = 1e-6                 # physical regulariser
    spectral_rank: int = 8
    spectral_rank_tight: int = 32
    spectral_bound: str = "eig"         # Lemma 1 eigenvalue: 'eig', or 'power' (repeated squaring, slightly larger)
    Pi_max: float = 20.0                # admissibility cap on contract growth
    growth_quantile: float = 0.95       # growth proxy percentile
    growth_calls: int = 64              # replay calls used for the seeded growth proxy
    n_r: int = 512                      # calibration episodes per depth
    calibration_cone: bool = True       # score slope errors over the steps the gate can take (False: in all directions)
    probes_per_sign: int = 16
    field_basis: str = "adjoint"        # slope field: 'adjoint' (incumbent's backward recursion) or 'hops' (P^T only)
    adjoint_refresh: int = 8            # contract depths served by one backward recursion
    posterior_inputs: str = "state"     # posterior head reads the 'state' (as the corrector does) or its 'lens' only
    proposal_kind: str = "bank"         # 'bank' (manuscript: bank prior + signed attention), residual 'adapter', or 'frontier'
    frontier_budgets: Tuple[float, ...] = (0.02, 0.05)   # call budgets whose frontier points the 'frontier' proposal suggests
    adapter_hidden: int = 128
    bank_size: int = 16
    att_dim: int = 32
    head_hidden: int = 128
    nq: int = 4096
    kappa_train: float = 2.0            # provisional radius used before calibration
    provisional_inflation: float = 1.0  # multiplies provisional factors (tests use 0.7)
    provisional_seed_frac: float = 1.0  # cap-seeded radius = frac * H_row / Gamma
    cov_floor_rel: float = 1e-6
    cov_reg_rel: float = 1e-8

    # --- solver ---
    gauge_angles: int = 64
    solver_tol: float = 1e-11
    solver_max_newton: int = 60
    smoothing_rel: float = 0.01          # log(C)/beta <= smoothing_rel * budget
    smoothing_beta_min: float = 1e3
    smoothing_beta_max: float = 1e7
    tie_tol: float = 1e-12

    # --- numerical allowances of the checker (Appendix G) ---
    rel_inflation64: float = 1e-9
    abs_inflation64: float = 1e-15
    f32_tanh_ulps: float = 4.0
    f32_exp_ulps: float = 4.0
    reference_dtype: str = "float64"     # arithmetic of the reference continuation past the shared state
    budget_reserve: float = 0.01         # share of H+ kept for the checker's numerical allowances
    min_descent: float = 1e-6            # nats: a step predicted to gain less is not executed

    # --- registered perturbation generator (Sec. 4.1) ---
    degree_quantile: float = 0.25
    degree_edge_drop: float = 0.5
    cache_fraction: float = 0.5
    noise_sigma: float = 0.5
    edge_dropout: float = 0.3
    stress_fraction: float = 0.3
    stale_year_cutoff: int = 2018        # 'real cache' = historical states on the <=2018 snapshot
    audit_year: int = 2019               # test year split into development, final-audit and reserved pools
    transfer_year: int = 2020            # first year of the separate transfer cohort

    # --- phase-2 training and replay ---
    proposal_episodes: int = 3072
    head_episodes: int = 6144
    joint_episodes: int = 0              # > 0: phase two then trains proposal and heads through the executed gate
    lr_joint: float = 5e-4               # proposal step size of that joint phase
    lr_heads: float = 1e-3
    lr_schedule: str = "constant"        # of every learned part, correctors included: 'constant' or 'cosine' (to zero)
    node_weight_loss: str = "gain"       # node weights minimise the loss change of the scaled step ('sign': BCE on its sign)
    lr_proposal: float = 5e-4
    proposal_price_weight: float = 0.0   # weight of the raw update's one-sided price S+ in its training loss
    proposal_depths: Tuple[int, ...] = ()    # depths of the raw update and its warm start (empty: every open depth)
    proposal_raw_weight: float = 1.0     # weight of each candidate in the raw update; cap/M = 0.5 stays in the hull
    proposal_price_target: float = 0.0   # > 0: that weight becomes a dual variable that holds S+ at this value
    proposal_dual_step: float = 0.005    # ascent step of that dual variable
    proposal_scale_lr: float = 10.0      # step-size multiple of the proposal's per-depth log-scales
    wd_heads: float = 1e-5
    corrector_hops: Tuple[int, ...] = (2, 4, 8)
    corrector_episodes: int = 0          # training calls of every corrector (0: head_episodes)
    primary_corrector: str = "corr_2hop_rows"   # the strongest one-pass corrector on development calls
    ft_lr: float = 2e-4
    placement_episodes: int = 2048
    cap_max: float = 1.0
    cap_init: float = 1.0
    expected_spend_frac: float = 1.0
    placement_charge: str = "certified"      # certified: as the gate bills a step; contract: first release
    crossfit_folds: int = 5
    crossfit_episodes: int = 2048

    # --- evaluation (Sec. 4, App. D) ---
    selection_pool_calls: int = 1024
    audit_N_mixture: int = 2048
    audit_N_component: int = 4096
    dev_N: int = 2048
    transfer_N: int = 2048
    reserved_nodes: int = 8192
    development_share: float = 0.5      # of the audit-year papers left after the reserved ones; the rest is audited
    update_from_year: int = 0           # > 0: fitting papers from this year on train the update, older ones the network
    node_inspect: int = 4096
    min_certified_mean: float = 3.0e-3
    min_certified_mean_tol: float = 1.5e-3
    release_accuracy_drop: float = 0.1   # percentage points: a larger call-level drop is an auxiliary event
    release_flip_fraction: float = 0.01  # a larger share of negative flips in a call is an auxiliary event
    frontier_grid: int = 48
    diag_exact_depth_calls: int = 256
    checker_planted_violations: int = 10000
    checker_hp_certificates: int = 20    # certificates re-evaluated in 50-digit arithmetic
    call_sizes: Tuple[int, ...] = (64, 256, 1024, 4096)
    members: Tuple[str, ...] = ("all",)    # library members of this suite, in the library's fixed order
    swaps: Tuple[str, ...] = ("all",)      # one-swap variants calibrated and audited by this suite
    swap_calls: int = 0                    # first mixture calls on which the swaps are audited (0: every call)
    guarded: Tuple[str, ...] = ("raw", "ft_same_labels", "ft_pct")    # updates also audited inside rtt.guard
    correctors: Tuple[str, ...] = ("all",)     # one-pass correctors to train and audit, besides the primary one
    row_budgets: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, float("inf"))
    budget_sweep_multipliers: Tuple[float, ...] = (1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0)
    planted_gammas: Tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
    planted_fraction: float = 0.3
    planted_head_episodes: int = 0       # head training under each planted label law (0: head_episodes / 8)
    planted_proposal_episodes: int = 0   # > 0: the proposal is trained again under each planted label law

    # --- bookkeeping ---
    seed: int = 1
    scale_name: str = "full"

    def open_depths(self) -> List[int]:
        return list(range(self.open_first, self.T))

    def window_start(self) -> int:
        return self.T - self.b_window

    def depth_kind(self, l: int) -> str:
        if l == self.T - 1:
            return "last"
        if l >= self.T - self.b_window:
            return "window"
        return "contract"

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        return d


# Behaviour of the first release, for fields that its stored configurations do not
# contain. A suite is always reloaded with the arithmetic and the basis it was run with.
FIRST_RELEASE_DEFAULTS = {"spectral_bound": "eig", "field_basis": "hops", "adjoint_refresh": 8,
                          "proposal_kind": "bank", "proposal_depths": (), "proposal_raw_weight": 1.0,
                          "proposal_price_weight": 0.0, "proposal_price_target": 0.0,
                          "proposal_scale_lr": 1.0, "joint_episodes": 0,
                          "audit_year": 2019, "transfer_year": 2020,
                          "reference_dtype": "float32", "budget_reserve": 0.0, "min_descent": 0.0,
                          "posterior_inputs": "lens", "members": ("all",), "swaps": ("all",), "swap_calls": 0,
                          "corrector_episodes": 0, "primary_corrector": "corr_2hop_rows", "guarded": (),
                          "placement_charge": "contract", "exact_row_price": False, "node_weight_loss": "sign",
                          "calibration_cone": False}


def restored_config(values: dict) -> RTTConfig:
    """The configuration that a suite manifest describes."""
    cfg = RTTConfig()
    for name, value in {**FIRST_RELEASE_DEFAULTS, **values}.items():
        if hasattr(cfg, name):
            setattr(cfg, name, tuple(value) if isinstance(getattr(cfg, name), tuple) else value)
    return cfg


def scaled_config(scale: str, base: Optional[RTTConfig] = None) -> RTTConfig:
    """'full' uses the manuscript's episode counts; 'pilot' shrinks every episode
    count for an end-to-end dry run on the cluster; 'preflight' is the tiny
    synthetic semantic self-test used by the prepare stage."""
    cfg = copy.deepcopy(base) if base is not None else RTTConfig()
    cfg.scale_name = scale
    if scale == "full":
        return cfg
    if scale == "pilot":
        cfg.inc_epochs = 300
        cfg.proposal_episodes = 256
        cfg.head_episodes = 512
        cfg.placement_episodes = 128
        cfg.crossfit_episodes = 256
        cfg.n_r = 64
        cfg.selection_pool_calls = 96
        cfg.audit_N_mixture = 192
        cfg.audit_N_component = 96
        cfg.dev_N = 96
        cfg.transfer_N = 96
        cfg.diag_exact_depth_calls = 16
        cfg.checker_planted_violations = 500
        return cfg
    if scale == "preflight":
        cfg.hidden = 24
        cfg.enc_hidden = 32
        cfg.inc_epochs = 40
        cfg.inc_patience = 20
        cfg.inc_eval_every = 5
        cfg.nq = 96
        cfg.bank_size = 8
        cfg.att_dim = 8
        cfg.head_hidden = 32
        cfg.probes_per_sign = 4
        cfg.spectral_rank = 4
        cfg.spectral_rank_tight = 8
        cfg.proposal_episodes = 24
        cfg.head_episodes = 32
        cfg.placement_episodes = 12
        cfg.crossfit_episodes = 16
        cfg.crossfit_folds = 2
        cfg.n_r = 24
        cfg.selection_pool_calls = 20
        cfg.audit_N_mixture = 24
        cfg.audit_N_component = 12
        cfg.dev_N = 12
        cfg.transfer_N = 12
        cfg.reserved_nodes = 192
        cfg.node_inspect = 96
        cfg.diag_exact_depth_calls = 4
        cfg.checker_planted_violations = 200
        cfg.checker_hp_certificates = 8
        cfg.call_sizes = (32, 96)
        cfg.frontier_grid = 24
        cfg.gauge_angles = 32
        cfg.planted_gammas = (0.0, 0.3)
        return cfg
    raise ValueError(f"unknown scale {scale}")


def config_from_args(args) -> RTTConfig:
    """Scale defaults followed by explicit, frozen JSON overrides."""
    cfg = scaled_config(args.scale)
    path = getattr(args, "config", None)
    if path:
        values = _api.read_json(Path(path))
        if not isinstance(values, dict):
            raise _api.RTTFailure("PREREQUISITE", "--config must contain one JSON object")
        allowed = {f.name for f in dataclasses.fields(RTTConfig)} - {"scale_name", "seed"}
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise _api.RTTFailure("PREREQUISITE", f"Unknown or reserved config keys: {unknown}")
        for name, value in values.items():
            current = getattr(cfg, name)
            if isinstance(current, tuple):
                if not isinstance(value, list):
                    raise _api.RTTFailure("PREREQUISITE", f"{name} must be a JSON list")
                value = tuple(value)
            elif isinstance(current, bool):
                if not isinstance(value, bool):
                    raise _api.RTTFailure("PREREQUISITE", f"{name} must be Boolean")
            elif isinstance(current, int):
                if not isinstance(value, int) or isinstance(value, bool):
                    raise _api.RTTFailure("PREREQUISITE", f"{name} must be an integer")
            elif isinstance(current, float):
                if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value):
                    raise _api.RTTFailure("PREREQUISITE", f"{name} must be finite numeric")
                value = float(value)
            setattr(cfg, name, value)
    cfg.seed = int(args.seed)
    if not (cfg.T > 0 and 0 <= cfg.open_first < cfg.T and 1 <= cfg.b_window <= cfg.T):
        raise _api.RTTFailure("PREREQUISITE", "Require T>0, 0<=open_first<T and 1<=b_window<=T")
    if cfg.K_roles != 8 or cfg.M_cand != 2:
        raise _api.RTTFailure("PREREQUISITE", "The native role/candidate construction requires K_roles=8, M_cand=2")
    if not cfg.stale_year_cutoff < cfg.audit_year < cfg.transfer_year:
        raise _api.RTTFailure("PREREQUISITE", "Require stale_year_cutoff < audit_year < transfer_year")
    if not (0 <= cfg.alpha <= 1 and 0 <= cfg.tau <= 1 and 0 < cfg.omega < 1):
        raise _api.RTTFailure("PREREQUISITE", "Invalid diffusion coefficients or safety factor")
    if not (cfg.H_plus >= 0 and cfg.H_row > 0 and cfg.rho_x > 0 and cfg.rho_D >= 0):
        raise _api.RTTFailure("PREREQUISITE", "Invalid budget or regularizer")
    for name in ("hidden", "enc_hidden", "head_hidden", "nq", "n_r", "bank_size", "att_dim", "probes_per_sign"):
        if getattr(cfg, name) <= 0:
            raise _api.RTTFailure("PREREQUISITE", f"{name} must be positive")
    for name in ("delta", "delta_cov", "p_star"):
        if not 0 < getattr(cfg, name) < 1:
            raise _api.RTTFailure("PREREQUISITE", f"{name} must be in (0,1)")
    if cfg.spectral_bound not in ("eig", "power"):
        raise _api.RTTFailure("PREREQUISITE", "spectral_bound must be 'eig' or 'power'")
    if cfg.placement_charge not in ("certified", "contract"):
        raise _api.RTTFailure("PREREQUISITE", "placement_charge must be 'certified' or 'contract'")
    if cfg.lr_schedule not in ("constant", "cosine") or cfg.node_weight_loss not in ("gain", "sign"):
        raise _api.RTTFailure("PREREQUISITE", "lr_schedule must be 'constant' or 'cosine', node_weight_loss 'gain' or 'sign'")
    if cfg.field_basis not in ("adjoint", "hops") or cfg.adjoint_refresh < 1 or cfg.proposal_price_weight < 0:
        raise _api.RTTFailure("PREREQUISITE", "Invalid field basis, refresh interval or proposal price weight")
    if cfg.proposal_kind not in ("bank", "adapter", "frontier") or cfg.adapter_hidden < 1:
        raise _api.RTTFailure("PREREQUISITE", "proposal_kind must be 'bank', 'adapter' or 'frontier' with adapter_hidden >= 1")
    if len(cfg.frontier_budgets) != 2 or min(cfg.frontier_budgets) <= 0 or cfg.row_trim_nats < 0:
        raise _api.RTTFailure("PREREQUISITE", "frontier_budgets needs two positive budgets and row_trim_nats must not be negative")
    if not 0 < cfg.development_share < 1:
        raise _api.RTTFailure("PREREQUISITE", "development_share must lie strictly between 0 and 1")
    if not 0 < cfg.proposal_raw_weight <= 1:
        raise _api.RTTFailure("PREREQUISITE", "proposal_raw_weight must lie in (0, 1]")
    if not set(cfg.proposal_depths) <= set(cfg.open_depths()):
        raise _api.RTTFailure("PREREQUISITE", "proposal_depths must be open depths")
    if not (cfg.proposal_scale_lr > 0 and cfg.proposal_dual_step > 0 and cfg.proposal_price_target >= 0):
        raise _api.RTTFailure("PREREQUISITE", "Invalid proposal step sizes or price target")
    names = {m.name for m in default_library()}
    if set(cfg.members) - names - {"all"} or not ({"all", "m4_25zeta"} & set(cfg.members)):
        raise _api.RTTFailure("PREREQUISITE", f"members must be 'all' or a subset of {sorted(names)} with m4_25zeta, "
                                              "the reporting member")
    if set(cfg.swaps) - set(_api.SWAPS) - {"all"} or cfg.swap_calls < 0:
        raise _api.RTTFailure("PREREQUISITE", f"swaps must be 'all' or a subset of {sorted(_api.SWAPS)}, and "
                                              "swap_calls nonnegative")
    if not (cfg.release_accuracy_drop > 0 and 0 < cfg.release_flip_fraction < 1 and cfg.checker_hp_certificates >= 1):
        raise _api.RTTFailure("PREREQUISITE", "Invalid auxiliary release thresholds or number of 50-digit checks")
    if cfg.primary_corrector not in {name for name, _, _ in _api.CORRECTOR_SPECS} or cfg.corrector_episodes < 0:
        raise _api.RTTFailure("PREREQUISITE", "Unknown primary_corrector or negative corrector_episodes")
    if cfg.joint_episodes < 0 or not cfg.lr_joint > 0:
        raise _api.RTTFailure("PREREQUISITE", "Require joint_episodes >= 0 and lr_joint > 0")
    if cfg.posterior_inputs not in ("state", "lens"):
        raise _api.RTTFailure("PREREQUISITE", "posterior_inputs must be 'state' or 'lens'")
    if cfg.reference_dtype not in ("float32", "float64"):
        raise _api.RTTFailure("PREREQUISITE", "reference_dtype must be 'float32' or 'float64'")
    if not (0 <= cfg.budget_reserve < 1 and cfg.min_descent >= 0):
        raise _api.RTTFailure("PREREQUISITE", "Require 0 <= budget_reserve < 1 and min_descent >= 0")
    if cfg.activation not in ("tanh", "identity"):
        raise _api.RTTFailure("PREREQUISITE", "Only tanh and the declared linear ablation are implemented")
    return cfg


# ----------------------------------------------------------------------------
# Library of members (Appendix D, 'Selection'): ordered least -> most aggressive
# ----------------------------------------------------------------------------

@dataclass
class MemberSpec:
    name: str
    H_plus_mult: float           # H+ = mult * zeta
    radii_mode: str = "sequential"   # 'sequential' (trajectory-valid) or 'per_depth'
    delta_cov: float = 0.1
    per_depth_q: float = 0.1
    selectable: bool = True
    note: str = ""

    def H_plus(self, cfg: RTTConfig) -> float:
        return float(self.H_plus_mult) * cfg.zeta


def default_library() -> List[MemberSpec]:
    return [
        MemberSpec("m1_tolerance_point", 1.0, note="H+ = zeta: regression event ruled out deterministically"),
        MemberSpec("m2_5zeta", 5.0),
        MemberSpec("m3_10zeta", 10.0),
        MemberSpec("m4_25zeta", 25.0, note="manuscript's selected member"),
        MemberSpec("m5_50zeta", 50.0),
        MemberSpec("m6_per_depth_25zeta", 25.0, radii_mode="per_depth", selectable=False,
                   note="per-depth radii (q=0.1 per depth); Theorem 1(iii) not claimed; placed last"),
    ]


def registered_library(cfg: RTTConfig) -> List[MemberSpec]:
    """The members that this suite declared, in the fixed order of the library."""
    return [m for m in default_library() if "all" in cfg.members or m.name in cfg.members]


# ----------------------------------------------------------------------------
# Implementation choices where the manuscript leaves a detail unspecified.
# Emitted with every run so that the recreation is auditable.
# ----------------------------------------------------------------------------
IMPLEMENTATION_CHOICES: List[Dict[str, str]] = [{'id': 'IC01',
  'topic': 'state width and encoder',
  'manuscript': 'H0 = Enc(X); width not stated',
  'choice': 'd=256 state, 2-layer ReLU MLP encoder (512 hidden), features standardised with official-train '
            'statistics'},
 {'id': 'IC02',
  'topic': 'transport normalisation',
  'manuscript': 'P row-stochastic',
  'choice': 'P = D^-1 (A + I) on the symmetrised citation graph; W shared across depths and rescaled using '
            'float64 SVD at export to target spectral norm 1.6. The measured exported norm is logged.'},
 {'id': 'IC03',
  'topic': 'role blocks',
  'manuscript': 'K = 8 role blocks (assignment rule not stated)',
  'choice': 'label-free roles: {scored row, support row} x quartile of logit-lens confidence at H-bar_{l+1}; '
            'quartile thresholds registered on fitting calls before head training'},
 {'id': 'IC04',
  'topic': 'field head',
  'manuscript': 'field head g-hat_l on the executed support',
  'choice': 'g_hat = beta_0 G_l with a softplus coefficient head. '
            'G_l is the learned residual w*(p_lens-posterior)*A_eff^T on scored rows, taken back through '
            "T-l-1 steps of the incumbent's own backward recursion with the current depth's activation "
            'derivatives standing in for the later ones (field_basis=adjoint). One recursion serves up to '
            'adjoint_refresh contract depths; window depths recompute it in at most three steps. '
            'field_basis=hops keeps the earlier basis sum_{h=0}^2 beta_h (P^T)^h E0 + beta_s '
            '(Lambda_provisional/Gamma) E_self. No incumbent endpoint or '
            'reference-trajectory adjoint is a deployment input. Trained with full reference-tail slope '
            'targets.'},
 {'id': 'IC05',
  'topic': 'covariance head',
  'manuscript': 'block-diagonal covariance head Sigma-hat_x',
  'choice': 'per-row isotropic variance sigma_i^2 (softplus MLP) mapped to Sigma_x,k = Q_k^T diag(sigma^2) Q_k '
            '+ reg; trained by block Gaussian NLL of slope errors'},
 {'id': 'IC06',
  'topic': 'node-weight head',
  'manuscript': "theta_i in [0,1] scales a row's candidates",
  'choice': 'sigmoid MLP on features of the norm-trimmed hull; trained to minimise the loss change of the scaled '
            "centre of the row's hull: exact at the last depth, slope plus curvature bound before it"},
 {'id': 'IC07',
  'topic': 'solver',
  'manuscript': 'bisection on the budget multiplier with a coupled convex solve',
  'choice': 'Primal log-barrier Newton solver over auxiliary candidate coefficients, with physical '
            'displacement objective. A polygonal majorant approximates the contract norm, and log-sum-exp '
            'upper approximations handle classwise maxima. These are conservative numerical solver '
            'approximations, not an exact implementation of the manuscript multiplier-bisection solver. Both '
            'convex window branches are solved independently; the final checker recomputes charges. Finite '
            'solver tolerance does not establish exact representation invariance.'},
 {'id': 'IC08',
  'topic': 'provisional contracts',
  'manuscript': 'provisional tube with cap-seeded provisional factors',
  'choice': 'at each open depth the rank-k interval factor is computed at the current pre-activations with '
            'radius P(r~ + H_row/Gamma) and reused for all remaining depths to form Lambda~, Xi~; the same '
            'factor updates r~'},
 {'id': 'IC09',
  'topic': 'directed rounding',
  'manuscript': 'float64 checker with directed rounding',
  'choice': 'Research float64 checker with explicit float32 residual/continuation error models and '
            'conservative numeric inflation. This is not operation-level validated directed rounding; '
            'eigensolver and tanh/JVP error assumptions are not universally proved. CERTIFICATE_STATUS '
            'accompanies outputs. Tests establish only tested-instance behavior, not universal floating-point '
            'soundness.'},
 {'id': 'IC21',
  'topic': 'reference arithmetic and accumulation lengths',
  'manuscript': "allowance for the forward error of the incumbent's own float32 continuation, with factors "
                'gamma_m for the relevant accumulation length m',
  'choice': 'The accumulation length of a row is its own number of stored neighbours plus d + 2. By default '
            '(reference_dtype=float64) the reference continuation is evaluated in float64 from the last state '
            'it shares with the executed pass, in the fallback as well as in the evaluation, so its worst-case '
            'error is negligible. reference_dtype=float32 keeps the manuscript reference; its worst-case '
            'allowance grows with the largest accumulation lengths and with the contracts, and can exceed the '
            'whole budget although the actual float32 error is around 1e-6.'},
 {'id': 'IC22',
  'topic': 'steps below numerical resolution',
  'manuscript': 'not stated',
  'choice': 'A step whose robust predicted decrease is below min_descent (1e-6 nats) is not executed: its '
            'displacement is comparable to the float32 rounding of the state it is added to, and the '
            'recomputed descent predicate would then decide on rounding noise. The executor spends at most '
            '(1 - budget_reserve) H+, and always leaves twice the allowance that the checker adds for '
            'single-precision logits, which does not shrink with the budget.'},
 {'id': 'IC23',
  'topic': 'row bound of the last step',
  'manuscript': 'max_i Gamma_Delta r_{T,i} <= H_row',
  'choice': 'the smaller of that bound and Gamma_Delta times the radius before the last step plus the exact '
            'one-sided price of the last step for the row (triangle inequality of D_inf); the gate scales '
            'candidates at the last depth to the same allowance; exact_row_price=False restores the '
            'manuscript bound'},
 {'id': 'IC25',
  'topic': 'calibration score',
  'manuscript': 'joint Mahalanobis norm of the slope error in physical coordinates',
  'choice': 'the largest value of error.t / ||S^(1/2) t|| over coefficients t >= 0, the steps that the gate can '
            'take; it implies the same robust inequality for those steps with a smaller radius; '
            'calibration_cone=False restores the manuscript score'},
 {'id': 'IC24',
  'topic': 'frontier proposal (optional)',
  'manuscript': 'Theorem 2(i): an optimum floor-projects the posterior at water-filled budgets',
  'choice': 'proposal_kind="frontier": a learned posterior with the inputs of the strongest one-pass corrector '
            'is projected at two call budgets, and the shortest displacements that reach the two predictions '
            'through the affine head are the candidates of the last depth. The ungated update is their average.'},
 {'id': 'IC10',
  'topic': 'perturbation generator',
  'manuscript': 'clean, degree-shift, real-cache, feature-noise, edge-dropout; severe stress rewrites 30% of '
                'rows at T/2',
  'choice': 'degree: queries from the lowest-degree quartile of the pool, incident edges dropped w.p. 0.5; '
            'cache: 50% of non-query rows replaced at every depth by historical states computed on the <=2018 '
            'snapshot; noise: N(0, 0.5^2) on standardised features; dropout: 30% of undirected edges; stress: '
            '30% of rows at depth 16 overwritten by clean depth-16 states of random other nodes'},
 {'id': 'IC11',
  'topic': 'proposal training',
  'manuscript': 'phase two trains the proposal through the executed gate',
  'choice': 'Native proposal warm-start: raw norm-trimmed update minimizes training-label CE, '
            'plus proposal_price_weight times its exact one-sided price S+ against the incumbent. With '
            'proposal_price_target > 0 the weight is a dual variable, raised while S+ exceeds the target, so the '
            'raw update is trained at the budget at which it will be served. proposal_depths restricts the raw '
            'update and its warm start to the listed depths, for example to the last one, where admission has an '
            'exact price and spends most of its budget. With proposal_raw_weight = 1 both candidates are added in '
            'full, as in the manuscript, although admission allows only combinations with sum_m t_m <= cap; at '
            'cap/M the raw update is the centre of that hull, so admission can execute it unchanged. The per-depth '
            'log-scales take steps proposal_scale_lr times larger, because Adam moves a log-scale by at most '
            'about its step size and the scales start at 0.05. Heads are then '
            'fitted on trajectories generated by the current executed gate with true reference-tail slope '
            'supervision. With joint_episodes > 0 phase two continues on proposal and heads together: every '
            'episode is executed by the gate, then replayed differentiably with the solver output, node weights '
            'and row allowances held fixed, and the proposal descends the CE of the replayed prediction plus its '
            'price. Holding the solver output fixed replaces the implicit differentiation of Appendix B, so no '
            'equivalence of learned weights or reported gains is claimed. The raw comparators keep the '
            'warm-started proposal.'},
 {'id': 'IC12',
  'topic': 'external proposals',
  'manuscript': 'GPR-GNN, Co-GNN, AMP, GTrans, Matcha, TSA, STEM, retrained incumbent, LoRA-16',
  'choice': 'implemented: retrained incumbent (v2), LoRA-16 weight delta, GPR-GNN adapter, and a generic '
            'exported-state interface; Co-GNN, AMP, GTrans, Matcha, TSA, STEM require upstream code and are '
            'reported NOT_IMPLEMENTED'},
 {'id': 'IC13',
  'topic': 'path-length influence',
  'manuscript': 'beyond-two-hop rows via the tangent basis',
  'choice': 'influence graded by neighbour-hop count along tangent paths (self-loop steps do not increase the '
            'grade); reported as path-length grading'},
 {'id': 'IC15',
  'topic': 'posterior head',
  'manuscript': "posterior head p-hat_B estimates p^B for the field's inputs",
  'choice': 'A per-depth posterior softmax(log lens + MLP(features)) feeds the state-local field. Besides the '
            'row and support-function features it reads the executed state, its one-hop mean and two hops of the '
            'logit lens (posterior_inputs=state), the same state information that the strongest one-pass '
            'corrector reads; posterior_inputs=lens restores the logit-lens summaries alone. It is trained using '
            'fitting-label CE. The deployment path does not compute a second full incumbent trajectory.'},
 {'id': 'IC16',
  'topic': 'growth proxy Pi-hat_l',
  'manuscript': '95th percentile over rows and development calls of the ratio of terminal to depth-l '
                'provisional radius',
  'choice': 'the provisional tube with cap-seeded provisional factors along the incumbent trajectory is seeded '
            'with a unit radius at each state depth j and propagated to T; Pi-hat_j is the 95th percentile of '
            'r_T / r_j over rows and the first 64 placement-replay calls (defined even when the replay policy '
            'takes no step)'},
 {'id': 'IC17',
  'topic': 'trust rule and the radius',
  'manuscript': 'matched TR replaces the field, robust model and solver by a learned trust scale',
  'choice': 'TR steps do not depend on the calibrated radius (an infinite radius closes a depth only for the '
            'learned robust RTT step)'},
 {'id': 'IC18',
  'topic': 'certified-efficiency placement',
  'manuscript': 'caps placed by certified efficiency (replacing spend-based caps adds about +0.3)',
  'choice': 'on replayed fitting calls every (depth, role) cell is scored by the best net gain of a scaled '
            'step along one of its candidates (full-loss slopes and the remainder of the gate objective), '
            'divided by the charge that the gate would book for it: the contract at early depths, the smaller of '
            'contract and envelope in the window, the exact one-sided price at the last depth; caps are '
            'water-filled in decreasing efficiency until the expected per-call charge reaches H+; a depth is '
            'admissible when its scalar contract growth with the 95th-percentile interval factor is <= Pi_max; '
            'trust shares pi_l are the resulting expected-charge shares'},
 {'id': 'IC14',
  'topic': 'latency and FLOPs',
  'manuscript': 'A100 80GB, 41.6 ms incumbent pass',
  'choice': 'Actual synchronized wall-clock measurements on the executing hardware; includes prefix, '
            'current-state feature preparation, proposal preparation, adapted execution, numerical checking '
            'and measured fallback. Cold environment/cache construction is outside per-call timing and must be '
            'reported separately. FLOPs are analytic estimates; A100 numbers are not assumed on GH200.'},
 {'id': 'IC19',
  'topic': 'deployment and evaluation separation',
  'manuscript': 'Accepted adapted calls do not need a separate full incumbent rollout',
  'choice': 'Native serve() prepares only the required shared prefix. Window computations use short tails from '
            'the actual current Hbar. Whole-call fallback executes the cached unmodified tail. A zero-step '
            'integrity check replays the unmodified tail. Offline evaluation separately computes the reference '
            'endpoint for metrics.'},
 {'id': 'IC20',
  'topic': 'statistics and selection scope',
  'manuscript': 'Fixed-member sequential calibration; independent final audit',
  'choice': 'Fresh depth-specific draws, fixed predictable betting prior and independent component samples. '
            'Selected-member nominal coverage is not claimed without an additional selection-valid '
            'construction. Errors, missing calls or failed selection prevent statistical release. '
            'Reserved-node predictions are committed before uniform label inspection.'}]

