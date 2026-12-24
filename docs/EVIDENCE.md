# Evidence, claim by claim

For every part of [the paper](https://arxiv.org/abs/2609.34904): where it lives in this repository, and what supports it here.

| Status | Meaning |
|---|---|
| **Measured** | Run on real data with this code. The records are in [`results/`](../results/) |
| **Recomputed** | Follows from formulas or counts printed in the paper; [`experiments/paper_checks`](../experiments/paper_checks/run.py) recomputes it |
| **Tested** | Implemented and exercised by the test suite on generated fixtures; no benchmark run yet |
| **In the paper** | Reported there; this repository has no code for it yet |

Measurements use citation graphs built from the public arXiv snapshot, which run on a laptop: [computer science](../experiments/arxiv_cs2019/) and [mathematics](../experiments/arxiv_math2019/) for every stage of the native engine, and [condensed matter](../experiments/arxiv_architectures/) for six frozen architectures in the shared engine. The guard is also measured on [four sets of images and texts](../experiments/guard_updates/) and on [a small language model](../experiments/language_model/). The paper's main audit is on ogbn-arxiv, which needs a GPU and the OGB download; [`run_core.sh`](../experiments/ogbn_arxiv/run_core.sh) runs it in one job.

## Guarantees

| Paper | Code | Status here |
|---|---|---|
| G1, G2, G3: floor, call budget and ceiling of the served prediction (Table 1, Theorem 1) | `Checker`, `serve` in [`core/checker.py`](../src/rtt/core/checker.py); `ReferenceTailEngine` in [`adaptation.py`](../src/rtt/adaptation.py) | **Measured**: every audited call is compared with the exact divergence of a full second run, for six architectures on three graphs |
| G1 and G2 for any two classifiers (Proposition 1(iv), Theorem 2(i)) | [`guard.py`](../src/rtt/guard.py) | **Measured** around [24 updates](../results/guard_updates/) of image and text classifiers, around [four updates of a language model](../results/language_model/) for every next token, and around fine-tuned networks on two citation graphs; property tests with adversarial updates |
| G4, G5: regression rate, mean gain, negative flips (Theorems 3 and 4) | [`core/statistics.py`](../src/rtt/core/statistics.py), `reduce_suite` | **Measured** on the final-audit papers, once |
| G6: slope coverage implies no loss increase (Lemma 6) | [`core/calibration.py`](../src/rtt/core/calibration.py) | **Measured**: radii per depth and member are in `radii.json`. What this promise costs is measured by [shrinking the radius](../results/arxiv_math2019/) |
| Selection of a member by a fixed sequence (Section 3.5) | `apply_selection` in [`core/gates.py`](../src/rtt/core/gates.py) | **Measured** |

## Mechanism

The measured studies open only the last depth (the [notes](../experiments/arxiv_cs2019/) of the first one say why). What the paper does at earlier depths is therefore implemented and tested here, and not yet measured.

| Paper | Code | Status here |
|---|---|---|
| Interval factors and forward tube (Eq. 9, Lemmas 1 and 7) | `interval_factors`, `tube_step` in [`core/bounds.py`](../src/rtt/core/bounds.py) | **Tested**: sampled continuations stay inside the tube |
| One-sided charge of the last step (Section 2.3) | [`core/tails.py`](../src/rtt/core/tails.py), `Checker` | **Measured** on every call; the planted cases are priced exactly |
| Contracts for earlier steps (Section 2.3, Proposition 3) | `contracts_backward` in [`core/bounds.py`](../src/rtt/core/bounds.py) | **Tested** against exact divergences |
| Block step (Lemma 5) | [`core/solver.py`](../src/rtt/core/solver.py) | **Measured** as part of the policy |
| Two-branch window solve (Lemma 4) | [`core/solver.py`](../src/rtt/core/solver.py) | **Tested** against a grid |
| Hull-invariant features (Lemma 3) | `support_features` in [`core/proposals.py`](../src/rtt/core/proposals.py) | **Measured** invariance test (Table 18) |
| Exact output frontier by water-filling (Theorem 2(i)) | [`frontier.py`](../src/rtt/frontier.py), [`core/geometry.py`](../src/rtt/core/geometry.py) | **Recomputed** for the worked examples; **Measured** with a cross-fitted posterior, and as the target of every step in the six-architecture study |
| Exact prices through the actual remaining layers (Table 6) | [`adaptation.py`](../src/rtt/adaptation.py) | **Measured** for GraphSAGE, GCN, APPNP, GCNII, GRAND and tanh diffusion at the last depth; **Tested** at earlier depths and for the other families |
| Separation by cancellation and range (Proposition 2) | `experiments/paper_checks` | **Recomputed** exactly for the constructed instance; row groups **Measured** |
| Planted label law (Table 11b) | `planted_partition_task` in [`core/tasks.py`](../src/rtt/core/tasks.py) | **Measured** at four levels of miscalibration with a short training budget: RTT takes no step there, unlike in the paper |
| Placement of trust by certified efficiency (Section 3.3) | [`core/placement.py`](../src/rtt/core/placement.py) | **Measured** for the row blocks (`placement.json`); the choice of depths is **Tested** |

## Experiments

| Paper | Code | Status here |
|---|---|---|
| Table 2, Table 12: primary comparison and the complete frontier | `experiments/arxiv_math2019/run_native.sh`, `experiments/arxiv_cs2019/run_native.sh`, `experiments/ogbn_arxiv/run_core.sh` | **Measured** on arXiv-CS-2019 for 26 policies and on arXiv-Math-2019 in three training runs. The order differs from the paper: the one-pass corrector gains more than RTT on both. With a [quarter of its calibrated radius](../results/arxiv_math2019/) RTT is ahead in two of three runs |
| Table 9: release ledger and the ten statements | `reduce_suite` in [`core/reporting.py`](../src/rtt/core/reporting.py) | **Measured**: all ten hold on arXiv-Math-2019 and eight on arXiv-CS-2019; the paper's bounds are **Recomputed** from its counts |
| Table 10: betting bounds and robustness curve | `betting_ucb`, `kl_robust_curve` | **Measured** for the mixture |
| Table 11a: shares of the frontier by population | `reporting.py` | **Measured** |
| Table 13: one-at-a-time swaps | `registered_swaps` in [`core/loading.py`](../src/rtt/core/loading.py) | **Measured** for the row budget and symmetric pricing; the other swaps are **Tested** |
| Calls of other sizes | [`scripts/audit_call_size.py`](../scripts/audit_call_size.py) | **Measured** at 64, 128, 256 and 512 papers on both graphs |
| Table 14b: collapse under a batch shift | [`examples/collapsing_adaptation.py`](../examples/collapsing_adaptation.py) | **Measured** with the guard on a simulated stream; GTrans inside RTT is **In the paper** |
| Table 17: latency | `Evaluator` in [`core/evaluation.py`](../src/rtt/core/evaluation.py) | **Measured** on a CPU, where RTT takes about 3 runs of the frozen network in the native engine and 1.2 to 1.5 of a deep one in the shared engine; the 1.42 on a GPU is **In the paper** |
| Table 18: checker | [`core/diagnostics.py`](../src/rtt/core/diagnostics.py) | **Measured** |
| Table 3: eight proposals | v2, LoRA-16 and GPR-GNN in `core/baselines.py`; any module through `StateProposal` | **Tested**; Co-GNN, AMP, GTrans and Matcha are **In the paper** |
| Tables 4 and 5: TSA and STEM | | **In the paper** |
| Table 15: other frozen architectures | [`experiments/arxiv_architectures`](../experiments/arxiv_architectures/) | **Measured** for six architectures in 18 training runs: RTT gains in each of them. With the same prediction the one-pass corrector gains slightly more, unlike in the paper |
| Tables 15 and 16: other graphs, molecules, images and tabular data | The nine other profiles under [`experiments/`](../experiments/) with the exact-reference-tail engine | **Tested** end to end on fixtures; adapters read the official formats |
| Figure 8: monitored streams with an alarm | `Monitor` in [`guard.py`](../src/rtt/guard.py) | **Measured** on the simulated stream of [`examples/collapsing_adaptation.py`](../examples/collapsing_adaptation.py); the paper's 20 streams and the recalibration are **In the paper** |
| Figure 10c: comparison with generic verifiers | | **In the paper** |

## Numbers printed in the paper

[`experiments/paper_checks/run.py`](../experiments/paper_checks/run.py) recomputes 145 printed numbers in a few seconds: the worked examples of Propositions 1 and 2 and Theorem 1, the depth gate of Table 7, all bounds that follow from printed event counts, and the shares, ratios and ledgers of the tables. All 145 agree. This shows that text, tables and code are consistent with each other; the records behind the printed counts are not part of this repository.

## Arithmetic

The checker works in float64 and adds an a-priori error bound for every operation it depends on; served outputs of the measured runs are also compared with a 50-digit evaluation. Machine-verified interval arithmetic would turn this bound into a formal proof and is on the [roadmap](ROADMAP.md).
