# Roadmap

Open work, the smallest items first. Anything here is a good reason to open an issue or a pull request.

## Good first contributions

| Item | Where to start |
|---|---|
| `guard` for JAX arrays | `src/rtt/guard.py`; the allocation needs only sorting, cumulative sums and a bisection |
| `guard` for multi-label outputs, one Bernoulli floor per label | `continuous_floor_frontier` on two-class rows |
| A scikit-learn wrapper: `GuardedClassifier(today, update, call_budget=…)` | `examples/replace_a_model.py` |
| A plot helper for `guard.audit`: running bound against the number of calls | `rtt.core.statistics.betting_ucb(..., return_path=True)` |
| A second notebook on fine-tuned text classifiers | `examples/replace_a_model.ipynb` |

## Experiments

| Item | Notes |
|---|---|
| The registered native study on ogbn-arxiv | Needs a GPU and the OGB download. Start from `configs/arxiv_recommended.json`, which carries over the settings that were measured on arXiv-CS-2019 |
| The exact-reference-tail engine on the other nine profiles | `experiments/<name>/run.py`; Twitch, Facebook-100 and Elliptic are the smallest |
| An update that learns from papers the frozen network has not seen | On arXiv-CS-2019 the gain varies from 0.8 to 17.9 between two training runs, because the update is trained on the papers of the network |
| More training seeds per dataset | `--seed` of `scripts/run_native_local.py`, with `--core` for a short run |
| An incumbent whose interval factors stay small | Decides how much of the budget internal depths can use |

## Method

| Item | Notes |
|---|---|
| **Beat the one-pass corrector within one model run** | On [arXiv-CS-2019](../results/arxiv_cs2019/) RTT gains 17.9 and the corrector 22.2 at the same budget: the gate admits about half of it. Sharper uncertainty or useful steps at earlier depths could close the gap |
| **The guard in one model run** | Around a fine-tuned copy the guard gains 29.6 with two runs. A corrector that is trained to imitate its output needs one |
| Exact prices at every depth of a linear tail (APPNP, SGC) | The tangent basis is exact there, so the terminal price applies at all depths |
| Implicit differentiation through the admission solver | Replaces the fixed solver output in `GateReplay` |
| Proposals of Table 3 that need upstream code | Co-GNN, AMP, GTrans, Matcha, TSA and STEM through `StateProposal` |
| Verified interval arithmetic for the checker | Replaces the a-priori margins of `Checker._step_errors` |
| Recalibration after an alarm (Figure 8) | `guard.Monitor` raises the alarm; refitting the radii on the calls since the change is open |
