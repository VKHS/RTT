# Roadmap

Open work, the smallest items first. Anything here is a good reason to open an issue or a pull request.

## Good first contributions

| Item | Where to start |
|---|---|
| `guard` for JAX arrays | `src/rtt/guard.py`; the allocation needs only sorting, cumulative sums and a bisection |
| `guard` for multi-label outputs, one Bernoulli floor per label | `continuous_floor_frontier` on two-class rows |
| A scikit-learn wrapper: `GuardedClassifier(today, update, call_budget=…)` | `examples/replace_a_model.py` |
| A plot helper for `guard.audit`: running bound against the number of calls | `rtt.core.statistics.betting_ucb(..., return_path=True)` |
| A notebook with two models of the Hugging Face hub behind `guard.NextToken` | [`examples/guard_a_language_model.py`](../examples/guard_a_language_model.py) does it for two models of your own |
| A cache for today's model in `guard.NextToken` | It reads the whole text again for every token; the output is the same with a cache, and faster |

## Experiments

| Item | Notes |
|---|---|
| **The native study on ogbn-arxiv** | Needs a GPU and the OGB download. [`run_core.sh`](../experiments/ogbn_arxiv/run_core.sh) runs it in one job, with the settings that worked on two other graphs of arXiv |
| The exact-reference-tail engine on the other nine profiles | `experiments/<name>/run.py` with `--proposal frontier`, which worked for all six networks of [arxiv_architectures](../results/arxiv_architectures/); Twitch, Facebook-100 and Elliptic are the smallest |
| Other fields of arXiv | One option of the builder, `{"archive": "astro-ph"}`; `experiments/arxiv_architectures/run.py --study` takes a changed copy of `study.json` |
| More training seeds per dataset | `--seed` of `scripts/run_native_local.py`, with `--core` for a short run |
| An incumbent whose interval factors stay small | Decides how much of the budget internal depths can use |

## Method

| Item | Notes |
|---|---|
| **Beat the one-pass corrector within one model run** | With the same prediction RTT keeps nearly all of the corrector's gain in [six architectures](../results/arxiv_architectures/), and cannot exceed it while only the last depth is open. A step at an earlier depth has to know something that the final embedding does not show |
| **A radius that costs less** | The calibrated radius covers the errors of the slope in nine of ten calibration calls. On [arXiv-Math-2019](../results/arxiv_math2019/) this caution costs RTT 7 to 25 of its gain in calls of 512 papers and nearly all of it in calls of 64. With a quarter of the radius RTT is ahead of the corrector in two of three runs, and some small calls get worse. Members of the library with a half and a quarter of the radius could be selected like the budgets, by the rate of calls that get worse on calibration papers |
| **The guard in one model run** | Around a fine-tuned copy the guard gains 29.6 with two runs. A corrector that is trained to imitate its output needs one |
| Exact prices at every depth of a linear tail (APPNP, SGC) | The tangent basis is exact there, so the terminal price applies at all depths |
| Implicit differentiation through the admission solver | Replaces the fixed solver output in `GateReplay` |
| Proposals of Table 3 that need upstream code | Co-GNN, AMP, GTrans, Matcha, TSA and STEM through `StateProposal` |
| Verified interval arithmetic for the checker | Replaces the a-priori margins of `Checker._step_errors` |
| Recalibration after an alarm (Figure 8) | `guard.Monitor` raises the alarm; refitting the radii on the calls since the change is open |
