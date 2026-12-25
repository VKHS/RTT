<h1 align="center">Reference-Tail Trust (RTT)</h1>

<p align="center"><b>Change the model in production. Keep a guarantee on every prediction.</b></p>

<p align="center">Abdolvahab Khalili Sadaghiani &nbsp;·&nbsp; Linköping University</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.34904"><img alt="arXiv 2609.34904" src="https://img.shields.io/badge/arXiv-2609.34904-b31b1b.svg"></a>
  <a href="https://github.com/VKHS/RTT/actions/workflows/tests.yml"><img alt="Tests" src="https://github.com/VKHS/RTT/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://colab.research.google.com/github/VKHS/RTT/blob/main/examples/replace_a_model.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab.svg">
  <img alt="PyTorch 2" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg">
  <a href="#license"><img alt="License: MIT or Apache-2.0" src="https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-2ea44f.svg"></a>
</p>

A new model is better on average and worse somewhere. RTT lets you serve it anyway:

- **Every prediction keeps a floor.** No class of any item falls below a fixed share of the probability it has today.
- **Every call has a worst case.** Its average loss can rise by at most the budget you set, whatever the true labels turn out to be.
- **It holds for any update.** Retrained, fine-tuned, quantised, adapted at test time or simply broken. No labels are needed.
- **It holds for language models too.** With a budget of 0.1 nats per token, the perplexity of no text can rise by more than 10.5%.

![(a) accuracy per handwritten digit for the model today, the new model and the guarded new model; the new model gets no 8 right; (b) loss increase of the images that get worse, most harmed first; the new model harms single images by up to 9 nats, the guarded one by at most 0.5](docs/figures/measured_replace_a_model.png)

**A replacement that has forgotten the digit 8.** The new model saw over four times as much data and almost no 8. Guarded, it beats both models and still reads the 8s:

| 897 test images | Accuracy | Accuracy on 8s | Log-loss | Most harmed image |
|---|---:|---:|---:|---:|
| Model today | 91.1% | 84.1% | 0.315 | |
| New model | 89.1% | 0.0% | 0.551 | +9.35 nats |
| **New model, guarded** | **92.2%** | **82.9%** | **0.269** | **+0.50 nats, the limit that was set** |

```bash
git clone https://github.com/VKHS/RTT && cd RTT
pip install -e '.[examples]'
python examples/replace_a_model.py                # this table, in ten seconds on a laptop
python examples/replace_a_model.py --repeats 20   # the same over 20 random splits
```

Over 20 random splits the guarded model has the lowest log-loss in all 20 and the highest accuracy in 19. On [four public data sets](#good-updates-and-broken-ones), broken updates that cost up to 61 points of accuracy cost at most 0.2 behind the guard, and good ones keep most of what they gain.

**Contents.** [Guard your own update](#guard-your-own-update) · [Good and broken updates](#good-updates-and-broken-ones) · [Language models](#a-language-model-that-learns-something-new) · [The idea of the paper](#the-idea-of-the-paper-no-second-model-run) · [Measured here](#measured-with-this-repository) · [How it works, in pictures](#how-rtt-works-in-pictures) · [Reported in the paper](#results-reported-in-the-paper) · [The repository](#what-is-in-the-repository) · [Build on it](#build-on-it) · [Citation](#citation) · [License](#license)

| Your update | What to use | What it costs |
|---|---|---|
| Another model: retrained, fine-tuned, compressed or adapted | [`rtt.guard`](#guard-your-own-update) around the two predictions | one run of each model |
| A fine-tuned language model | [`guard.NextToken`](#a-language-model-that-learns-something-new) while it writes | one run of each model for every token |
| A small head that learned from new labels, on a network that stays as it is | [`rtt.guard`](examples/update_with_a_small_head.py) around the head | one run and a matrix product |
| A step inside a frozen graph network | [the method of the paper](#the-idea-of-the-paper-no-second-model-run) | 1.2 to 1.5 runs of a deep network |

## Guard your own update

```python
from rtt import guard

# both predictions as [rows, classes] arrays, NumPy or PyTorch
served = guard.serve(p_today, p_new, call_budget=0.05, row_budget=0.5)

served.probs                       # return these
served.worst_case_loss_increase    # at most 0.05 nats, whatever the labels turn out to be
served.fallback                    # True if the update was unusable: today's model answered
```

`pip install git+https://github.com/VKHS/RTT` is enough for this. `row_budget = h` keeps every class above `exp(-h)` times its probability today, so `0.5` keeps 61%. `call_budget` is the largest average loss increase you accept for a call. The guard spends that budget where the update claims the most and moves each row as far towards the update as its floor allows.

**Why does it hold for any update?** A row that may spend `h` nats is served as `max(p_today, p_new / ρ) / e^h`, with ρ chosen so that the probabilities sum to one. So every class keeps at least `p_today / e^h`, whatever `p_new` says.

One prediction, while the new model wanders from good to broken:

![Animation: the probabilities of five classes for the model today, a new model and the guarded new model. While the new model changes, its largest possible loss increase climbs to 6.8 nats; the guarded one follows as far as the floors allow and stays at 0.5](docs/figures/guard_in_motion.gif)

When labels arrive later, `guard.audit` turns the losses of fresh calls into a bound on the regression rate, and `guard.Monitor` watches a running service:

```python
watch = guard.Monitor(rate=0.10, tolerance=0.02, level=0.01)

if watch.update(loss_today, loss_served):
    ...    # more than one call in ten loses over 0.02 nats: go back to today's model
```

While the agreed rate holds, the alarm goes off with probability at most `level`, however long the service runs.

### Good updates and broken ones

What does the guard cost when an update is good, and what does it save when it is not? [Measured](results/guard_updates/) for six kinds of updates on four public data sets, images and texts, with five seeds each:

![Accuracy change against the budget of the guard, one column for each data set (digits, Fashion-MNIST, Banking77, CLINC150). Upper row, updates that help: the gain grows with the budget. Lower row, updates that went wrong: the change is zero up to a budget of 0.05 and falls to as much as minus 61 points without a guard](docs/figures/measured_updates.png)

Each column is a data set and each line an update. The shaded budget is the one of this page: 0.05 nats per call and 0.5 per item.

- **A broken update stops at the guard.** Served as they are, the 13 updates in the lower row cost 2 to 61 points of accuracy. Guarded, none costs more than 0.2.
- **A good one gets through for the most part.** The guard keeps 69% of the accuracy that the 11 updates in the upper row gain, and 88% with twice the budget. Averaging the two models under the same guarantee keeps 21%.
- **A half-broken one becomes useful.** Where a tenth of the classes was lost in training, the guarded model is more accurate than both models, on all four data sets.
- **You choose the budget on your own data:** the largest one at which the lower lines are still flat. The random forest on Fashion-MNIST needs four times the shaded one.

```bash
python experiments/guard_updates/run.py --datasets digits    # the first column, under a minute
```

### A language model that learns something new

The next token is a class like any other. Here a [small language model](results/language_model/), trained on Wikipedia and books, learns one new kind of text: titles of papers, film reviews or speeches. Fine-tuning makes it much better there and worse on everything else. The guard puts a floor under every token. With a budget of 0.1 nats, **the perplexity of any text can rise by at most 10.5%, whatever the text is:**

![(a) perplexity of five kinds of text after four updates, relative to today's model: the updates learn their own kind of text and get worse on the others, by up to a factor of 3.8; behind the guard they keep most of the gain and stay at the level of today's model elsewhere; (b) share of the gain that is kept, rising with the limit from 37% to 88% for the guard and from 24% to 80% for an average of the two models](docs/figures/measured_language.png)

- **It learns.** On titles the perplexity falls from 851 to 234 behind the guard, and to 102 without it. Over the three updates the guard keeps 61% of the gain in log-loss. An average of the two models with the same floor keeps 47%.
- **It hardly forgets.** The perplexity of the other texts rises by 4.4% at most behind the guard, and by 14% to 284% without it.
- **A broken copy does little harm.** With all weights rounded to 3 bits the perplexity rises by 111% to 133%. Behind the guard it rises by 4.5% at most.

```python
# every token keeps at least 90% of its probability today
new.generate(**inputs, logits_processor=[guard.NextToken(today, budget=0.1)])
```

This is `generate` of Hugging Face transformers. The two models share a vocabulary, and both run for every token. The model of this study has only 2.5 million weights, so that all of it runs on a laptop. The guarantee does not depend on the size.

### An update that breaks while it runs

Test-time adaptation keeps changing a model that is already serving. Here it helps for about a hundred calls, drifts, and collapses when the stream narrows to two classes per call. Unguarded, 58% of the calls get worse by more than 0.02 nats and single calls lose up to 0.9. Guarded, the mean loss improves in both halves of the stream and no call loses more than the 0.05 it was allowed. The monitor raises its alarm on the unguarded model at call 138, long before the collapse.

![(a) loss change per call over 600 calls for an adapted model with and without the guard; the unguarded one drifts and then collapses, and the monitor raises an alarm at call 138; (b) share of calls that lose more than a given amount; the guarded curve ends at the limit of 0.05 nats](docs/figures/measured_stream.png)

Over 20 models and streams the unguarded model ends 0.17 nats worse than today's and sets off the alarm every time. Guarded, it ends 0.03 better, no call loses more than 0.05, and the alarm goes off in the four streams where about a fifth of the later calls lose over 0.02.

More to run: [`collapsing_adaptation.py`](examples/collapsing_adaptation.py) reproduces this in under a minute (`--repeats 20` for the 20 streams), [`replace_a_model.ipynb`](examples/replace_a_model.ipynb) is the digit example as a notebook in which you can try to break the guarantee, [`update_with_a_small_head.py`](examples/update_with_a_small_head.py) updates a frozen network without a second one, [`guard_a_language_model.py`](examples/guard_a_language_model.py) compares two language models of your own, and [`in_network.py`](examples/in_network.py) runs the method of the paper inside a small graph network, from training to certificate.

### Questions

**Why not a canary release?** A canary reports the average, after the fact. The floor covers every single prediction before anyone sees it. The two work well together: release the guarded model to a few users first and let the monitor watch.

**Why not average the two models?** An average keeps a floor too, but it spends the budget on all items and classes alike. The guard spends it where the update claims the most. That is the difference between 21% and 69% of the gained accuracy above.

**What does it cost?** Both models run, plus the guard: 11 ms for 1,000 rows of 10 classes, 0.3 s for 1,000 rows of 1,000 classes, on one CPU core. One next token out of 50,257, the vocabulary of GPT-2, takes 10 ms.

**Does the update have to be a second network?** No. A small head on the last hidden layer of today's network learns from new labelled data, and its serving cost is one matrix product. On the digits, over 20 splits, a guarded head that has seen 600 new images raises the accuracy from 92.7% to 94.3%. With only 20 images the head alone would drop to 89.0% and make single calls 0.78 nats worse. Guarded, it stays at 92.3% and within 0.05 ([`update_with_a_small_head.py`](examples/update_with_a_small_head.py)` --repeats 20`).

**What does a floor give up?** Repairs are limited as well. With `row_budget=0.5`, a class that today's model gives 1% can reach 40% at most. Once the guarded model has proved itself, it can become the next reference.

## The idea of the paper: no second model run

The guard needs both predictions, so an update of the network itself costs a second full run. [The paper](https://arxiv.org/abs/2609.34904) gives the same guarantee without one, for updates that act *inside* the network. A learned update proposes small changes to internal states. RTT prices each change through the layers that are still to come, which are frozen, and admits what fits the budget. A separate checker then recomputes the whole call and releases it, or serves the unchanged model.

Inside six frozen graph networks, [measured here](#one-recipe-six-frozen-networks) in 18 training runs, this raises the accuracy in every run, by 0.5 to 4.2 points, and makes 1 of 7,200 calls worse.

![RTT at a glance: a schematic call on the left, with learned steps admitted at open depths inside a tube and a checker that releases the adapted prediction or falls back to the incumbent; headline audit numbers on the right](docs/figures/fig00_hero.png)

| | Guarantee on the served prediction $`p^{s}`$ relative to the frozen model $`p^{r}`$ | Type |
|---|---|---|
| G1 | Floor for every node and class: $`p^{s}_{ic} \ge e^{-H_{\mathrm{row}}}\,p^{r}_{ic}`$ | Deterministic |
| G2 | Call budget $`\sum_i w_i\, D_\infty(p^{r}_i \Vert p^{s}_i) \le H^{+}`$: the loss rises by at most $`H^{+}`$ for every label vector | Deterministic |
| G3 | Ceiling for every node and class: $`p^{s}_{ic} \le 1 - e^{-H_{\mathrm{row}}}(1 - p^{r}_{ic})`$ | Deterministic |
| G4 | $`\Pr(d^{\mathrm{own}} > \zeta) \le u`$: a bound on how often a call regresses, for the mixture, each component and a stress test | Statistical |
| G5 | A lower bound on the mean gain that is valid at any time, and a bound on the rate of negative flips | Statistical |
| G6 | Slope coverage implies $`d^{\mathrm{own}} \le 0`$, so $`\Pr(d^{\mathrm{own}} > 0) \le \delta_{\mathrm{cov}}`$ | Design |

G1–G3 hold for any update and any labels, given valid enclosures of the remaining layers and sound arithmetic; the checker computes in float64 with explicit margins. G4–G6 hold for fresh calls from the registered generator (Table 1 of the paper).

## Measured with this repository

Citation graphs from the [public arXiv snapshot](https://arxiv.org/abs/1905.00075), audited on papers that are newer than everything used for training and calibration. Code and settings were committed before each audit. Every policy with a guarantee has the same budgets: 0.05 nats per call and 1 nat per paper. A call gets worse when its loss rises by more than 0.002 nats.

### One recipe, six frozen networks

Six graph networks were trained on condensed-matter papers up to 2015 and frozen. A small head learns from the papers of 2016, and RTT turns its prediction into a priced step inside the network. Each of [18 training runs](results/arxiv_architectures/) then serves 400 calls of 256 newer papers.

![Block diagram of one call: the frozen network runs once; a small head reads its last hidden state and predicts the label probabilities; the best output inside the budgets becomes a step on the hidden state before the last layer; admission weighs it against its uncertainty; the last layer runs again; the checker compares both outputs and serves the updated one, or today's if a check fails. Below, the papers of each year and their role](docs/figures/recipe_architectures.png)

![(a) mean gain of RTT and of the one-pass corrector for six frozen networks, three training runs each, between 34 and 107; (b) accuracy before and after, up by 1.2 to 2.8 points; (c) the loss increase that the worst labels could cause: at most 50 for RTT, up to 4,100 for the same prediction without a budget](docs/figures/measured_architectures.png)

In (a) every dot is one training run with its 95% interval. In (c) the dot is the median call, the line covers 90% of the calls, and the tick marks the largest.

| Frozen network | Accuracy, frozen → RTT | Gain, 10⁻³ nats (lowest to highest run) | Calls that get worse, of 1,200 | Largest loss under the worst labels, nats | Without a budget |
|---|---:|---:|---:|---:|---:|
| GraphSAGE,&nbsp;2&nbsp;layers | 60.7%&nbsp;→&nbsp;62.1% | 52.8 (47.9 to 56.7) | 0 | 0.050 | 3.26 |
| GCN,&nbsp;3&nbsp;layers | 62.1%&nbsp;→&nbsp;64.9% | 58.5 (43.4 to 71.3) | 0 | 0.050 | 4.13 |
| APPNP,&nbsp;16&nbsp;steps | 63.3%&nbsp;→&nbsp;64.9% | 67.1 (42.4 to 101.2) | 1 | 0.050 | 3.61 |
| GCNII,&nbsp;16&nbsp;layers | 63.9%&nbsp;→&nbsp;66.0% | 71.1 (49.5 to 85.2) | 0 | 0.050 | 3.44 |
| GRAND,&nbsp;16&nbsp;steps | 63.7%&nbsp;→&nbsp;65.4% | 57.8 (40.5 to 75.3) | 0 | 0.050 | 3.12 |
| Tanh&nbsp;diffusion,&nbsp;32&nbsp;steps | 63.9%&nbsp;→&nbsp;65.0% | 45.6 (34.5 to 55.2) | 0 | 0.050 | 3.10 |

- **It helps every network, in every run.** The loss falls and the accuracy rises in all 18 runs, and 1 of 7,200 calls gets worse.
- **The budget is what makes it safe.** Served as it is, the same prediction gains more on average, makes 126 calls worse and could cost up to 4.1 nats per call under the worst labels.
- **RTT keeps 95% of what a one-pass corrector gains.** The corrector serves the same prediction on the output and spends the whole budget on every call. RTT weighs the prediction against its uncertainty first and sometimes takes less.
- **One run of the network is enough.** Choosing and checking the step adds about 0.12 seconds to a call, whatever the network. RTT takes 1.2 to 1.5 times as long as the frozen network for the four deep ones, and 2.5 to 2.7 times for the two shallow ones.

```bash
python experiments/arxiv_architectures/run.py --download --models gcn --seeds 1    # one of the 18 runs, less than ten minutes on a laptop
```

### The whole method, from training to release decision

The paper's own engine on [19,760 mathematics papers](results/arxiv_math2019/) that played no part in its design: a 32-step network trained on papers up to 2015, an update that learns from 2016, calibration and selection on 2017, and one audit on 2018. The calls have shifted degrees, stale caches, noisy features or missing citations. All of it was trained and audited three times.

![(a) mean gain of six policies in every training run: RTT 25 to 90, one-pass corrector 45 to 100, guarded fine-tuning 64 to 97, unguarded fine-tuning 85 to 130; (b) the loss increase that the worst labels could cause: at most 50 for every guaranteed policy, about 1,300 for the fine-tuned model without a guard; (c) gain by call size: RTT falls to zero in calls of 64 papers, but keeps its gain with a quarter of its radius, like the others; (d) share of calls that get worse: none for RTT; at 64 papers 2.0% with a quarter of the radius and 1.8% for the corrector](docs/figures/measured_arxiv_math2019.png)

| 768 calls of 512 papers, three training runs | Gain, 10⁻³ nats (lowest to highest run) | Calls that get worse | Largest loss under the worst labels, nats |
|---|---:|---:|---:|
| RTT | 61.0 (25.1 to 89.6) | 0 | 0.046 |
| One-pass corrector | 74.4 (44.6 to 100.4) | 0 | 0.050 |
| Fine-tuned (PCT), guarded | 84.4 (64.2 to 97.1) | 0 | 0.050 |
| Fine-tuned (PCT), no guard | 112.1 (85.2 to 130.2) | 0 | 1.486 |

- **No call gets worse, and the release rule of the paper holds.** The first run passes all ten statements, among them at most 1.16% regressing calls at 95% confidence (0 of 256), and 1.85% in each of six populations of 160 calls.
- **Every certificate held.** RTT changed 1,775 of 1,824 calls, and the checker released all of them at the first check. A second run of the frozen network, made only for this comparison, found every one inside its certificate. The checker also rejected all 20,000 planted violations.
- **RTT keeps 82% of the corrector's gain, and its caution is what costs the rest.** With a quarter of its calibrated radius, and the same budgets and checker, RTT gains 98.4, 83.0 and 49.1 on other calls of 512 papers, and the corrector 101.9, 78.3 and 46.3. RTT is then ahead in two of the three runs ([question 7](results/arxiv_math2019/README.md)).
- **In small calls the same caution stops nearly everything.** In calls of 64 papers RTT leaves 391 of 400 unchanged, and none gets worse. Where the update is good this gives away gain. Where it is weaker, it protects: in the third run the corrector makes 27 of 200 such calls worse, on computer-science papers 28%. With RTT it is none and one of 400.
- **With two model runs, the guard around a fine-tuned model gains 84.4.** PCT is positive-congruent training, which keeps the answers that today's model gets right.
- **The update has to learn from data that the frozen network has not seen.** In the [first study](results/arxiv_cs2019/), on computer-science papers, it learned from the network's own training papers. RTT gained 17.9 in one run and 0.8 in the other.
- **Time.** On one CPU core RTT takes 2.9 times as long as the frozen network in this engine, and the guard 2.0 times. The 1.42 times of the paper is for a GPU and has not been measured with this repository.

[EVIDENCE.md](docs/EVIDENCE.md) goes through the paper claim by claim. All records, tables and what did not work are in [`results/`](results/).

```bash
bash experiments/arxiv_math2019/run_native.sh outputs/math2019     # all three runs, about eight hours on two CPU cores
```

## How RTT works, in pictures

Every formula in these figures is mapped to its function in [the method document](docs/NATIVE_ARXIV_METHOD.md).

### Inside the network

![Architecture: (a) the 32-step incumbent with frozen depths 0 to 15, contract depths 16 to 27, window depths 28 to 30 and terminal depth 31, each with its price; (b) the five-stage admission pipeline at one open depth](docs/figures/fig01_architecture.png)

**Figure 1.** (a) The incumbent is a 32-step tanh diffusion (Eq. 5). Steps may enter only at depths 16–31, and the price of a step depends on the depth zone. (b) At an open depth a learned proposal offers two candidate moves per row. Trimming, a candidate hull, support-function features, slope and uncertainty heads and a priced robust step (Eq. 12) decide how much of it to admit.

### One call, step by step

![Algorithm 1 as a flowchart: per-depth loop with the open-depth test, admission by depth zone, budget update, then the checker with predicates P1 to P3 and the release outcomes R1, R2 and F with their counts](docs/figures/fig02_algorithm.png)

**Figure 2.** Algorithm 1 for one call. The loop prices and admits steps at open depths while budget remains; the checker then recomputes the tube, the contracts, the charges and the certified descent. Counts are from the final audit of 2,048 calls (Table 9a).

### Why the prices compose

![Computed toy example: (a) every incumbent continuation stays inside the interval tube, (b) local loss changes telescope exactly to the endpoint difference and each is below its all-label price, (c) per-row certified bounds lie above the exact one-sided divergences and pass predicate P2 with interval factors](docs/figures/fig03_tube.png)

**Figure 3.** Computed by [`docs/figures/make_figures.py`](docs/figures/make_figures.py) on a 48-node tanh diffusion with the paper's settings. (a) The forward tube of Eq. (9), built with interval factors, encloses every incumbent continuation launched from the step segments (Lemma 7). (b) Each step is priced against an incumbent-only tail launched from the executed pre-step state. The local changes $`f_\ell`$ telescope exactly to $`J(p^{\pi}) - J(p^{r})`$ (Eq. 14), and every $`f_\ell`$ stays below its all-label price, including the two steps driven by a misleading slope. (c) The terminal radius bounds each row's one-sided divergence (Eq. 15); with global factors, six of the sixteen rows would fail predicate P2.

### Prices and admissible depths

![(a) contract growth by depth for the global, gate and interval factors against the cap of 20; (b) two convex feasible sets at a window depth whose union is not convex; (c) one-sided price versus symmetric price along a step](docs/figures/fig04_prices.png)

**Figure 4.** (a) With the global one-step factor 1.386 the contract growth exceeds the cap $`\Pi_{\max} = 20`$ for every depth below 23; the interval factor 1.107 keeps all sixteen open depths usable (factors from Table 7). (b) At window depths the feasible set $`\{\min(\sigma_\ell, \mathrm{env}^{+}_\ell) \le \mathcal{B}\}`$ is a union of two convex sets, so each branch is solved separately and the better step is kept (Lemma 4). (c) The one-sided price charges only possible loss increases; a symmetric price also charges gains and admits a smaller step for the same budget. Panels (b) and (c) are computed examples.

### Probability floors and the output frontier

![(a) floor sets on the three-class simplex with the projection path and mixing points; (b) concave row frontier with slope R minus 1 at zero; (c) water-filling of row budgets; (d) allocated versus uniform budgets](docs/figures/fig05_floor.png)

**Figure 5.** (a) The floor set $`F_h = e^{-h}p^{r} + (1 - e^{-h})\Delta`$ is a shrunken copy of the simplex around the incumbent. The KL projection of the posterior onto it (Proposition 1(iv)) gains more than mixing toward the raw update. (b) The row frontier $`G(h)`$ is concave with slope $`R - 1`$ at zero (Theorem 2). (c) Row budgets are water-filled: every unsaturated row ends at the same marginal gain. (d) At the same call budget, allocated row budgets beat uniform ones. All panels are computed examples.

### From fitting to the final audit

![(a) data roles by publication year from fitting through calibration, development, final audit and the 2020 transfer cohort; (b) the six stages and their hash-bound artifacts; (c) sequential calibration over depths and fixed-sequence selection over the budget menu](docs/figures/fig06_protocol.png)

**Figure 6.** The ogbn-arxiv protocol (Section 3.5, Appendix D and Table 17). Every stage freezes an artifact that records the hashes of its inputs, and the final report requires each predetermined call index exactly once.

<details>
<summary><b>Registered configuration</b> (Table 7 of the paper)</summary>

| Symbol | Meaning | Value |
|---|---|---|
| $`T,\ \alpha,\ \tau`$ | horizon, skip weight, step size of the incumbent | 32, 0.1, 0.9 |
| $`H^{+}`$ | per-call one-sided budget | $`25\zeta = 0.05`$ nats |
| $`H_{\mathrm{row}}`$ | per-node floor | 1 nat |
| $`\zeta`$ | regression tolerance | 0.002 nats |
| $`\delta,\ p^{\star}`$ | statistical level, rate target | 0.05, 2% |
| $`\delta_{\mathrm{cov}}`$ | fixed-member trajectory miscoverage | 0.1 |
| $`K,\ b`$ | role blocks, window depths | 8, 4 |
| open depths | depths that may receive a step | 16–31 |
| $`\omega,\ \rho_D,\ \rho_x`$ | safety factor, curvature inflation, physical regulariser | 0.9, $`10^{-3}`$, $`10^{-6}`$ |
| $`k,\ \Pi_{\max}`$ | spectral-split rank, cap on contract growth | 8, 20 |
| $`n_r`$, probes | calibration episodes per depth, support probes | 512, 2 × 16 |
| $`N,\ n_q`$ | audit calls, scored nodes per call | 2,048 (4,096 per component), 4,096 |
| $`\Vert W\Vert_2,\ \bar L,\ \bar L_{\mathrm{int}}`$ | transport norm, global and interval one-step factors | 1.60, 1.386, 1.107 (gate 1.206) |
| $`\Gamma_\Delta`$ | pairwise head diameter | 5.21 |

</details>

## Results reported in the paper

These figures plot the values reported in [arXiv:2609.34904](https://arxiv.org/abs/2609.34904) for ogbn-arxiv and twelve further settings; every value, with its table, is in the `PAPER` dictionary of [`make_figures.py`](docs/figures/make_figures.py). [EVIDENCE.md](docs/EVIDENCE.md) lists, claim by claim, what this repository has measured itself. Gains are in $`10^{-3}`$ nats per call unless stated.

![(a) forest plot of mean gain with 95% intervals for every registered comparison on ogbn-arxiv; (b) gain against the call regression bound; (c) gain against latency](docs/figures/fig07_main_results.png)

**Figure 7.** Final audit on ogbn-arxiv, 2,048 calls (Tables 2, 12 and 14a). RTT gains 6.5 [6.3, 6.7] with a 0.95% regression bound at 1.42× the incumbent's latency, ahead of the strongest one-pass corrector (5.6 at 1.25×) and of every rule that needs two rollouts.

![(a) frontier chain by audit population as shares of the oracle frontier; (b) contributions of near-cancellation, long-range and remaining rows; (c) planted miscalibration sweep; (d) one-swap ablations](docs/figures/fig08_gain_anatomy.png)

**Figure 8.** Where the gain comes from (Table 11, Section 4.3 and Table 13). RTT reaches 50–64% of the estimated output frontier across populations. Its lead over the corrector comes from rows where raw internal effects nearly cancel and from evidence more than two hops away; on the remaining rows the corrector is ahead.

![Small multiples over thirteen settings: share of the frontier, regression bounds, task metric before and after, and latency](docs/figures/fig09_breadth.png)

**Figure 9.** Breadth under one protocol (Table 15): five ogbn-arxiv incumbents, structural, temporal and cross-graph shifts, ogbn-products, ImageNet-C and ACSIncome. Every call-level bound stays below the 2% target.

![(a) eight proposals with RTT, corrector, trust region and raw gains; (b) latency of RTT versus two rollouts; (c) ogbg-molpcba average precision; (d) collapse stream and strong external methods](docs/figures/fig10_proposals.png)

**Figure 10.** (a) Eight proposals share one certificate; RTT leads the matched corrector by 0.5–0.9 for each (Table 3). (b) With full-network proposals RTT can be slower than two rollouts (Table 17a). (c) On ogbg-molpcba RTT lifts all four molecular incumbents (Table 16). (d) Gating a collapsing test-time adapter with RTT cuts regressing calls from 31.0% to 1.3% (Table 14b).

![(a) release ledger with a unit chart of the thirteen first-pass failures; (b) the ten release statements with observed rates and bounds; (c) betting confidence sequences; (d) robustness to shifted episode laws and the 2020 cohort](docs/figures/fig11_statistics.png)

**Figure 11.** Statistical release (Tables 9 and 10). The bounds in (b) are recomputed here from the reported counts with Eq. (21) and match the paper.

![(a) checker evidence tiles; (b) training cost per episode; (c) compute ledger by stage](docs/figures/fig12_checker_cost.png)

**Figure 12.** Checker evidence, training cost and the full compute ledger (Tables 18, 8 and 17b).

## What is in the repository

![The output guard on top; below it the entry points, orchestration, the shared reference-tail engine and the native trajectory-tube engine, run artifacts, and checks and documentation](docs/figures/fig13_repo_map.png)

**Figure 13.** How the code is organised. The guard stands on its own. The shared engine runs every dataset profile and the study over six architectures through the actual remaining layers of the network; the native engine implements the trajectory tube of the paper's main experiment.

| Path | Content |
|---|---|
| [`src/rtt/guard.py`](src/rtt/guard.py) | The guard for any two classifiers, in one file |
| [`src/rtt/core/`](src/rtt/core/) | The in-network engine: prices, admission, checker, calibration and audit |
| [`src/rtt/`](src/rtt/) | A second engine that prices steps by running the remaining layers, for GCN, GraphSAGE, APPNP, GCNII, GRAND, tanh diffusion, GIN, ResNet-50 and an MLP |
| [`experiments/`](experiments/) | Eleven dataset profiles, [six frozen architectures](experiments/arxiv_architectures/), [the guard around 24 updates](experiments/guard_updates/) and [around a language model](experiments/language_model/), each with its own configuration, launcher and notes |
| [`results/`](results/) | Records, tables and summaries measured with this code |
| [`docs/`](docs/) | [Evidence for every claim](docs/EVIDENCE.md) · [method and equations](docs/NATIVE_ARXIV_METHOD.md) · [running the experiments](docs/REPRODUCING.md) · [data sources](docs/DATA_SOURCES.md) · [protocols](docs/DATASET_PROTOCOLS.md) · [clusters](docs/ARRHENIUS.md) |

The profiles cover [ogbn-arxiv](experiments/ogbn_arxiv/), [arXiv-CS-2019](experiments/arxiv_cs2019/), [GOOD-Arxiv degree](experiments/good_arxiv_degree/) and [time](experiments/good_arxiv_time/), [Twitch](experiments/twitch/), [Facebook-100](experiments/facebook100/), [Elliptic](experiments/elliptic/), [ogbn-products](experiments/ogbn_products/), [ImageNet-C](experiments/imagenet_c/), [ACSIncome](experiments/acs_income/) and [ogbg-molpcba](experiments/ogbg_molpcba/). Each runs end to end on a small generated fixture without any download:

```bash
python experiments/ogbg_molpcba/run.py run --profile smoke --run-dir outputs/smoke --device cpu
```

## Build on it

You may use, change and ship this code, in research and in products. The [license](#license) is MIT or Apache-2.0, as you prefer.

- **Bring your own update.** Any module that suggests two displacements per node works, and the certificate holds for it from the first try. [The guide](docs/EXTENDING.md) has a tested template of 15 lines.
- **Take on the open problem.** With the same prediction and budgets, a one-pass corrector gains 61.6 on the six networks above and RTT 58.8 ([tables](results/arxiv_architectures/TABLES.md)). A step at an earlier depth that knows more than the last hidden state could turn this around, or a bolder gate: in the paper's own engine [a quarter of the calibrated radius](results/arxiv_math2019/README.md) puts RTT ahead in two of three runs. One run on the six networks takes less than ten minutes and prints both numbers.
- **Pick something from the [roadmap](docs/ROADMAP.md).** It starts with small, self-contained items: a JAX guard, a scikit-learn wrapper, multi-label floors.
- **Report a run,** whether RTT wins or loses: open a *Result on a new dataset, model or proposal* issue.

Questions and ideas are welcome in the [issues](https://github.com/VKHS/RTT/issues). If RTT is useful to you, a star helps others find it.

## Citation

```bibtex
@misc{khalilisadaghiani2026rtt,
  title         = {Reference-Tail Trust: Certified Probability Floors for Learned Updates Inside a Deployed Network},
  author        = {Khalili Sadaghiani, Abdolvahab},
  year          = {2026},
  eprint        = {2609.34904},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2609.34904}
}
```

## License

Copyright © 2026 Abdolvahab Khalili Sadaghiani. You may use, change and share everything here, also commercially. In return, the author's name stays on it.

| What | License |
|---|---|
| **Code:** all programs and configurations, everything in `src`, and the snippets in the texts | [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option |
| **Text, figures and recorded results:** the Markdown pages, the images in `docs/figures`, `results` and `validation` | [CC BY 4.0](LICENSE-CC-BY) |

- **For code,** keep the copyright notice and the license text. Under Apache-2.0 the [NOTICE](NOTICE) goes along with every copy.
- **For figures and texts,** name the author, link to the source and the license, and say what you changed. For example: *Abdolvahab Khalili Sadaghiani, [VKHS/RTT](https://github.com/VKHS/RTT), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), cropped.*

Everything is provided as is, without warranty of any kind. None of the licenses allows the use of the author's name to endorse or advertise something. The data sets that the scripts download keep [their own terms](docs/DATA_SOURCES.md), and contributions are [licensed like the rest](CONTRIBUTING.md#license-of-contributions).
