# Six frozen architectures

The paper claims that the certificate does not depend on the network that it protects (Tables 6 and 15). This study runs one recipe of the [shared engine](../../docs/METHOD_SPECIFICATION.md) on six graph networks and on a graph that was not used before: the condensed-matter papers of the arXiv snapshot behind [arXiv-CS-2019](../arxiv_cs2019/).

| Frozen network | Depth | Remaining network after a step |
|---|---:|---|
| GraphSAGE | 2 layers | ReLU layers with separate maps for a node and its neighbours |
| GCN | 3 layers | ReLU layers |
| APPNP | 16 steps | linear propagation |
| GCNII | 16 layers | ReLU layers with an initial residual |
| GRAND | 16 steps | smooth reaction and diffusion |
| Tanh diffusion | 32 steps | the network of the paper's main experiment |

## The recipe

1. The network is trained on papers up to 2015 and frozen.
2. A small head learns from the 1,127 papers of 2016, which the network has not seen, to predict label probabilities from the network's final embedding.
3. RTT turns this prediction into the change of the last hidden state that reaches the best output inside the budgets (Theorem 2). It weighs the predicted slope against its calibrated uncertainty and admits a step. Budgets: 0.05 nats per call, 1 nat per paper.
4. The uncertainty is calibrated and the policy selected on papers of 2017. Papers of 2018 and early 2019 are audited once.

All settings are the same for the six networks and are in [`study.json`](study.json).

| Papers | Role |
|---|---|
| up to 2015 (12,851) | the frozen network |
| 2016 (1,127) | the update |
| 2017 (1,028) | temperature (206), calibration (411), selection (411) |
| 2018 and 2019 (1,093) | audit (874); the rest is reserved and unused |

The graph has 16,099 papers, 81,525 citations and 9 classes (`"archive": "cond-mat", "k": 4, "min_class": 80`).

## Fixed before the audit

The recipe was developed on the computer-science graph. There, on papers of 2018 and with one training run, it gave (10⁻³ nats per call):

| Frozen network | RTT | One-pass corrector | Accuracy, frozen → RTT |
|---|---:|---:|---:|
| GraphSAGE | 74.1 | 76.6 | 66.2% → 69.2% |
| GCN | 97.4 | 100.0 | 63.2% → 64.9% |
| APPNP | 59.2 | 59.2 | 68.4% → 70.0% |
| GCNII | 86.1 | 86.1 | 69.0% → 71.3% |
| GRAND | 54.8 | 54.9 | 69.4% → 71.1% |
| Tanh diffusion | 55.8 | 57.6 | 69.5% → 72.2% |

None of the 400 calls got worse for any network. That graph leaves much to gain, because its networks were trained on only 851 papers.

Of the condensed-matter graph only the number of papers per year and class was looked at. The code, [`study.json`](study.json) and these questions were [committed](https://github.com/VKHS/RTT/commit/9faa0114a1eba7b6583726e2f02141fe2ee2143f) before any network was trained on it:

1. Does RTT gain for each architecture and in each of three training runs, and how many calls get worse?
2. How much of the gain of the one-pass corrector, which serves the same prediction inside the same budgets, does it keep?
3. What does the same prediction do without a budget?
4. Does every served call stay inside both budgets?

The answers are in [results/arxiv_architectures](../../results/arxiv_architectures/).

## Run it

```bash
python experiments/arxiv_architectures/run.py --out outputs/architectures --data-root data/arxiv_cs2019 --download --workers 2
```

This downloads the data (260 MB), chains the 18 runs and writes the records and tables to `outputs/architectures/results`. Follow it with `tail -f outputs/architectures/logs/*.out`. Repeating the command resumes it. All of it takes about three hours on two CPU cores; `--models gcn --seeds 1` is one of the runs and takes less than ten minutes. For another field of arXiv, change `archive` in a copy of `study.json` and pass it with `--study`.
