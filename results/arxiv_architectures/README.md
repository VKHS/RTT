# Six frozen architectures, measured

RTT inside six graph networks, three training runs of each, audited on condensed-matter papers of 2018 and early 2019. The recipe, the graph and the questions are described [with the experiment](../../experiments/arxiv_architectures/), and the figures are on the [front page](../../README.md#one-recipe-six-frozen-networks). All tables are in [TABLES.md](TABLES.md).

## Answers to the questions that were fixed in advance

1. **RTT gains in all 18 runs,** between 34.5 and 101.2 × 10⁻³ nats per call. The accuracy rises in every run, by 0.5 to 4.2 points, and one of 7,200 calls gets worse, by 0.0029 nats. The registered selection on papers of 2017 released the policy in all 18 runs.
2. **It keeps 95% of the corrector's gain,** from 90% to 99% for the single networks. Both use the same prediction and the same budgets. The corrector spends the whole budget on every call. RTT weighs the prediction against its uncertainty first and spends 0.048 of the 0.05 nats in the median.
3. **Without a budget the same prediction gains 96.7 on average,** against 58.8 for RTT. It makes 126 calls worse, one of them by 0.072 nats, and the worst labels could cost up to 4.1 nats per call. In one run the budget even raises the gain: for the third tanh diffusion the unlimited prediction gains 33 and makes 62 of 400 calls worse, RTT gains 47 and makes none worse.
4. **Every served call stays inside both budgets.** The engine compares each one with a complete run of the frozen network. The worst labels could raise the loss of a call by 0.04995 nats at most, and that of a single paper by 0.999.

## How it was run

| | |
|---|---|
| Code and settings | commit [`9faa011`](https://github.com/VKHS/RTT/commit/9faa0114a1eba7b6583726e2f02141fe2ee2143f), made before any network was trained on this graph; [`study.json`](study.json) |
| Machine | two CPU cores, 16 GB, no GPU, two runs at a time; [`environment.json`](environment.json) |
| Time | 6 to 37 minutes per run, three hours for all of them |

## Read these numbers with care

- **One graph.** The calls of a run are drawn from the same 874 papers and overlap. An interval describes fresh calls on these papers. The runs differ much more than the intervals suggest: APPNP gains 42, 101 and 58 in its three runs.
- **RTT does not beat the corrector here.** Only the last hidden state is open, and there an output correction can do whatever a hidden step can. What RTT adds is the calibrated decision how much of the prediction to trust.
- **Small networks.** They have 64 hidden units and see title words and citations only. The accuracy of 59% to 69% is far from what a language model reaches on these labels.
- **Relative times depend on the network.** Choosing and checking a step adds about 0.12 seconds to a call, whatever the network. That is 17% to 47% of a deep one, and more than the 0.08 seconds that a shallow one takes.

## Files

| File | Content |
|---|---|
| [`TABLES.md`](TABLES.md) | Gain, harm and every single run, written by [`run.py`](../../experiments/arxiv_architectures/run.py) |
| [`calls.csv.gz`](calls.csv.gz) | One line per call and policy: gain, `worse` (the loss rose by more than 0.002), the loss under the worst labels for the call and for its worst paper, accuracy before and after, the outcome, and the time in runs of the frozen network |
| [`runs.csv`](runs.csv) | One line per run: selected member, calibrated radius, number of papers in every role |
| [`study.json`](study.json), [`environment.json`](environment.json) | Settings and software versions |
