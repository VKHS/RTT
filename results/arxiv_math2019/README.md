# arXiv-Math-2019, measured

The second study of the native engine, on 19,760 mathematics papers that played no part in its design, in two training runs. The graph, the data roles and the questions are described [with the experiment](../../experiments/arxiv_math2019/), and the figure is on the [front page](../../README.md#the-whole-method-from-training-to-release-decision). [TABLES.md](TABLES.md) compares the runs. Every run also has its own tables and records: [seed1](seed1/TABLES.md) and [seed2](seed2/TABLES.md).

## Answers to the questions that were fixed in advance

1. **RTT gains in every training run:** 89.6 and 68.2 × 10⁻³ nats per call. The accuracy rises by 1.1 and 0.7 points.
2. **At most 2% of the calls get worse, at 95% confidence, in the mixture and in each of its components.** None did: 0 of 256 calls of the mixture in every run, which bounds the rate by 1.16%, and 0 of 160 calls of each component in the first run, 1.85%. With them the complete release rule of the paper holds: all ten statements, and a mean gain of at least 86.2 × 10⁻³ nats. The other runs have only 8 calls of every component, too few for such a bound.
3. **RTT does not gain more than the one-pass corrector.** The corrector gains 100.4 and 78.0 on the same calls. RTT is 10.8 and 9.8 behind and ahead in 14 and 41 of 256 calls.
4. **The guard around a fine-tuned copy gains 97.1 and 91.7,** more than RTT in every run, less than the corrector in the first run and more in the second. It needs two model runs.
5. **Every served call stays inside its certificate:** 1,520 of 1,520 calls. In the median the certificate lies 0.8% above the exact value.

And the one that was added after the main audit of the first run had been read:

6. **In small calls RTT holds back, and here that costs gain.** In 400 calls of 64 papers it leaves 391 unchanged and gains 1.0, with 128 papers 8.3, with 256 papers 56.9. None of these 1,200 calls gets worse. The corrector gains 98 to 106 at every size and makes 7 calls of 64 papers and one of 128 worse. On [arXiv-CS-2019](../arxiv_cs2019/), where the update was weaker, it made 28% of the calls of 64 papers worse.

## What is different from the first study

On [arXiv-CS-2019](../arxiv_cs2019/) the update learned from the papers that the frozen network had been trained on. RTT gained 17.9 in one training run and 0.8 in another, some calls got worse, and the release rule failed. Here the network is trained on papers up to 2015 and the update on those of 2016. The rest of the engine is the same. The two graphs differ as well, so this is not a controlled comparison. On development papers of arXiv-CS-2019 the same change raised RTT's gain from 28 to 55.

## What did not work

- **The gate is not better than using the whole budget.** RTT spends 0.036 of the 0.05 nats in the median. Spending the rest on the corrector afterwards gives 95.9 and 77.0, still less than the corrector alone. With a cross-fitted posterior as slope the first run gains 93.6 instead of 89.6.
- **The matched trust region hardly moves,** 1.4 and 1.8.
- **No time is saved on a CPU.** RTT takes 2.9 times one run of the frozen network, the guard and its two model runs 2.0 times.

## How it was run

| | |
|---|---|
| First run | commit [`745ca1e`](https://github.com/VKHS/RTT/commit/745ca1ede11d76f07c9063d43147dcbf7ac995c5), [`native_config.json`](../../experiments/arxiv_math2019/native_config.json), seed 1; the audit of call sizes with [`audit_call_size.py`](../../scripts/audit_call_size.py) of the same commit |
| Further runs | commit [`9faa011`](https://github.com/VKHS/RTT/commit/9faa0114a1eba7b6583726e2f02141fe2ee2143f), [`replicate_config.json`](../../experiments/arxiv_math2019/replicate_config.json), seeds 2 and 3 |
| Machine | two CPU cores, 16 GB, no GPU |
| Time | about four hours for the first run and two for each further one |

Both commits were made before a model of the respective run was trained.

## Read these numbers with care

- **One graph, one pool.** The calls of a run are drawn from the same 1,037 papers and overlap. An interval describes fresh calls on these papers. The runs differ by more than the intervals.
- **Only the last depth is open,** as in the first study. Contracts, the tube and the short window do not contribute.
- **It is not ogbn-arxiv.** Papers, features, classes, size and call size differ, so nothing here can be compared with a table of the paper.
- *Output frontier of a cross-fitted posterior* is an estimate of what is possible, from three posteriors that each saw two thirds of the calibration papers of 2017. RTT gains more than it here, so it is no upper limit.

## Files

| File | Content |
|---|---|
| [`TABLES.md`](TABLES.md) | The policies in all runs, written by [`summarise_results.py`](../../scripts/summarise_results.py) |
| `seed1/`, `seed2/`, `seed3/` | For every run: `TABLES.md`, one record per call and policy in `calls/`, the tables of the report, training logs, radii, configuration and software versions. The columns are explained in [arxiv_cs2019](../arxiv_cs2019/README.md#files) |
