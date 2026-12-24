# arXiv-CS-2019, measured

The first complete study of the native engine on real data. All tables are in [TABLES.md](TABLES.md), and one line per call and policy is in [`calls/`](calls/). The graph, the data roles and the registered settings are described [with the experiment](../../experiments/arxiv_cs2019/). A later study, [arXiv-Math-2019](../arxiv_math2019/), lets the update learn from papers that the frozen network has not seen.

![(a) forest plot of the mean gain of thirteen policies: guarded fine-tuning 29.6, one-pass corrector 22.2, RTT 17.9, unguarded fine-tuning up to 49.1; (b) the loss increase that the worst labels could cause: at most 50 for every guaranteed policy, 220 to 1,900 for fine-tuned models without a guard; (c) gain by call size: RTT falls to zero in calls of 64 papers, the others keep theirs; (d) share of calls that get worse: 28% for the corrector at 64 papers, 0.2% for RTT](../../docs/figures/measured_arxiv_cs2019.png)

## Result in short

1. **The certificates hold.** 1,728 of 1,728 audited calls passed the checker the first time and were served with an update. A second run of the frozen network confirmed every certificate; in the median it lies 0.4% above the exact value.
2. **RTT gains 17.9 × 10⁻³ nats per call,** with 3 regressions in 768 calls (at most 1.01%, at 95%). A one-pass corrector with the same budget gains 22.2 with 10 regressions.
3. **The guard of this repository around a fine-tuned model gains 29.6 with no regression in 400 calls.** It is the best policy with a guarantee, and it needs two model runs.
4. **Calls of 64 papers are too small for a safe update here.** RTT leaves 394 of 400 unchanged. The corrector still gains on average and makes 28% of the calls worse.

## How it was run

| | |
|---|---|
| Main audit | commit [`c5df7b5`](https://github.com/VKHS/RTT/commit/c5df7b53848a862fca81f844e1ef9107178344e0), [`native_config.json`](../../experiments/arxiv_cs2019/native_config.json), seed 1 |
| Audit of call sizes | commit [`8633fbd`](https://github.com/VKHS/RTT/commit/8633fbd0e2e15eb1a40d5304fa9de97b51cc1ae7), [`audit_call_size.py`](../../scripts/audit_call_size.py), on the same trained models and fresh calls |
| Machine | two CPU cores, 16 GB, no GPU; [`environment.json`](environment.json) |
| Time | 3 h 26 min for the study, 19 min for the audit of call sizes |

Both commits were made before their audit started. The list of policies in the second audit was written after the first one had been read. It includes the fine-tuned variant that did best there; the same variant is also the best of the six on the development papers.

## What did not work

- **RTT does not beat the simple corrector here.** The gate admits about half of the budget (0.027 of 0.05 nats in the median), which costs gain and avoids regressions. Spending the rest on the corrector afterwards makes the result worse, 15.1 with 38 regressions.
- **The registered release rule fails.** Eight of its ten statements hold. Noisy features (3 regressions in 160 calls) and missing edges (1 in 160) miss the 2% target. With 160 calls only a population without a single regression can pass.
- **Planted miscalibration is not recovered.** With the short training of this diagnostic RTT takes no step at any of the four levels, although up to 0.022 nats per call were available ([`table11b_planted.csv`](tables/table11b_planted.csv)).
- **Accuracy does not improve.** The log-loss falls and accuracy moves by −0.19 points for RTT, −0.25 for the corrector and +0.34 for the guarded fine-tuned model.
- **No time is saved on a CPU.** RTT took 4.8 times one run of the frozen network in the main audit, and 3.3 times after the solver had been made faster. Two runs and the guard take 2.1.

## Read these rows with care

- *Ungated update*, *mixing*, *floor projection* and *switch* in the main audit: the registered ungated update adds both candidates of the proposal at full size, twice the step of their average. It overshoots, and that handicaps these policies. The second audit uses the average, which gains 19.8 at 512 papers.
- *RTT with budget 0.002* in the development sweep: the checker's allowance for rounding consumed the small budget and every call fell back. This was fixed before the second audit.
- `depth_exact` in [`summary.json`](summary.json) counts 24 violations. The frozen diagnostic evaluated the reference in single precision, 2 × 10⁻⁷ nats away from the double-precision charge. Evaluated in double precision, as the code now does, none of the 24 charges lies below the exact price.
- Correctors project in single precision and exceed their budget by up to 4 × 10⁻⁷ nats. With a budget of exactly 0.002 this rounding alone can count as a regression.

## Limits

- **One graph, one pool.** The intervals describe fresh calls on these 1,100 papers. The other half of the 2018 papers, used for development, gave 28.4 for RTT and 35.9 for the corrector.
- **One training run.** A [second one](../arxiv_cs2019_seed2/) leaves much less to gain: 0.8 for RTT and 2.7 for the corrector, with 2 and 57 of 256 calls worse.
- **Only the last depth is open.** Contracts, the tube and the short window do not contribute to these numbers.
- **It is not ogbn-arxiv.** Papers, features, classes, size and call size differ, so nothing here can be compared with a table of the paper.

## Files

| File | Content |
|---|---|
| [`TABLES.md`](TABLES.md) | Readable tables, written by [`summarise_results.py`](../../scripts/summarise_results.py) |
| [`calls/`](calls/) | Every call: `audit_mixture`, `audit_components`, `audit_call_size`, `audit_row_groups`, `selection`, `development` |
| [`tables/`](tables/) | The tables of the report stage, named after the tables of the paper |
| [`training/`](training/) | Training logs of every fitted part |
| [`radii.json`](radii.json), [`placement.json`](placement.json) | Calibrated radii with all scores, and the row blocks that may receive a step |
| [`config.json`](config.json), [`environment.json`](environment.json) | Complete configuration and software versions |
| [`summary.json`](summary.json) | The report: release ledger, statements, checks of the checker |

Main columns of the call records: `gain` is the fall of the mean log-loss in nats, `regress` is 1 when the loss rose by more than 0.002, `exact_S_plus` is the loss increase under the worst labels computed with a second run, `cert_damage` is the certificate for it, `max_row_dinf` the same for the worst row, `mode` the outcome of the checker (`R1` passed at once, `R2` passed after a tighter bound, `F` fallback, `NO_STEP` nothing admitted), and `latency_ratio` the time in runs of the frozen network.
