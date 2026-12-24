# arXiv-CS-2019, second training run

The study of [arxiv_cs2019](../arxiv_cs2019/) repeated with seed 2, which changes the division of the papers into roles, the frozen network, the update and every head. It audits 256 calls of 512 papers with [`replicate_config.json`](../../experiments/arxiv_cs2019/replicate_config.json) and leaves out the fine-tuned models. All tables are in [TABLES.md](TABLES.md).

| 256 calls of 512 papers | Gain, 10⁻³ nats [95% CI] | Calls that get worse | Largest loss under the worst labels, nats |
|---|---:|---:|---:|
| RTT | 0.8 [0.6, 1.0] | 2 | 0.031 |
| One-pass corrector | 2.7 [1.8, 3.5] | 57 | 0.050 |
| Trust region | 3.8 [3.6, 4.0] | 0 | 0.008 |

**The update has little to offer here, and RTT notices.** The frozen network of this run trained twice as long as the one of the first run. It has a log-loss of 0.76 instead of 0.83 on papers of 2017, and 0.49 instead of 0.69 on its own training papers. The update is trained on those same papers, where the network makes few mistakes, and what it learns no longer helps on new ones. RTT leaves 157 of 256 calls unchanged and makes 2 worse. The corrector spends its full budget on every call and makes 57 worse.

**The protocol would not have released it.** On the selection papers of 2017 the member failed the regression test, with 10 of 150 calls worse under noisy features, so the registered decision is to keep serving the frozen network. The numbers above audit that member for the record.

A posterior that is trained on papers of 2017, which the frozen network has not seen, still finds 48 × 10⁻³ nats inside the same budgets (*output frontier of a cross-fitted posterior* in the tables). The update should therefore learn from papers that the frozen network was not trained on.
