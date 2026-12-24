# Results

Everything in this folder was produced by the code in this repository.

| Folder | Content |
|---|---|
| [arxiv_cs2019](arxiv_cs2019/) | The native study on a real temporal citation graph: one record per call and policy, all tables, training logs, calibration radii and the exact configuration |
| [arxiv_cs2019_seed2](arxiv_cs2019_seed2/) | The same study with another training seed and fewer calls |
| [arxiv_math2019](arxiv_math2019/) | The native study on a second graph, where the update learns from papers that the frozen network has not seen: three training runs with all records, tables and logs |
| [arxiv_architectures](arxiv_architectures/) | One recipe on six frozen architectures, three training runs each, on a graph that was not used before: one record per call and policy |
| [guard_updates](guard_updates/) | The guard around six kinds of good and broken updates on four sets of images and texts: one record per call, policy and budget |
| [language_model](language_model/) | The guard around fine-tuned copies and a broken one of a small language model, on five kinds of text: one record per block of 128 tokens, three training runs |
| [paper_checks](paper_checks/) | 145 numbers printed in the paper, recomputed from its own text by [`experiments/paper_checks/run.py`](../experiments/paper_checks/run.py) |

Values that the paper reports and this repository has not measured are drawn in Figures 7 to 12 of the [front page](../README.md#results-reported-in-the-paper) and marked as such. [EVIDENCE.md](../docs/EVIDENCE.md) says which claim rests on what.

To add a study, run it and export it with [`scripts/export_results.py`](../scripts/export_results.py). Runs in which RTT loses are as welcome as runs in which it wins.
