# Tables

Written by [`run.py`](../../experiments/arxiv_architectures/run.py) from the records in this folder. Gains are in 10⁻³ nats per call. A call gets worse when its loss rises by more than 0.002 nats. *No budget* serves the prediction that RTT and the corrector use as it is.

## Gain

Mean over 3 training runs with 400 calls each, and the lowest and the highest run.

| Frozen network | Accuracy, frozen → RTT | RTT | One-pass corrector | No budget | Part of the corrector's gain that RTT keeps |
|---|---:|---:|---:|---:|---:|
| GraphSAGE, 2 layers | 60.7% → 62.1% | 52.8 (47.9 to 56.7) | 59.0 (49.0 to 66.6) | 105.3 (89.0 to 114.3) | 90% |
| GCN, 3 layers | 62.1% → 64.9% | 58.5 (43.4 to 71.3) | 61.0 (44.7 to 73.6) | 106.6 (75.9 to 129.5) | 96% |
| APPNP, 16 steps | 63.3% → 64.9% | 67.1 (42.4 to 101.2) | 71.5 (43.3 to 107.4) | 115.4 (82.3 to 153.4) | 94% |
| GCNII, 16 layers | 63.9% → 66.0% | 71.1 (49.5 to 85.2) | 73.2 (52.9 to 85.3) | 111.1 (105.7 to 120.5) | 97% |
| GRAND, 16 steps | 63.7% → 65.4% | 57.8 (40.5 to 75.3) | 58.5 (40.6 to 76.5) | 83.5 (58.6 to 133.0) | 99% |
| Tanh diffusion, 32 steps | 63.9% → 65.0% | 45.6 (34.5 to 55.2) | 46.7 (34.4 to 58.3) | 58.1 (33.2 to 81.5) | 98% |

## Harm

Calls that get worse with a 95% upper bound on their rate, the largest loss of a call, and the largest loss that the worst labels could cause.

| Frozen network | RTT: worse | Rate at most | Corrector: worse | No budget: worse | Largest loss: RTT | No budget | Worst labels: RTT | No budget |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GraphSAGE, 2 layers | 0 of 1,200 | 0.25% | 0 | 2 | 0.000 | 0.006 | 0.050 | 3.26 |
| GCN, 3 layers | 0 of 1,200 | 0.25% | 0 | 5 | 0.000 | 0.018 | 0.050 | 4.13 |
| APPNP, 16 steps | 1 of 1,200 | 0.39% | 0 | 1 | 0.003 | 0.010 | 0.050 | 3.61 |
| GCNII, 16 layers | 0 of 1,200 | 0.25% | 0 | 4 | 0.000 | 0.018 | 0.050 | 3.44 |
| GRAND, 16 steps | 0 of 1,200 | 0.25% | 1 | 44 | 0.001 | 0.069 | 0.050 | 3.12 |
| Tanh diffusion, 32 steps | 0 of 1,200 | 0.25% | 1 | 70 | 0.002 | 0.072 | 0.050 | 3.10 |
| **All** | 1 of 7,200 |  | 2 | 126 |  |  |  |  |

## Time

Median over the calls. One run of the frozen network in seconds, and what a policy takes from the call to its released prediction, in such runs.

| Frozen network | One run, seconds | RTT | One-pass corrector |
|---|---:|---:|---:|
| GraphSAGE, 2 layers | 0.08 | 2.68 | 1.25 |
| GCN, 3 layers | 0.08 | 2.49 | 1.23 |
| APPNP, 16 steps | 0.24 | 1.47 | 1.07 |
| GCNII, 16 layers | 0.38 | 1.32 | 1.05 |
| GRAND, 16 steps | 0.37 | 1.33 | 1.05 |
| Tanh diffusion, 32 steps | 0.62 | 1.17 | 1.03 |

## Run by run

Mean gain with its 95% interval. The radius belongs to the calibrated uncertainty, and *selected* says whether the policy passed on the selection papers.

| Frozen network | Seed | Selected | Radius | Accuracy, frozen → RTT | RTT | Worse | One-pass corrector | Worse | Calls left unchanged |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| GraphSAGE, 2 layers | 1 | yes | 1.82 | 63.8% → 64.6% | 47.9 [46.6, 49.1] | 0 | 49.0 [47.8, 50.3] | 0 | 0 |
| GraphSAGE, 2 layers | 2 | yes | 2.01 | 58.9% → 61.2% | 53.9 [52.7, 55.1] | 0 | 61.4 [60.1, 62.7] | 0 | 0 |
| GraphSAGE, 2 layers | 3 | yes | 2.22 | 59.4% → 60.7% | 56.7 [55.1, 58.2] | 0 | 66.6 [64.9, 68.2] | 0 | 0 |
| GCN, 3 layers | 1 | yes | 3.17 | 61.9% → 64.4% | 43.4 [42.0, 44.9] | 0 | 44.7 [43.2, 46.2] | 0 | 0 |
| GCN, 3 layers | 2 | yes | 3.21 | 62.6% → 64.3% | 60.7 [58.4, 63.0] | 0 | 64.7 [62.4, 67.1] | 0 | 0 |
| GCN, 3 layers | 3 | yes | 1.38 | 61.7% → 65.9% | 71.3 [69.4, 73.2] | 0 | 73.6 [71.8, 75.5] | 0 | 0 |
| APPNP, 16 steps | 1 | yes | 1.72 | 64.2% → 66.2% | 42.4 [40.9, 44.0] | 1 | 43.3 [41.7, 44.9] | 0 | 0 |
| APPNP, 16 steps | 2 | yes | 2.15 | 61.6% → 63.0% | 101.2 [97.8, 104.7] | 0 | 107.4 [103.8, 111.0] | 0 | 0 |
| APPNP, 16 steps | 3 | yes | 1.58 | 64.0% → 65.7% | 57.6 [55.6, 59.7] | 0 | 64.0 [61.7, 66.2] | 0 | 0 |
| GCNII, 16 layers | 1 | yes | 3.38 | 65.7% → 68.0% | 49.5 [47.8, 51.2] | 0 | 52.9 [51.1, 54.6] | 0 | 0 |
| GCNII, 16 layers | 2 | yes | 1.93 | 62.7% → 63.6% | 85.2 [82.0, 88.3] | 0 | 85.3 [82.2, 88.5] | 0 | 0 |
| GCNII, 16 layers | 3 | yes | 3.20 | 63.2% → 66.4% | 78.7 [76.0, 81.4] | 0 | 81.3 [78.7, 84.0] | 0 | 0 |
| GRAND, 16 steps | 1 | yes | 3.35 | 67.0% → 68.1% | 40.5 [38.9, 42.0] | 0 | 40.6 [39.0, 42.2] | 1 | 0 |
| GRAND, 16 steps | 2 | yes | 3.23 | 61.4% → 62.6% | 57.7 [56.0, 59.4] | 0 | 58.2 [56.6, 59.9] | 0 | 0 |
| GRAND, 16 steps | 3 | yes | 2.66 | 62.9% → 65.4% | 75.3 [73.4, 77.2] | 0 | 76.5 [74.6, 78.4] | 0 | 0 |
| Tanh diffusion, 32 steps | 1 | yes | 1.97 | 68.7% → 70.1% | 34.5 [33.1, 35.9] | 0 | 34.4 [32.9, 35.8] | 0 | 0 |
| Tanh diffusion, 32 steps | 2 | yes | 4.43 | 60.9% → 61.4% | 55.2 [53.2, 57.2] | 0 | 58.3 [56.3, 60.4] | 0 | 0 |
| Tanh diffusion, 32 steps | 3 | yes | 2.12 | 62.1% → 63.6% | 47.1 [45.3, 48.8] | 0 | 47.3 [45.5, 49.1] | 1 | 0 |
