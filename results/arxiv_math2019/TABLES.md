# Tables over all training runs

Written by [`scripts/summarise_results.py`](../../scripts/summarise_results.py) from the records of the runs, whose own tables are in [seed1](seed1/TABLES.md), [seed2](seed2/TABLES.md), [seed3](seed3/TABLES.md).

Mean gain in 10⁻³ nats per call with its 95% interval. Budgets: 0.05 nats per call and 1 nat per row. A call gets worse when its loss rises by more than 0.002 nats.

| Policy | Run 1 | Run 2 | Run 3 | Calls that get worse | Largest loss under the worst labels |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Inside the network** |  |  |  |  |  |
| RTT | 89.6 [86.9, 92.3] | 68.2 [66.1, 70.2] | 25.1 [23.3, 27.0] | 0 of 768 | 0.046 |
| RTT, then the corrector on the unused budget | 95.9 [92.9, 99.0] | 77.0 [74.6, 79.5] | 38.3 [36.2, 40.4] | 0 of 768 | 0.050 |
| RTT with the slope of a cross-fitted posterior | 93.6 [90.8, 96.4] |  |  | 0 of 256 | 0.045 |
| Trust region over the same candidates | 1.4 [1.3, 1.4] | 1.8 [1.7, 1.8] | 1.1 [1.1, 1.1] | 0 of 768 | 0.000 |
| Trust region trained end to end | 1.2 [1.1, 1.2] | 1.6 [1.5, 1.6] | 1.1 [1.0, 1.1] | 0 of 768 | 0.000 |
| **One-pass correctors** |  |  |  |  |  |
| One-pass corrector, 2 hops | 100.4 [97.3, 103.5] | 78.0 [75.9, 80.2] | 44.6 [42.8, 46.5] | 0 of 768 | 0.050 |
| One-pass corrector, 2 hops and the proposal | 98.7 [95.7, 101.8] |  |  | 0 of 256 | 0.050 |
| One-pass corrector, 4 hops and the proposal | 97.6 [94.5, 100.6] |  |  | 0 of 256 | 0.050 |
| One-pass corrector, 8 hops and the proposal | 98.1 [95.0, 101.3] |  |  | 0 of 256 | 0.050 |
| One-pass corrector, own row only | 96.6 [93.5, 99.7] |  |  | 0 of 256 | 0.050 |
| **Floors on the output, two model runs** |  |  |  |  |  |
| Floor projection of the ungated update, allocated | 87.2 [84.5, 89.8] | 71.3 [69.2, 73.4] | 43.6 [42.0, 45.2] | 0 of 768 | 0.032 |
| Floor projection of the ungated update, uniform | 62.0 [59.9, 64.0] | 53.8 [52.3, 55.3] | 30.0 [28.8, 31.2] | 0 of 768 | 0.017 |
| Mixing with the ungated update, allocated | 87.3 [84.7, 89.9] | 74.4 [72.3, 76.5] | 43.6 [42.0, 45.2] | 0 of 768 | 0.033 |
| Mixing with the ungated update, uniform | 60.3 [58.3, 62.3] | 52.2 [50.8, 53.6] | 30.4 [29.2, 31.6] | 0 of 768 | 0.017 |
| `rtt.guard` around fine-tuned (PCT) | 97.1 [93.4, 100.8] | 91.7 [88.1, 95.3] | 64.2 [61.5, 66.9] | 0 of 768 | 0.050 |
| `rtt.guard` around fine-tuned | 99.1 [95.1, 103.1] |  |  | 0 of 256 | 0.050 |
| `rtt.guard` around the ungated update | 87.3 [84.7, 90.0] | 74.4 [72.3, 76.6] | 43.9 [42.3, 45.5] | 0 of 768 | 0.033 |
| **No guarantee** |  |  |  |  |  |
| Fine-tuned, positive-congruent (PCT) | 130.2 [124.8, 135.6] | 120.9 [116.3, 125.6] | 85.2 [81.9, 88.5] | 0 of 768 | 1.486 |
| Fine-tuned on the same labels | 126.7 [121.5, 131.9] |  |  | 0 of 256 | 2.294 |
| Ungated update | 87.3 [84.7, 90.0] | 74.4 [72.3, 76.6] | 43.9 [42.3, 45.5] | 0 of 768 | 0.033 |
| **Diagnostic** |  |  |  |  |  |
| Output frontier of a cross-fitted posterior | 73.6 [71.8, 75.3] |  |  | 0 of 256 | 0.050 |

## RTT against the matched corrector

RTT minus the one-pass corrector on the same calls: -10.8 [-11.7, -10.0] in run 1, -9.8 [-11.1, -8.5] in run 2, -19.5 [-22.1, -16.9] in run 3.
