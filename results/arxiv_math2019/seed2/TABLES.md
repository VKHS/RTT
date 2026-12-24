# Tables

Written by [`scripts/summarise_results.py`](../../../scripts/summarise_results.py) from the records in this folder; the [notes](../README.md) say how to read them. Gains are in 10⁻³ nats per call. A call gets worse when its loss rises by more than 0.002 nats. Time is relative to one run of the frozen network, on one CPU core.

## Main audit

256 calls of 512 rows, drawn from the mixture of populations. Budgets: 0.05 nats per call and 1 nat per row.

| Policy | Gain [95% CI] | Worst call | Calls that get worse | Rate at most | Accuracy, points | Loss under the worst labels: median, largest | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Inside the network** |  |  |  |  |  |  |  |
| RTT | 68.2 [66.1, 70.2] | 19.2 | 0 of 256 | 1.16% | +0.68 | 0.031, 0.046 | 2.96 |
| RTT, then the corrector on the unused budget | 77.0 [74.6, 79.5] | 10.0 | 0 of 256 | 1.16% | +0.87 | 0.050, 0.050 | 3.02 |
| Trust region over the same candidates | 1.8 [1.7, 1.8] | 0.7 | 0 of 256 | 1.16% | +0.01 | 0.000, 0.000 | 1.95 |
| Trust region trained end to end | 1.6 [1.5, 1.6] | 0.6 | 0 of 256 | 1.16% | +0.00 | 0.000, 0.000 | 1.96 |
| **One-pass correctors** |  |  |  |  |  |  |  |
| One-pass corrector, 2 hops | 78.0 [75.9, 80.2] | 20.0 | 0 of 256 | 1.16% | +1.34 | 0.050, 0.050 | 1.07 |
| **Floors on the output, two model runs** |  |  |  |  |  |  |  |
| Floor projection of the ungated update, allocated | 71.3 [69.2, 73.4] | 18.4 | 0 of 256 | 1.16% | +0.73 | 0.030, 0.032 | 2.34 |
| Floor projection of the ungated update, uniform | 53.8 [52.3, 55.3] | 16.3 | 0 of 256 | 1.16% | +0.09 | 0.015, 0.016 | 2.13 |
| Mixing with the ungated update, allocated | 74.4 [72.3, 76.5] | 20.7 | 0 of 256 | 1.16% | +0.79 | 0.031, 0.033 | 2.22 |
| Mixing with the ungated update, uniform | 52.2 [50.8, 53.6] | 15.7 | 0 of 256 | 1.16% | +0.11 | 0.015, 0.016 | 2.13 |
| `rtt.guard` around fine-tuned (PCT) | 91.7 [88.1, 95.3] | 22.0 | 0 of 256 | 1.16% | +2.07 | 0.050, 0.050 | 2.05 |
| `rtt.guard` around the ungated update | 74.4 [72.3, 76.6] | 20.1 | 0 of 256 | 1.16% | +0.79 | 0.031, 0.033 | 2.14 |
| **No guarantee** |  |  |  |  |  |  |  |
| Fine-tuned, positive-congruent (PCT) | 120.9 [116.3, 125.6] | 40.4 | 0 of 256 | 1.16% | +2.98 | 1.369, 1.486 | 1.03 |
| Ungated update | 74.4 [72.3, 76.6] | 20.1 | 0 of 256 | 1.16% | +0.79 | 0.031, 0.033 | 1.13 |

## Populations

8 calls of 512 rows for each.

| Population | RTT | One-pass corrector, 2 hops | Trust region over the same candidates |
| --- | ---: | ---: | ---: |
| Clean | 75.3 [62.6, 88.1], 0 worse | 83.3 [67.9, 98.6], 0 worse | 1.8 [1.6, 2.1], 0 worse |
| Shifted degrees | 69.6 [61.6, 77.7], 0 worse | 87.5 [83.5, 91.4], 0 worse | 2.4 [2.3, 2.4], 0 worse |
| Stale cache | 59.9 [52.8, 67.0], 0 worse | 67.7 [58.7, 76.7], 0 worse | 1.4 [1.3, 1.6], 0 worse |
| Noisy features | 93.8 [75.4, 112.3], 0 worse | 96.7 [80.3, 113.1], 0 worse | 1.9 [1.5, 2.2], 0 worse |
| Missing edges | 61.3 [45.8, 76.9], 0 worse | 72.2 [58.8, 85.6], 0 worse | 1.7 [1.4, 2.0], 0 worse |
| Severe stress | 69.7 [60.4, 79.0], 0 worse | 77.5 [65.9, 89.0], 0 worse | 1.8 [1.6, 2.0], 0 worse |

## A bolder gate

RTT with fractions of its calibrated radius, on other fresh calls. Budgets and checker are the same. The budget spent is the median loss increase that the worst labels could cause.

| Policy | 512 rows: gain | 512 rows: calls that get worse | 512 rows: budget spent | 64 rows: gain | 64 rows: calls that get worse | 64 rows: budget spent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTT, calibrated radius | 67.9 [65.6, 70.1] | 0 of 200 | 0.029 | 0.0 [0.0, 0.0] | 0 of 200 | 0.000 |
| RTT, 0.5 of the radius | 82.9 [80.3, 85.4] | 0 of 200 | 0.045 | 32.7 [26.4, 38.9] | 2 of 200 | 0.008 |
| RTT, 0.25 of the radius | 83.0 [80.4, 85.5] | 0 of 200 | 0.045 | 70.8 [63.1, 78.5] | 7 of 200 | 0.039 |
| One-pass corrector, 2 hops | 78.3 [76.0, 80.7] | 0 of 200 | 0.050 | 74.8 [66.3, 83.3] | 9 of 200 | 0.050 |

## Release rule

Upper bounds at 95% for the rates, a lower bound for the mean gain. A rate passes below 2%, the gain above 3.

| Statement | Events | Bound | Holds |
| --- | ---: | ---: | --- |
| mixture event d > zeta | 0 of 256 | 1.16% | yes |
| call-accuracy drop > 1 point | 0 of 256 | 1.16% | yes |
| negative flips on > 2% of the call | 0 of 256 | 1.16% | yes |
| component: clean | 0 of 8 | 31.23% | **no** |
| component: degree | 0 of 8 | 31.23% | **no** |
| component: cache | 0 of 8 | 31.23% | **no** |
| component: noise | 0 of 8 | 31.23% | **no** |
| component: dropout | 0 of 8 | 31.23% | **no** |
| component: stress (separate) | 0 of 8 | 31.23% | **no** |
| certified mean (betting LB) |  | 65.4 | yes |
