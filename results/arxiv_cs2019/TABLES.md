# Tables

Written by [`scripts/summarise_results.py`](../../scripts/summarise_results.py) from the records in this folder; the [notes](README.md) say how to read them. Gains are in 10⁻³ nats per call. A call gets worse when its loss rises by more than 0.002 nats. Time is relative to one run of the frozen network, on one CPU core.

## Main audit

768 calls of 512 rows, drawn from the mixture of populations. Budgets: 0.05 nats per call and 1 nat per row.

| Policy | Gain [95% CI] | Worst call | Calls that get worse | Rate at most | Accuracy, points | Loss under the worst labels: median, largest | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Inside the network** |  |  |  |  |  |  |  |
| RTT | 17.9 [17.4, 18.5] | -5.3 | 3 of 768 | 1.01% | -0.19 | 0.027, 0.047 | 4.79 |
| RTT, then the corrector on the unused budget | 15.1 [14.4, 15.9] | -16.8 | 38 of 768 | 6.44% | -0.36 | 0.050, 0.050 | 4.89 |
| RTT without a row budget | 15.1 [14.2, 16.0] | -3.7 | 1 of 256 | 1.84% | -0.13 | 0.022, 0.046 | 4.51 |
| RTT with symmetric prices, budget 0.05 | 3.0 [2.9, 3.1] | 0.9 | 0 of 256 | 1.16% | -0.01 | 0.002, 0.003 | 4.57 |
| RTT with symmetric prices, budget 0.30 | 14.7 [14.0, 15.4] | 2.2 | 0 of 256 | 1.16% | -0.11 | 0.017, 0.025 | 4.51 |
| RTT with the slope of a cross-fitted posterior | 20.8 [20.0, 21.6] | -5.9 | 12 of 768 | 2.52% | -0.32 | 0.044, 0.049 | 5.91 |
| Trust region over the same candidates | 5.1 [5.0, 5.2] | 1.0 | 0 of 768 | 0.39% | -0.04 | 0.004, 0.005 | 2.11 |
| Trust region trained end to end | 5.2 [5.0, 5.3] | 1.0 | 0 of 768 | 0.39% | -0.04 | 0.004, 0.005 | 2.12 |
| **One-pass correctors** |  |  |  |  |  |  |  |
| One-pass corrector, 2 hops | 22.2 [21.4, 22.9] | -6.3 | 10 of 768 | 2.20% | -0.25 | 0.050, 0.050 | 1.10 |
| One-pass corrector, 2 hops and the proposal | 20.4 [19.6, 21.3] | -9.3 | 13 of 768 | 2.68% | -0.18 | 0.050, 0.050 | 1.63 |
| One-pass corrector, 4 hops and the proposal | 20.1 [19.3, 20.9] | -10.0 | 16 of 768 | 3.15% | -0.21 | 0.050, 0.050 | 1.63 |
| One-pass corrector, 8 hops and the proposal | 21.5 [20.7, 22.4] | -8.3 | 10 of 768 | 2.20% | -0.05 | 0.050, 0.050 | 1.64 |
| One-pass corrector, own row only | 15.0 [14.3, 15.7] | -14.2 | 30 of 768 | 5.26% | -0.23 | 0.050, 0.050 | 1.08 |
| **Floors on the output, two model runs** |  |  |  |  |  |  |  |
| Floor projection of the ungated update, allocated | 14.6 [13.9, 15.4] | -12.6 | 41 of 768 | 6.87% | -0.77 | 0.050, 0.050 | 2.46 |
| Floor projection of the ungated update, uniform | 16.2 [15.6, 16.7] | -3.1 | 2 of 768 | 0.82% | -0.03 | 0.021, 0.024 | 2.20 |
| Mixing with the ungated update, allocated | 16.3 [15.6, 17.1] | -12.1 | 24 of 768 | 4.37% | -0.68 | 0.050, 0.050 | 2.32 |
| Mixing with the ungated update, uniform | 16.4 [15.9, 17.0] | -2.7 | 2 of 768 | 0.82% | -0.03 | 0.021, 0.024 | 2.20 |
| **No guarantee** |  |  |  |  |  |  |  |
| Fine-tuned, positive-congruent (PCT) | 49.1 [48.0, 50.2] | 7.0 | 0 of 768 | 0.39% | +0.49 | 0.914, 0.973 | 1.01 |
| Fine-tuned, KL to the frozen model | 46.6 [45.6, 47.6] | 7.8 | 0 of 768 | 0.39% | +0.42 | 0.835, 0.888 | 1.02 |
| Fine-tuned, regression-aware | 42.4 [41.5, 43.3] | 4.6 | 0 of 768 | 0.39% | +0.34 | 1.432, 1.486 | 1.01 |
| Fine-tuned on the corruptions | 41.3 [39.8, 42.7] | -13.9 | 13 of 768 | 2.68% | -0.16 | 1.761, 1.841 | 1.01 |
| Fine-tuned on the same labels | 34.7 [33.1, 36.3] | -25.6 | 72 of 768 | 11.29% | -0.50 | 1.859, 1.941 | 1.01 |
| Fine-tuned, worst-case penalty | 28.9 [28.0, 29.9] | -7.6 | 8 of 768 | 1.87% | -0.05 | 0.224, 0.253 | 1.01 |
| Switch between the models at a tested threshold | -2.4 [-3.0, -1.9] | -25.7 | 408 of 768 | 56.14% | -0.34 | 0.023, 0.043 | 2.23 |
| Ungated update | -29.1 [-30.3, -27.9] | -73.0 | 733 of 768 | 96.61% | -3.10 | 0.134, 0.165 | 1.19 |
| **Diagnostic** |  |  |  |  |  |  |  |
| Output frontier of a cross-fitted posterior | 30.6 [29.9, 31.3] | -1.3 | 0 of 768 | 0.39% | +0.34 | 0.050, 0.050 |  |

## Populations

160 calls of 512 rows for each.

| Population | RTT | One-pass corrector, 2 hops | Trust region over the same candidates | Output frontier of a cross-fitted posterior |
| --- | ---: | ---: | ---: | ---: |
| Clean | 16.7 [15.9, 17.5], 0 worse | 21.0 [19.7, 22.2], 0 worse | 5.2 [5.0, 5.4], 0 worse | 30.0 [28.8, 31.2], 0 worse |
| Shifted degrees | 27.2 [26.3, 28.1], 0 worse | 35.0 [33.8, 36.2], 0 worse | 6.4 [6.2, 6.6], 0 worse | 40.4 [39.4, 41.4], 0 worse |
| Stale cache | 14.7 [13.8, 15.6], 0 worse | 17.4 [16.1, 18.8], 2 worse | 4.5 [4.2, 4.7], 0 worse | 23.6 [22.5, 24.8], 0 worse |
| Noisy features | 13.9 [12.7, 15.0], 3 worse | 15.8 [14.5, 17.2], 4 worse | 4.3 [4.1, 4.5], 0 worse | 27.6 [26.3, 28.9], 0 worse |
| Missing edges | 16.6 [15.7, 17.5], 1 worse | 21.9 [20.5, 23.3], 1 worse | 5.2 [5.0, 5.5], 0 worse | 31.3 [29.9, 32.7], 0 worse |
| Severe stress | 16.0 [15.1, 16.8], 0 worse | 19.2 [18.0, 20.5], 1 worse | 5.1 [4.8, 5.3], 0 worse | 29.0 [27.9, 30.2], 0 worse |

## Calls of other sizes

A second audit with 400 fresh calls of every size: gain and share of calls that get worse. No policy was recalibrated for the smaller calls.

| Policy | 64 rows | 128 rows | 256 rows | 512 rows |
| --- | ---: | ---: | ---: | ---: |
| RTT | 0.0 [-0.1, 0.1], 0.2% | 0.8 [0.5, 1.1], 0.2% | 7.0 [6.4, 7.7], 1.0% | 18.1 [17.4, 18.9], 0.5% |
| RTT with budget 0.002 | 0.0 [0.0, 0.0], 0.0% | 0.2 [0.2, 0.3], 0.0% | 1.6 [1.5, 1.7], 0.0% | 2.5 [2.4, 2.6], 0.0% |
| One-pass corrector, 2 hops | 18.2 [15.1, 21.4], 28.0% | 20.7 [18.6, 22.9], 12.5% | 20.5 [19.2, 21.9], 5.0% | 22.3 [21.4, 23.3], 1.0% |
| The same with budget 0.02 | 14.4 [12.1, 16.6], 26.0% | 16.0 [14.5, 17.6], 10.2% | 16.2 [15.2, 17.2], 3.5% | 17.3 [16.6, 18.0], 0.2% |
| The same with budget 0.01 | 11.8 [10.0, 13.6], 26.0% | 12.9 [11.6, 14.1], 10.2% | 13.1 [12.3, 13.9], 2.8% | 13.8 [13.3, 14.3], 0.2% |
| The same with budget 0.002 | 6.3 [5.2, 7.4], 22.0% | 6.8 [6.1, 7.6], 6.8% | 7.1 [6.6, 7.7], 0.5% | 7.4 [7.1, 7.7], 0.0% |
| `rtt.guard` around fine-tuned (PCT) | 27.5 [25.1, 30.0], 11.8% | 27.5 [25.7, 29.2], 3.8% | 28.4 [27.1, 29.7], 0.2% | 29.6 [28.6, 30.7], 0.0% |
| `rtt.guard` around fine-tuned | 20.3 [17.7, 23.0], 22.5% | 20.8 [18.9, 22.8], 11.5% | 21.1 [19.6, 22.6], 7.8% | 23.7 [22.5, 24.8], 5.0% |
| `rtt.guard` around the ungated update | 16.5 [13.7, 19.2], 27.0% | 19.1 [17.2, 21.0], 12.2% | 18.6 [17.4, 19.9], 5.5% | 19.8 [18.9, 20.8], 0.8% |
| Fine-tuned, positive-congruent (PCT) | 49.3 [46.0, 52.7], 4.8% | 48.1 [45.8, 50.4], 0.5% | 49.4 [47.7, 51.2], 0.0% | 50.9 [49.5, 52.3], 0.0% |
| Fine-tuned on the same labels | 34.6 [29.7, 39.4], 22.5% | 33.4 [29.9, 36.8], 15.8% | 34.4 [31.7, 37.1], 11.2% | 37.5 [35.4, 39.5], 5.5% |
| Ungated update | 16.5 [13.7, 19.2], 27.0% | 19.1 [17.2, 21.0], 12.2% | 18.6 [17.4, 19.9], 5.5% | 19.8 [18.9, 20.8], 0.8% |
| Calls that RTT leaves unchanged | 394 | 348 | 84 | 0 |

## Release rule

Upper bounds at 95% for the rates, a lower bound for the mean gain. A rate passes below 2%, the gain above 3.

| Statement | Events | Bound | Holds |
| --- | ---: | ---: | --- |
| mixture event d > zeta | 3 of 768 | 1.01% | yes |
| call-accuracy drop > 1 point | 4 of 768 | 1.19% | yes |
| negative flips on > 2% of the call | 0 of 768 | 0.39% | yes |
| component: clean | 0 of 160 | 1.85% | yes |
| component: degree | 0 of 160 | 1.85% | yes |
| component: cache | 0 of 160 | 1.85% | yes |
| component: noise | 3 of 160 | 4.77% | **no** |
| component: dropout | 1 of 160 | 2.93% | **no** |
| component: stress (separate) | 0 of 160 | 1.85% | yes |
| certified mean (betting LB) |  | 17.2 | yes |
