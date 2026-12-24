# Tables

Written by [`scripts/summarise_results.py`](../../scripts/summarise_results.py) from the records in this folder; the [notes](README.md) say how to read them. Gains are in 10⁻³ nats per call. A call gets worse when its loss rises by more than 0.002 nats. Time is relative to one run of the frozen network, on one CPU core.

## Main audit

256 calls of 512 rows, drawn from the mixture of populations. Budgets: 0.05 nats per call and 1 nat per row.

| Policy | Gain [95% CI] | Worst call | Calls that get worse | Rate at most | Accuracy, points | Loss under the worst labels: median, largest | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Inside the network** |  |  |  |  |  |  |  |
| RTT | 0.8 [0.6, 1.0] | -4.0 | 2 of 256 | 2.44% | -0.08 | 0.000, 0.031 | 4.00 |
| RTT, then the corrector on the unused budget | 2.1 [1.2, 3.1] | -19.4 | 66 of 256 | 30.67% | -0.59 | 0.050, 0.050 | 4.09 |
| RTT with the slope of a cross-fitted posterior | 5.6 [5.1, 6.0] | -3.7 | 2 of 256 | 2.44% | -0.13 | 0.013, 0.024 | 5.53 |
| Trust region over the same candidates | 3.8 [3.6, 4.0] | -0.5 | 0 of 256 | 1.16% | -0.09 | 0.008, 0.008 | 2.12 |
| Trust region trained end to end | 3.7 [3.4, 3.9] | -0.5 | 0 of 256 | 1.16% | -0.09 | 0.007, 0.008 | 2.12 |
| **One-pass correctors** |  |  |  |  |  |  |  |
| One-pass corrector, 2 hops | 2.7 [1.8, 3.5] | -16.4 | 57 of 256 | 26.97% | -0.50 | 0.050, 0.050 | 1.10 |
| One-pass corrector, 2 hops and the proposal | -1.3 [-2.3, -0.4] | -19.1 | 112 of 256 | 49.08% | -0.72 | 0.050, 0.050 | 1.64 |
| One-pass corrector, 4 hops and the proposal | -2.8 [-3.8, -1.9] | -21.3 | 135 of 256 | 58.02% | -0.82 | 0.050, 0.050 | 1.65 |
| One-pass corrector, 8 hops and the proposal | -1.1 [-2.1, -0.2] | -20.4 | 111 of 256 | 48.69% | -0.70 | 0.050, 0.050 | 1.64 |
| One-pass corrector, own row only | -2.9 [-3.6, -2.2] | -17.9 | 134 of 256 | 57.63% | -0.62 | 0.050, 0.050 | 1.09 |
| **Floors on the output, two model runs** |  |  |  |  |  |  |  |
| Floor projection of the ungated update, allocated | 0.8 [-0.1, 1.7] | -19.4 | 91 of 256 | 40.77% | -0.45 | 0.050, 0.050 | 2.48 |
| Floor projection of the ungated update, uniform | 7.4 [6.9, 7.9] | -3.4 | 2 of 256 | 2.44% | +0.02 | 0.016, 0.018 | 2.20 |
| Mixing with the ungated update, allocated | 1.6 [0.7, 2.5] | -17.8 | 83 of 256 | 37.57% | -0.46 | 0.050, 0.050 | 2.33 |
| Mixing with the ungated update, uniform | 7.3 [6.8, 7.8] | -2.3 | 2 of 256 | 2.44% | +0.02 | 0.016, 0.018 | 2.20 |
| **No guarantee** |  |  |  |  |  |  |  |
| Ungated update | -17.6 [-19.0, -16.2] | -47.0 | 234 of 256 | 94.11% | -2.33 | 0.097, 0.105 | 1.20 |
| **Diagnostic** |  |  |  |  |  |  |  |
| Output frontier of a cross-fitted posterior | 48.1 [46.6, 49.7] | 11.9 | 0 of 256 | 1.16% | +0.73 | 0.050, 0.050 |  |

## Populations

8 calls of 512 rows for each.

| Population | RTT | One-pass corrector, 2 hops | Trust region over the same candidates | Output frontier of a cross-fitted posterior |
| --- | ---: | ---: | ---: | ---: |
| Clean | 0.2 [-0.2, 0.7], 0 worse | 6.1 [1.9, 10.4], 1 worse | 4.3 [3.0, 5.7], 0 worse | 41.4 [37.4, 45.4], 0 worse |
| Shifted degrees | 0.0 [0.0, 0.0], 0 worse | 9.1 [4.1, 14.1], 0 worse | 5.2 [4.0, 6.4], 0 worse | 64.1 [59.7, 68.5], 0 worse |
| Stale cache | 0.2 [-0.2, 0.6], 0 worse | 1.6 [-1.2, 4.4], 2 worse | 2.8 [2.3, 3.3], 0 worse | 41.1 [30.0, 52.3], 0 worse |
| Noisy features | 2.5 [0.8, 4.1], 0 worse | -0.7 [-3.9, 2.5], 3 worse | 2.9 [1.9, 4.0], 0 worse | 43.2 [39.1, 47.3], 0 worse |
| Missing edges | 0.7 [-0.3, 1.7], 0 worse | 0.7 [-3.9, 5.4], 3 worse | 3.4 [2.3, 4.5], 0 worse | 35.8 [30.0, 41.5], 0 worse |
| Severe stress | 0.6 [0.0, 1.3], 0 worse | 2.3 [-2.5, 7.2], 2 worse | 3.5 [2.2, 4.8], 0 worse | 43.6 [40.1, 47.1], 0 worse |

## Release rule

Upper bounds at 95% for the rates, a lower bound for the mean gain. A rate passes below 2%, the gain above 3.

| Statement | Events | Bound | Holds |
| --- | ---: | ---: | --- |
| mixture event d > zeta | 2 of 256 | 2.44% | **no** |
| call-accuracy drop > 1 point | 2 of 256 | 2.44% | **no** |
| negative flips on > 2% of the call | 0 of 256 | 1.16% | yes |
| component: clean | 0 of 8 | 31.23% | **no** |
| component: degree | 0 of 8 | 31.23% | **no** |
| component: cache | 0 of 8 | 31.23% | **no** |
| component: noise | 0 of 8 | 31.23% | **no** |
| component: dropout | 0 of 8 | 31.23% | **no** |
| component: stress (separate) | 0 of 8 | 31.23% | **no** |
| certified mean (betting LB) |  | -0.0 | **no** |
