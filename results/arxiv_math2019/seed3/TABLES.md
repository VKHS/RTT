# Tables

Written by [`scripts/summarise_results.py`](../../../scripts/summarise_results.py) from the records in this folder; the [notes](../README.md) say how to read them. Gains are in 10⁻³ nats per call. A call gets worse when its loss rises by more than 0.002 nats. Time is relative to one run of the frozen network, on one CPU core.

## Main audit

256 calls of 512 rows, drawn from the mixture of populations. Budgets: 0.05 nats per call and 1 nat per row.

| Policy | Gain [95% CI] | Worst call | Calls that get worse | Rate at most | Accuracy, points | Loss under the worst labels: median, largest | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Inside the network** |  |  |  |  |  |  |  |
| RTT | 25.1 [23.3, 27.0] | 0.0 | 0 of 256 | 1.16% | +0.23 | 0.018, 0.042 | 2.89 |
| RTT, then the corrector on the unused budget | 38.3 [36.2, 40.4] | -1.7 | 0 of 256 | 1.16% | +0.71 | 0.050, 0.050 | 2.96 |
| Trust region over the same candidates | 1.1 [1.1, 1.1] | 0.4 | 0 of 256 | 1.16% | +0.00 | 0.000, 0.000 | 1.97 |
| Trust region trained end to end | 1.1 [1.0, 1.1] | 0.4 | 0 of 256 | 1.16% | +0.00 | 0.000, 0.000 | 1.97 |
| **One-pass correctors** |  |  |  |  |  |  |  |
| One-pass corrector, 2 hops | 44.6 [42.8, 46.5] | 4.9 | 0 of 256 | 1.16% | +1.01 | 0.050, 0.050 | 1.07 |
| **Floors on the output, two model runs** |  |  |  |  |  |  |  |
| Floor projection of the ungated update, allocated | 43.6 [42.0, 45.2] | 10.5 | 0 of 256 | 1.16% | +0.53 | 0.031, 0.032 | 2.36 |
| Floor projection of the ungated update, uniform | 30.0 [28.8, 31.2] | 4.5 | 0 of 256 | 1.16% | +0.10 | 0.015, 0.017 | 2.14 |
| Mixing with the ungated update, allocated | 43.6 [42.0, 45.2] | 10.1 | 0 of 256 | 1.16% | +0.53 | 0.031, 0.033 | 2.23 |
| Mixing with the ungated update, uniform | 30.4 [29.2, 31.6] | 5.2 | 0 of 256 | 1.16% | +0.11 | 0.015, 0.017 | 2.14 |
| `rtt.guard` around fine-tuned (PCT) | 64.2 [61.5, 66.9] | 17.8 | 0 of 256 | 1.16% | +1.91 | 0.050, 0.050 | 2.05 |
| `rtt.guard` around the ungated update | 43.9 [42.3, 45.5] | 9.7 | 0 of 256 | 1.16% | +0.53 | 0.032, 0.033 | 2.15 |
| **No guarantee** |  |  |  |  |  |  |  |
| Fine-tuned, positive-congruent (PCT) | 85.2 [81.9, 88.5] | 28.2 | 0 of 256 | 1.16% | +2.27 | 1.144, 1.240 | 1.01 |
| Ungated update | 43.9 [42.3, 45.5] | 9.7 | 0 of 256 | 1.16% | +0.53 | 0.032, 0.033 | 1.14 |

## Populations

8 calls of 512 rows for each.

| Population | RTT | One-pass corrector, 2 hops | Trust region over the same candidates |
| --- | ---: | ---: | ---: |
| Clean | 36.5 [26.8, 46.2], 0 worse | 49.6 [38.8, 60.4], 0 worse | 1.1 [0.9, 1.3], 0 worse |
| Shifted degrees | 0.0 [0.0, 0.0], 0 worse | 57.1 [54.0, 60.3], 0 worse | 1.5 [1.4, 1.6], 0 worse |
| Stale cache | 23.5 [17.1, 30.0], 0 worse | 33.8 [24.5, 43.1], 0 worse | 0.9 [0.7, 1.1], 0 worse |
| Noisy features | 31.6 [25.4, 37.8], 0 worse | 37.1 [30.1, 44.0], 0 worse | 0.8 [0.7, 1.0], 0 worse |
| Missing edges | 24.2 [19.4, 29.0], 0 worse | 41.8 [33.0, 50.6], 0 worse | 1.0 [0.9, 1.2], 0 worse |
| Severe stress | 34.4 [28.5, 40.2], 0 worse | 45.9 [36.7, 55.0], 0 worse | 1.1 [0.9, 1.2], 0 worse |

## A bolder gate

RTT with fractions of its calibrated radius, on other fresh calls. Budgets and checker are the same. The budget spent is the median loss increase that the worst labels could cause.

| Policy | 512 rows: gain | 512 rows: calls that get worse | 512 rows: budget spent | 64 rows: gain | 64 rows: calls that get worse | 64 rows: budget spent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTT, calibrated radius | 24.2 [22.1, 26.3] | 0 of 200 | 0.018 | 0.3 [-0.3, 1.0] | 0 of 200 | 0.000 |
| RTT, 0.5 of the radius | 48.3 [46.5, 50.1] | 0 of 200 | 0.045 | 10.0 [6.7, 13.3] | 7 of 200 | 0.000 |
| RTT, 0.25 of the radius | 49.1 [47.2, 51.0] | 0 of 200 | 0.046 | 38.2 [32.4, 44.0] | 22 of 200 | 0.034 |
| One-pass corrector, 2 hops | 46.3 [44.3, 48.3] | 0 of 200 | 0.050 | 44.9 [38.3, 51.5] | 27 of 200 | 0.050 |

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
| certified mean (betting LB) |  | 22.6 | yes |
