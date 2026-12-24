# Tables

Written by [`scripts/summarise_results.py`](../../../scripts/summarise_results.py) from the records in this folder; the [notes](../README.md) say how to read them. Gains are in 10⁻³ nats per call. A call gets worse when its loss rises by more than 0.002 nats. Time is relative to one run of the frozen network, on one CPU core.

## Main audit

256 calls of 512 rows, drawn from the mixture of populations. Budgets: 0.05 nats per call and 1 nat per row.

| Policy | Gain [95% CI] | Worst call | Calls that get worse | Rate at most | Accuracy, points | Loss under the worst labels: median, largest | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Inside the network** |  |  |  |  |  |  |  |
| RTT | 89.6 [86.9, 92.3] | 33.8 | 0 of 256 | 1.16% | +1.12 | 0.038, 0.041 | 2.91 |
| RTT, then the corrector on the unused budget | 95.9 [92.9, 99.0] | 30.0 | 0 of 256 | 1.16% | +1.16 | 0.050, 0.050 | 2.96 |
| RTT with the slope of a cross-fitted posterior | 93.6 [90.8, 96.4] | 38.9 | 0 of 256 | 1.16% | +1.11 | 0.039, 0.045 | 3.47 |
| Trust region over the same candidates | 1.4 [1.3, 1.4] | 0.6 | 0 of 256 | 1.16% | +0.00 | 0.000, 0.000 | 1.96 |
| Trust region trained end to end | 1.2 [1.1, 1.2] | 0.5 | 0 of 256 | 1.16% | +0.00 | 0.000, 0.000 | 1.97 |
| **One-pass correctors** |  |  |  |  |  |  |  |
| One-pass corrector, 2 hops | 100.4 [97.3, 103.5] | 37.8 | 0 of 256 | 1.16% | +1.09 | 0.050, 0.050 | 1.06 |
| One-pass corrector, 2 hops and the proposal | 98.7 [95.7, 101.8] | 33.7 | 0 of 256 | 1.16% | +0.87 | 0.050, 0.050 | 1.38 |
| One-pass corrector, 4 hops and the proposal | 97.6 [94.5, 100.6] | 37.8 | 0 of 256 | 1.16% | +1.04 | 0.050, 0.050 | 1.38 |
| One-pass corrector, 8 hops and the proposal | 98.1 [95.0, 101.3] | 37.7 | 0 of 256 | 1.16% | +1.00 | 0.050, 0.050 | 1.41 |
| One-pass corrector, own row only | 96.6 [93.5, 99.7] | 30.8 | 0 of 256 | 1.16% | +0.77 | 0.050, 0.050 | 1.04 |
| **Floors on the output, two model runs** |  |  |  |  |  |  |  |
| Floor projection of the ungated update, allocated | 87.2 [84.5, 89.8] | 33.0 | 0 of 256 | 1.16% | +0.76 | 0.029, 0.032 | 2.31 |
| Floor projection of the ungated update, uniform | 62.0 [59.9, 64.0] | 21.6 | 0 of 256 | 1.16% | +0.20 | 0.015, 0.017 | 2.12 |
| Mixing with the ungated update, allocated | 87.3 [84.7, 89.9] | 33.4 | 0 of 256 | 1.16% | +0.78 | 0.029, 0.032 | 2.19 |
| Mixing with the ungated update, uniform | 60.3 [58.3, 62.3] | 23.4 | 0 of 256 | 1.16% | +0.21 | 0.015, 0.017 | 2.12 |
| `rtt.guard` around fine-tuned (PCT) | 97.1 [93.4, 100.8] | 41.3 | 0 of 256 | 1.16% | +1.85 | 0.050, 0.050 | 2.04 |
| `rtt.guard` around fine-tuned | 99.1 [95.1, 103.1] | 35.0 | 0 of 256 | 1.16% | +1.23 | 0.050, 0.050 | 2.04 |
| `rtt.guard` around the ungated update | 87.3 [84.7, 90.0] | 33.3 | 0 of 256 | 1.16% | +0.78 | 0.029, 0.032 | 2.13 |
| **No guarantee** |  |  |  |  |  |  |  |
| Fine-tuned, positive-congruent (PCT) | 130.2 [124.8, 135.6] | 52.8 | 0 of 256 | 1.16% | +3.26 | 1.248, 1.379 | 1.02 |
| Fine-tuned on the same labels | 126.7 [121.5, 131.9] | 42.6 | 0 of 256 | 1.16% | +2.96 | 2.141, 2.294 | 1.02 |
| Ungated update | 87.3 [84.7, 90.0] | 33.3 | 0 of 256 | 1.16% | +0.78 | 0.029, 0.032 | 1.12 |
| **Diagnostic** |  |  |  |  |  |  |  |
| Output frontier of a cross-fitted posterior | 73.6 [71.8, 75.3] | 27.0 | 0 of 256 | 1.16% | +0.55 | 0.050, 0.050 |  |

## Populations

160 calls of 512 rows for each.

| Population | RTT | One-pass corrector, 2 hops | Trust region over the same candidates | Output frontier of a cross-fitted posterior |
| --- | ---: | ---: | ---: | ---: |
| Clean | 88.6 [86.2, 91.0], 0 worse | 99.0 [96.5, 101.5], 0 worse | 1.3 [1.3, 1.3], 0 worse | 73.5 [71.1, 75.8], 0 worse |
| Shifted degrees | 121.3 [119.7, 122.8], 0 worse | 137.1 [135.3, 138.9], 0 worse | 2.0 [2.0, 2.0], 0 worse | 75.7 [74.7, 76.7], 0 worse |
| Stale cache | 75.8 [73.4, 78.2], 0 worse | 83.0 [80.3, 85.8], 0 worse | 1.2 [1.1, 1.2], 0 worse | 67.5 [65.1, 70.0], 0 worse |
| Noisy features | 83.1 [80.2, 86.0], 0 worse | 94.1 [90.9, 97.3], 0 worse | 1.2 [1.2, 1.2], 0 worse | 79.1 [76.2, 81.9], 0 worse |
| Missing edges | 90.9 [88.3, 93.5], 0 worse | 102.3 [99.5, 105.1], 0 worse | 1.4 [1.4, 1.4], 0 worse | 76.1 [73.8, 78.5], 0 worse |
| Severe stress | 89.8 [87.4, 92.2], 0 worse | 99.7 [97.2, 102.2], 0 worse | 1.3 [1.3, 1.3], 0 worse | 74.3 [72.0, 76.5], 0 worse |

## Calls of other sizes

A second audit with 400 fresh calls of every size: gain and share of calls that get worse. No policy was recalibrated for the smaller calls.

| Policy | 64 rows | 128 rows | 256 rows | 512 rows |
| --- | ---: | ---: | ---: | ---: |
| RTT | 1.0 [0.1, 1.9], 0.0% | 8.3 [6.3, 10.2], 0.0% | 56.9 [54.2, 59.6], 0.0% | 92.7 [90.6, 94.8], 0.0% |
| RTT with budget 0.002 | 0.3 [0.1, 0.5], 0.0% | 2.2 [1.7, 2.7], 0.0% | 9.4 [9.0, 9.8], 0.0% | 14.2 [13.8, 14.6], 0.0% |
| One-pass corrector, 2 hops | 105.8 [99.6, 112.0], 1.8% | 98.1 [93.7, 102.5], 0.2% | 100.6 [97.5, 103.7], 0.0% | 103.7 [101.4, 106.1], 0.0% |
| The same with budget 0.02 | 80.1 [75.0, 85.2], 3.2% | 75.0 [71.4, 78.6], 0.2% | 76.4 [73.9, 79.0], 0.0% | 78.7 [76.9, 80.6], 0.0% |
| The same with budget 0.01 | 64.2 [59.9, 68.6], 5.0% | 61.1 [58.0, 64.2], 0.5% | 62.0 [59.8, 64.2], 0.0% | 63.8 [62.2, 65.3], 0.0% |
| The same with budget 0.002 | 37.2 [34.4, 40.0], 4.8% | 36.4 [34.3, 38.4], 0.5% | 36.8 [35.3, 38.3], 0.0% | 37.8 [36.8, 38.9], 0.0% |
| `rtt.guard` around fine-tuned (PCT) | 98.1 [93.1, 103.2], 0.0% | 93.0 [89.1, 96.8], 0.0% | 98.0 [94.7, 101.3], 0.0% | 100.0 [97.2, 102.8], 0.0% |
| `rtt.guard` around fine-tuned | 101.6 [95.8, 107.4], 1.0% | 97.0 [92.7, 101.4], 0.2% | 100.9 [97.3, 104.5], 0.0% | 103.3 [100.4, 106.2], 0.0% |
| `rtt.guard` around the ungated update | 91.8 [86.5, 97.2], 1.2% | 85.3 [81.5, 89.1], 0.0% | 87.8 [85.2, 90.4], 0.0% | 90.7 [88.7, 92.7], 0.0% |
| Fine-tuned, positive-congruent (PCT) | 131.8 [124.3, 139.2], 1.2% | 126.0 [120.3, 131.6], 0.0% | 132.0 [127.4, 136.7], 0.0% | 134.0 [129.9, 138.1], 0.0% |
| Fine-tuned on the same labels | 129.2 [120.4, 137.9], 4.5% | 123.0 [116.4, 129.5], 1.2% | 127.7 [122.8, 132.6], 0.0% | 132.0 [128.1, 135.9], 0.0% |
| Ungated update | 91.8 [86.5, 97.2], 1.2% | 85.3 [81.5, 89.1], 0.0% | 87.8 [85.2, 90.4], 0.0% | 90.7 [88.7, 92.7], 0.0% |
| Calls that RTT leaves unchanged | 391 | 313 | 11 | 0 |

## A bolder gate

RTT with fractions of its calibrated radius, on other fresh calls. Budgets and checker are the same. The budget spent is the median loss increase that the worst labels could cause.

| Policy | 512 rows: gain | 512 rows: calls that get worse | 512 rows: budget spent | 64 rows: gain | 64 rows: calls that get worse | 64 rows: budget spent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTT, calibrated radius | 91.3 [88.4, 94.2] | 0 of 200 | 0.038 | 1.6 [0.0, 3.2] | 0 of 200 | 0.000 |
| RTT, 0.5 of the radius | 96.9 [93.9, 99.9] | 0 of 200 | 0.042 | 60.0 [52.4, 67.6] | 4 of 200 | 0.019 |
| RTT, 0.25 of the radius | 98.4 [95.3, 101.5] | 0 of 200 | 0.043 | 91.3 [83.8, 98.8] | 4 of 200 | 0.039 |
| One-pass corrector, 2 hops | 101.9 [98.4, 105.3] | 0 of 200 | 0.050 | 101.8 [93.1, 110.4] | 5 of 200 | 0.050 |

## Release rule

Upper bounds at 95% for the rates, a lower bound for the mean gain. A rate passes below 2%, the gain above 3.

| Statement | Events | Bound | Holds |
| --- | ---: | ---: | --- |
| mixture event d > zeta | 0 of 256 | 1.16% | yes |
| call-accuracy drop > 1 point | 0 of 256 | 1.16% | yes |
| negative flips on > 2% of the call | 0 of 256 | 1.16% | yes |
| component: clean | 0 of 160 | 1.85% | yes |
| component: degree | 0 of 160 | 1.85% | yes |
| component: cache | 0 of 160 | 1.85% | yes |
| component: noise | 0 of 160 | 1.85% | yes |
| component: dropout | 0 of 160 | 1.85% | yes |
| component: stress (separate) | 0 of 160 | 1.85% | yes |
| certified mean (betting LB) |  | 86.2 | yes |
