# Tables

Written by [`run.py`](../../experiments/language_model/run.py) from the records in this folder. 3 training runs, 10,240 held-out tokens of every kind of text in each. The perplexity of several runs is the exponential of the mean loss. The guard and the average have a budget of 0.1 nats for every token, so the perplexity of any text can rise by at most 10.5%.

## The update: fine-tuned on titles of papers

| Held-out text | Perplexity today | Update | Guarded | Average | Update | Guarded | Average | Worst token: update | Guarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wikipedia | 208 | 797 | 213 | 208 | +283.9% | +2.7% | +0.1% | 10.61 | 0.10 |
| Books | 168 | 613 | 175 | 170 | +264.6% | +4.4% | +1.2% | 10.68 | 0.10 |
| **Titles of papers** | 851 | 102 | 234 | 292 | -88.0% | -72.5% | -65.7% | 10.64 | 0.10 |
| Film reviews | 598 | 1,112 | 586 | 567 | +85.8% | -2.1% | -5.2% | 11.40 | 0.10 |
| Speeches | 279 | 837 | 282 | 275 | +200.4% | +1.3% | -1.4% | 11.05 | 0.10 |

## The update: fine-tuned on film reviews

| Held-out text | Perplexity today | Update | Guarded | Average | Update | Guarded | Average | Worst token: update | Guarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wikipedia | 208 | 696 | 216 | 209 | +235.3% | +3.8% | +0.8% | 10.86 | 0.10 |
| Books | 168 | 507 | 174 | 168 | +201.5% | +3.6% | +0.2% | 12.10 | 0.10 |
| Titles of papers | 851 | 2,095 | 856 | 832 | +146.1% | +0.6% | -2.3% | 10.02 | 0.10 |
| **Film reviews** | 598 | 134 | 233 | 276 | -77.6% | -61.0% | -53.9% | 12.59 | 0.10 |
| Speeches | 279 | 702 | 281 | 274 | +151.8% | +0.7% | -1.9% | 11.37 | 0.10 |

## The update: fine-tuned on speeches

| Held-out text | Perplexity today | Update | Guarded | Average | Update | Guarded | Average | Worst token: update | Guarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wikipedia | 208 | 351 | 209 | 205 | +69.1% | +0.9% | -1.4% | 9.25 | 0.10 |
| Books | 168 | 265 | 170 | 166 | +57.7% | +1.3% | -0.9% | 8.17 | 0.10 |
| Titles of papers | 851 | 1,127 | 819 | 817 | +32.4% | -3.8% | -4.0% | 9.42 | 0.10 |
| Film reviews | 598 | 684 | 557 | 566 | +14.3% | -7.0% | -5.4% | 8.83 | 0.10 |
| **Speeches** | 279 | 135 | 181 | 210 | -51.4% | -35.2% | -24.5% | 9.28 | 0.10 |

## The update: weights rounded to 3 bits

| Held-out text | Perplexity today | Update | Guarded | Average | Update | Guarded | Average | Worst token: update | Guarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Wikipedia | 208 | 483 | 217 | 210 | +132.5% | +4.5% | +1.3% | 11.03 | 0.10 |
| Books | 168 | 365 | 175 | 169 | +117.3% | +4.0% | +0.8% | 11.04 | 0.10 |
| Titles of papers | 851 | 1,796 | 877 | 853 | +111.0% | +3.1% | +0.2% | 12.42 | 0.10 |
| Film reviews | 598 | 1,313 | 619 | 602 | +119.4% | +3.4% | +0.7% | 10.07 | 0.10 |
| Speeches | 279 | 625 | 289 | 281 | +124.3% | +3.6% | +0.7% | 9.93 | 0.10 |

*Worst token* is the largest loss increase in nats that any token could cause at any place, whatever comes next in the text.

## The budget

Share of the update's gain in log-loss that is kept on the new kind of text, and the largest rise of the perplexity on the four others.

| Budget, nats per token | Limit for any text | Titles of papers: guard | Titles of papers: average | Film reviews: guard | Film reviews: average | Speeches: guard | Speeches: average | Largest rise elsewhere, guard |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | +2.0% | 39% | 28% | 40% | 28% | 32% | 15% | +0.5% |
| 0.05 | +5.1% | 51% | 40% | 53% | 41% | 47% | 26% | +1.8% |
| 0.1 | +10.5% | 61% | 50% | 63% | 52% | 60% | 39% | +4.4% |
| 0.2 | +22.1% | 72% | 63% | 73% | 64% | 75% | 55% | +10.2% |
| 0.5 | +64.9% | 86% | 80% | 86% | 81% | 92% | 79% | +30.4% |

## The training runs

Change of the perplexity in every run, for the update and behind the guard at 0.1.

| Update | Held-out text | Run 1: update | Run 1: guarded | Run 2: update | Run 2: guarded | Run 3: update | Run 3: guarded |
|---|---|---:|---:|---:|---:|---:|---:|
| fine-tuned on titles of papers | Wikipedia | +299.7% | +2.7% | +281.9% | +2.7% | +270.6% | +2.8% |
| fine-tuned on titles of papers | Books | +272.0% | +4.1% | +284.2% | +4.2% | +239.0% | +4.8% |
| fine-tuned on titles of papers | Titles of papers | -89.8% | -75.0% | -87.2% | -71.0% | -86.9% | -71.3% |
| fine-tuned on titles of papers | Film reviews | +110.6% | -1.5% | +71.1% | -3.4% | +77.9% | -1.6% |
| fine-tuned on titles of papers | Speeches | +229.5% | +0.9% | +184.0% | +1.1% | +189.7% | +1.8% |
| fine-tuned on film reviews | Wikipedia | +200.9% | +3.2% | +258.4% | +4.3% | +249.7% | +4.0% |
| fine-tuned on film reviews | Books | +190.9% | +2.7% | +211.0% | +3.9% | +202.9% | +4.1% |
| fine-tuned on film reviews | Titles of papers | +123.0% | +0.6% | +162.4% | +2.2% | +154.8% | -1.0% |
| fine-tuned on film reviews | Film reviews | -76.5% | -59.2% | -77.5% | -61.3% | -78.9% | -62.5% |
| fine-tuned on film reviews | Speeches | +147.9% | +0.5% | +158.1% | +1.4% | +149.6% | +0.2% |
| fine-tuned on speeches | Wikipedia | +63.3% | +0.7% | +69.5% | +0.8% | +74.7% | +1.0% |
| fine-tuned on speeches | Books | +50.9% | +1.1% | +59.3% | +1.5% | +63.3% | +1.5% |
| fine-tuned on speeches | Titles of papers | +22.1% | -5.2% | +38.0% | -3.2% | +37.7% | -3.0% |
| fine-tuned on speeches | Film reviews | +18.5% | -5.4% | +13.5% | -6.7% | +11.1% | -8.8% |
| fine-tuned on speeches | Speeches | -52.9% | -36.1% | -50.5% | -34.4% | -50.9% | -35.2% |
| weights rounded to 3 bits | Wikipedia | +115.5% | +4.3% | +134.2% | +4.7% | +149.3% | +4.5% |
| weights rounded to 3 bits | Books | +111.4% | +4.2% | +113.6% | +4.1% | +127.3% | +3.6% |
| weights rounded to 3 bits | Titles of papers | +101.1% | +2.9% | +102.5% | +2.8% | +130.6% | +3.5% |
| weights rounded to 3 bits | Film reviews | +91.3% | +1.1% | +136.4% | +4.7% | +133.5% | +4.5% |
| weights rounded to 3 bits | Speeches | +108.8% | +4.1% | +126.8% | +3.2% | +138.4% | +3.3% |
