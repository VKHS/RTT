# arXiv-Math-2019

The mathematics papers of the same public arXiv snapshot as [arXiv-CS-2019](../arxiv_cs2019/), and the second study of the native engine. It asks whether the recipe carries over to a field that played no part in its design, and whether it does so in every training run.

## The graph

| Property | Value |
|---|---|
| Papers | primary category `math.*`, submitted up to March 2019 |
| Reduction | alternate the 5-core and the removal of classes under 80 papers |
| Size | 19,760 papers, 109,617 citations, 25 classes |
| Features | title TF-IDF on 128 singular directions, fitted on titles up to 2016 |
| Label | primary category |

The builder is the one of arXiv-CS-2019 with `"archive": "math"`. Any other archive of arXiv works the same way.

## Who sees which labels

| Papers | Role |
|---|---|
| up to 2015 (14,975) | the frozen network |
| 2016 (1,735) | the update: proposal, heads, correctors and fine-tuned copies |
| 2017 (1,608) | temperature, calibration and selection, on disjoint parts |
| 2018 (1,352) | final audit (1,037), development (115), reserved for the per-node bound (200) |

The second row is what this study changes. In the first one the update learned from the papers that the frozen network had been trained on, where the network makes few mistakes, and its gain depended strongly on the training run. A deployed model meets new labelled papers after its training, and those are the ones an update should learn from: `"update_from_year": 2016`.

## Fixed before the audit

The recipe was developed on the computer-science graph only. There, on development papers and in two training runs, RTT gained 54.9 and 69.1 (10⁻³ nats per call), the one-pass corrector with the same budgets 52.8 and 66.6, and the guard around positive-congruent training 66.9 and 66.6; no call got worse. Of the mathematics graph only the number of papers per year and class was looked at, and training steps were timed on papers of 2016.

[`native_config.json`](native_config.json), the code and the questions below were [committed](https://github.com/VKHS/RTT/commit/745ca1ede11d76f07c9063d43147dcbf7ac995c5) before any mathematics model was trained:

1. Does RTT gain in each of three training runs?
2. Do at most 2% of the calls get worse, at 95% confidence, in the mixture and in each of its components?
3. Does RTT gain more than the one-pass corrector with the same budgets, on the same calls?
4. Is the guard around a fine-tuned copy better than both, and by how much?
5. Does every served call stay inside its certificate?

Each training run divides the papers of 2017 and 2018 anew, trains every part from scratch and audits 256 calls of 512 papers. The first run also audits 160 calls of every component. The other two use [`replicate_config.json`](replicate_config.json) to save time: 8 calls of every component, no further correctors beside the matched one, one fine-tuned copy instead of two, and no cross-fitted posterior. This shortening was decided while the first run was still training, before any selection or audit call.

Two questions were added later. The first one after the main audit of the first run had been read, with the script, the policies and the 400 calls per size of the [same audit on arXiv-CS-2019](../arxiv_cs2019/):

6. How do gain and harm change in smaller calls of 64, 128 and 256 papers?

The second one after two runs had been read, in which RTT left a quarter of its budget unused and gained about a tenth less than the corrector:

7. Is this the price of the calibrated radius? RTT runs with the calibrated radius, with half and with a quarter of it, beside the corrector, on 200 fresh calls of 512 and of 64 papers in each run (`audit_call_size.py --radius 1 0.5 0.25`, [committed](https://github.com/VKHS/RTT/commit/f36376d8d86d836cf866c2125d0b5a00ffb5ec01) before these calls). The budgets and the checker stay the same. On development papers of arXiv-CS-2019, in 100 calls of each size, RTT gained 53.9, 54.0 and 53.9 with 512 papers and 24.0, 52.3 and 54.4 with 64; the corrector gained 52.3 and 53.0. With 64 papers 0, 3 and 3 calls got worse, and 3 with the corrector.

The answers are in [results/arxiv_math2019](../../results/arxiv_math2019/).

## Run it

```bash
bash experiments/arxiv_math2019/run_native.sh outputs/math2019
```

The script downloads the data (260 MB) and chains the three training runs. Follow them with `tail -f outputs/math2019/seed*/logs/*.out`. The results end up in `outputs/math2019/seed*/outputs/minimal.zip` and `full.zip`.
