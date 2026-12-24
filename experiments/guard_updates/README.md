# Good updates and broken ones

What does [`rtt.guard`](../../src/rtt/guard.py) keep of an update that helps, and what does it stop when an update went wrong? This study puts it around six kinds of updates on four public data sets, and shows how the answer depends on the budgets.

Today's model is a logistic regression that was trained on a quarter of the labelled data. The six updates are models that somebody might ship next:

| Update | What happened |
|---|---|
| four times the training data | the same recipe, trained on all of it |
| a stronger kind of model | a random forest for images; character n-grams beside the words for texts |
| pruned to a twentieth of its weights | the first update, with 95% of its weights set to zero to save memory |
| fine-tuned on a fifth of the classes | today's model, trained further on new data that covers a fifth of the classes |
| a tenth of the classes lost in training | the first update, but a filter left only one example of each of these classes |
| a fifth of the classes swapped | the first update, with the label numbers of some pairs of classes exchanged |

| Data | Classes | Training items | Test items | Source |
|---|---:|---:|---:|---|
| Digits | 10 | 900 | 897 | ships with scikit-learn |
| Fashion-MNIST | 10 | 60,000 | 10,000 | [Zalando](https://github.com/zalandoresearch/fashion-mnist) |
| Banking77, questions of bank customers | 77 | 10,003 | 3,080 | [PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets) |
| CLINC150, requests to an assistant | 150 | 15,000 | 4,500 | [Clinc](https://github.com/clinc/oos-eval) |

The guard sees the two predictions of a call of 256 items and no labels. The budgets are those of the front page, 0.05 nats per call and 0.5 per item; the sweep runs from 0.01 / 0.1 to 0.5 / 5.

## Fixed before the test sets were opened

The recipes were chosen on held-out parts of the training data (`--development`). There, with one to three seeds, the guard kept between 70% and 77% of the accuracy that a good update gains on the two text sets, and between 4% and 71% on the two image sets. The broken updates cost it at most 0.3 points of accuracy.

The code, [`study.json`](study.json) and these questions were [committed](https://github.com/VKHS/RTT/commit/6e499d371bf60f2bf9cecffcd265aee842a8b305) before the official test parts were used:

1. Does every guarded call keep both budgets, for good and for broken updates?
2. How much of the accuracy and of the log-loss that a good update gains does the guard keep?
3. How much accuracy does a broken update cost with the guard, and how much without?
4. Does the guard keep more than an average of the two models that gives the same guarantee?
5. How do these answers change with the budgets?

An update counts as good for a data set when it raises the test accuracy in the mean over five seeds. The answers are in [results/guard_updates](../../results/guard_updates/).

## Run it

```bash
python experiments/guard_updates/run.py --datasets digits         # no download, under a minute
python experiments/guard_updates/run.py --download --workers 2    # all four, 35 MB, about an hour
```

The records and tables are written to `outputs/guard_updates/results`.
