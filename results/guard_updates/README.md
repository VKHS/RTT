# Good updates and broken ones, measured

`rtt.guard` around six kinds of updates of a classifier, on the official test parts of four public data sets, five seeds each. The updates, the data and the questions are described [with the experiment](../../experiments/guard_updates/), and the figure is on the [front page](../../README.md#good-updates-and-broken-ones). All tables are in [TABLES.md](TABLES.md).

## Answers to the questions that were fixed in advance

1. **Every guarded call keeps both budgets:** 12,780 calls, six pairs of budgets, good and broken updates alike.
2. **The guard keeps 69% of the accuracy that good updates gain,** and 38% of their fall in log-loss, at 0.05 nats per call and 0.5 per item. Eleven of the 24 pairs of data and update count as good. For the two text sets it keeps 68% to 74% of the accuracy of the three healthy updates. For the images it ranges from 77% for the digits with more training data to 2% for the random forest on Fashion-MNIST.
3. **A broken update costs 0.2 points of accuracy at most** in the mean over five seeds, and 0.5 in the worst single run. Without the guard it costs 2 to 61 points.
4. **An average of the two models with the same guarantee keeps 21%.** In log-loss the guard is ahead of it in 50 of the 55 runs with a good update. For 11 of the 13 broken updates the average loses slightly less, by 0.01 to 0.04 nats: it spreads the budget evenly, while the guard spends it where the update claims the most, and these claims are wrong.
5. **More budget lets more of both through.** With 0.1 and 1 the guard keeps 88%, and the worst broken update costs 3.4 points. With 0.2 and 2 it keeps everything, and the worst costs 15 points.

## How it was run

| | |
|---|---|
| Code and settings | commit [`6e499d3`](https://github.com/VKHS/RTT/commit/6e499d371bf60f2bf9cecffcd265aee842a8b305), made before the test parts were used; [`study.json`](study.json) |
| Machine | one CPU core, no GPU; [`environment.json`](environment.json) |
| Time | 68 minutes, half of them for training on Fashion-MNIST |

## Read these numbers with care

- **The guarantee is about the loss of items and calls, not about classes.** When a fifth of the classes is swapped, the guarded model still loses 32 points of recall on the worst class of CLINC150 in the mean. Without the guard it is 100.
- **Accuracy follows the loss only loosely.** The random forest on Fashion-MNIST brings 76% of its fall in log-loss through the guard and 2% of its accuracy, because today's model is confident and its first choice rarely changes under a small budget.
- **Broken updates still cost loss.** Up to 0.045 nats on average here, just below the 0.05 that were allowed.
- **The average has one weight for the whole call,** the largest that keeps both budgets. With a separate weight for every item, mixing and the projection of the guard came close to each other on [arXiv-CS-2019](../arxiv_cs2019/TABLES.md).
- **Today's model saw a quarter of the training data,** so a good update has much to add.
- An unguarded model can give the true class probability zero. Its loss is cut at 13.8 nats (probability 10⁻⁶).

## Files

| File | Content |
|---|---|
| [`TABLES.md`](TABLES.md) | Accuracy, log-loss, lost answers, worst cases and the sweep over the budgets, written by [`run.py`](../../experiments/guard_updates/run.py) |
| [`calls.csv.gz`](calls.csv.gz) | One line per call, update and policy (`today`, `update`, `average`, `guard_` and its call budget) |
| [`classes.csv`](classes.csv) | The largest fall of a class's recall for every data set, update and seed |
| [`study.json`](study.json), [`environment.json`](environment.json) | Settings and software versions |
