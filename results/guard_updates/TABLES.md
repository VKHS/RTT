# Tables

Written by [`run.py`](../../experiments/guard_updates/run.py) from the records in this folder. Mean over 5 seeds. Budgets of the guard and of the average: 0.05 nats per call of 256 items and 0.5 per item.

## Digits

Today's model: accuracy 92.3%, log-loss 0.380. *Lost answers* are items that today's model gets right and the served one wrong. The largest loss is that of a single item against today's model, and the last two columns say by how much the worst labels could raise the loss of a call.

| Update | Accuracy: update | Guarded | Average | Log-loss: update | Guarded | Average | Lost answers: update | Guarded | Largest loss: update | Guarded | Worst labels: update | Guarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| four times the training data | 96.5% | 95.6% | 92.8% | 0.188 | 0.324 | 0.364 | 0.6% | 0.3% | 3.62 | 0.50 | 3.025 | 0.050 |
| a stronger kind of model | 97.1% | 94.1% | 92.8% | 0.359 | 0.391 | 0.374 | 1.1% | 0.0% | 1.59 | 0.50 | unlimited | 0.050 |
| pruned to a twentieth of its weights | 57.0% | 92.3% | 92.6% | 1.351 | 0.426 | 0.410 | 38.9% | 0.0% | 4.32 | 0.21 | 1.465 | 0.050 |
| fine-tuned on a fifth of the classes | 39.4% | 92.3% | 92.4% | 2.720 | 0.425 | 0.403 | 55.0% | 0.0% | 13.77 | 0.17 | 8.070 | 0.050 |
| a tenth of the classes lost in training | 87.4% | 93.3% | 92.7% | 0.611 | 0.393 | 0.371 | 9.3% | 1.2% | 9.07 | 0.50 | 3.741 | 0.050 |
| a fifth of the classes swapped | 77.7% | 92.3% | 92.8% | 1.302 | 0.423 | 0.378 | 18.6% | 0.1% | 13.79 | 0.41 | 4.768 | 0.050 |

## Fashion-MNIST

Today's model: accuracy 82.6%, log-loss 0.555. *Lost answers* are items that today's model gets right and the served one wrong. The largest loss is that of a single item against today's model, and the last two columns say by how much the worst labels could raise the loss of a call.

| Update | Accuracy: update | Guarded | Average | Log-loss: update | Guarded | Average | Lost answers: update | Guarded | Largest loss: update | Guarded | Worst labels: update | Guarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| four times the training data | 84.2% | 83.6% | 82.8% | 0.472 | 0.474 | 0.524 | 2.8% | 0.6% | 13.81 | 0.50 | 6.391 | 0.050 |
| a stronger kind of model | 87.8% | 82.7% | 82.9% | 0.384 | 0.425 | 0.480 | 3.4% | 0.0% | 11.38 | 0.50 | unlimited | 0.050 |
| pruned to a twentieth of its weights | 42.5% | 82.6% | 82.6% | 1.713 | 0.541 | 0.526 | 44.3% | 0.0% | 13.82 | 0.14 | 2.262 | 0.050 |
| fine-tuned on a fifth of the classes | 21.2% | 82.6% | 82.7% | 10.034 | 0.582 | 0.567 | 64.5% | 0.0% | 13.82 | 0.10 | unlimited | 0.050 |
| a tenth of the classes lost in training | 76.7% | 82.7% | 82.7% | 1.285 | 0.522 | 0.527 | 10.6% | 0.1% | 13.82 | 0.50 | 6.362 | 0.050 |
| a fifth of the classes swapped | 67.7% | 82.6% | 82.8% | 2.415 | 0.562 | 0.538 | 18.7% | 0.0% | 13.82 | 0.50 | 14.616 | 0.050 |

## Banking77

Today's model: accuracy 80.1%, log-loss 1.143. *Lost answers* are items that today's model gets right and the served one wrong. The largest loss is that of a single item against today's model, and the last two columns say by how much the worst labels could raise the loss of a call.

| Update | Accuracy: update | Guarded | Average | Log-loss: update | Guarded | Average | Lost answers: update | Guarded | Largest loss: update | Guarded | Worst labels: update | Guarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| four times the training data | 89.4% | 86.4% | 81.9% | 0.548 | 0.959 | 1.075 | 1.5% | 0.5% | 3.67 | 0.45 | 2.634 | 0.050 |
| a stronger kind of model | 91.3% | 88.0% | 82.8% | 0.385 | 0.927 | 1.052 | 1.4% | 0.4% | 4.39 | 0.35 | 4.565 | 0.050 |
| pruned to a twentieth of its weights | 89.3% | 86.4% | 81.8% | 0.557 | 0.960 | 1.076 | 1.5% | 0.4% | 3.60 | 0.45 | 2.588 | 0.050 |
| fine-tuned on a fifth of the classes | 48.1% | 80.2% | 80.2% | 1.909 | 1.162 | 1.145 | 34.7% | 0.9% | 6.81 | 0.21 | 2.363 | 0.050 |
| a tenth of the classes lost in training | 81.7% | 84.9% | 81.6% | 1.177 | 1.013 | 1.090 | 8.6% | 0.6% | 12.50 | 0.50 | 5.998 | 0.050 |
| a fifth of the classes swapped | 72.9% | 81.0% | 81.5% | 1.830 | 1.127 | 1.100 | 16.4% | 1.5% | 13.79 | 0.37 | 4.650 | 0.050 |

## CLINC150

Today's model: accuracy 84.8%, log-loss 1.091. *Lost answers* are items that today's model gets right and the served one wrong. The largest loss is that of a single item against today's model, and the last two columns say by how much the worst labels could raise the loss of a call.

| Update | Accuracy: update | Guarded | Average | Log-loss: update | Guarded | Average | Lost answers: update | Guarded | Largest loss: update | Guarded | Worst labels: update | Guarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| four times the training data | 91.0% | 89.3% | 86.3% | 0.551 | 0.907 | 1.022 | 1.3% | 0.4% | 3.94 | 0.50 | 2.309 | 0.050 |
| a stronger kind of model | 92.5% | 90.5% | 87.0% | 0.391 | 0.864 | 0.999 | 1.2% | 0.4% | 3.76 | 0.41 | 3.716 | 0.050 |
| pruned to a twentieth of its weights | 91.0% | 89.2% | 86.3% | 0.553 | 0.907 | 1.023 | 1.3% | 0.4% | 3.94 | 0.50 | 2.296 | 0.050 |
| fine-tuned on a fifth of the classes | 64.0% | 84.6% | 85.1% | 1.543 | 1.096 | 1.084 | 23.2% | 1.5% | 6.03 | 0.26 | 2.215 | 0.050 |
| a tenth of the classes lost in training | 82.4% | 88.2% | 86.0% | 1.264 | 0.970 | 1.042 | 9.3% | 0.6% | 13.37 | 0.50 | 7.720 | 0.050 |
| a fifth of the classes swapped | 72.7% | 85.2% | 85.8% | 2.015 | 1.082 | 1.053 | 18.0% | 1.4% | 13.81 | 0.34 | 4.459 | 0.050 |

## The budgets

Change of the accuracy in points against today's model, for every pair of budgets (nats per call / nats per item).

| Data | Update | 0.01 / 0.1 | 0.02 / 0.2 | 0.05 / 0.5 | 0.1 / 1 | 0.2 / 2 | 0.5 / 5 | No guard |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Digits | four times the training data | +1.2 | +2.2 | +3.3 | +3.7 | +4.1 | +4.2 | +4.2 |
| Digits | a stronger kind of model | +0.0 | +0.1 | +1.7 | +3.5 | +4.5 | +4.7 | +4.7 |
| Digits | pruned to a twentieth of its weights | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | -6.8 | -35.4 |
| Digits | fine-tuned on a fifth of the classes | +0.0 | +0.0 | +0.0 | +0.0 | -1.4 | -30.9 | -52.9 |
| Digits | a tenth of the classes lost in training | +0.2 | +0.5 | +1.0 | -1.6 | -4.6 | -5.0 | -4.9 |
| Digits | a fifth of the classes swapped | +0.0 | +0.0 | -0.0 | -3.0 | -15.3 | -14.8 | -14.6 |
| Fashion-MNIST | four times the training data | +0.0 | +0.2 | +1.0 | +1.5 | +1.5 | +1.6 | +1.6 |
| Fashion-MNIST | a stronger kind of model | +0.0 | +0.0 | +0.1 | +2.0 | +4.9 | +5.2 | +5.2 |
| Fashion-MNIST | pruned to a twentieth of its weights | +0.0 | +0.0 | +0.0 | +0.0 | -0.0 | -18.8 | -40.1 |
| Fashion-MNIST | fine-tuned on a fifth of the classes | +0.0 | +0.0 | +0.0 | +0.0 | -0.0 | -20.2 | -61.4 |
| Fashion-MNIST | a tenth of the classes lost in training | +0.0 | +0.0 | +0.1 | -3.4 | -6.1 | -5.9 | -5.9 |
| Fashion-MNIST | a fifth of the classes swapped | +0.0 | +0.0 | +0.0 | -0.2 | -14.2 | -14.9 | -14.9 |
| Banking77 | four times the training data | +2.9 | +4.3 | +6.3 | +7.8 | +8.7 | +9.3 | +9.3 |
| Banking77 | a stronger kind of model | +3.5 | +5.4 | +7.9 | +9.6 | +10.8 | +11.3 | +11.3 |
| Banking77 | pruned to a twentieth of its weights | +2.8 | +4.3 | +6.3 | +7.8 | +8.7 | +9.2 | +9.2 |
| Banking77 | fine-tuned on a fifth of the classes | +0.1 | +0.2 | +0.1 | -1.7 | -7.4 | -21.3 | -32.0 |
| Banking77 | a tenth of the classes lost in training | +2.1 | +3.3 | +4.9 | +5.9 | +6.0 | +3.9 | +1.6 |
| Banking77 | a fifth of the classes swapped | +0.0 | +0.2 | +0.9 | -0.7 | -7.7 | -7.3 | -7.1 |
| CLINC150 | four times the training data | +2.4 | +3.3 | +4.5 | +5.2 | +5.7 | +6.1 | +6.2 |
| CLINC150 | a stronger kind of model | +3.1 | +4.2 | +5.7 | +6.7 | +7.5 | +7.7 | +7.7 |
| CLINC150 | pruned to a twentieth of its weights | +2.4 | +3.3 | +4.4 | +5.2 | +5.7 | +6.1 | +6.2 |
| CLINC150 | fine-tuned on a fifth of the classes | +0.4 | +0.3 | -0.2 | -1.7 | -5.7 | -14.9 | -20.8 |
| CLINC150 | a tenth of the classes lost in training | +1.7 | +2.4 | +3.4 | +3.7 | +3.6 | +1.5 | -2.3 |
| CLINC150 | a fifth of the classes swapped | +0.1 | +0.4 | +0.4 | -2.6 | -12.1 | -12.2 | -12.0 |

## The class that loses most

Fall of the recall, in points, of the class that is hurt most.

| Update | Digits: update | Digits: guarded | Fashion-MNIST: update | Fashion-MNIST: guarded | Banking77: update | Banking77: guarded | CLINC150: update | CLINC150: guarded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| four times the training data | 1 | 1 | -0 | -0 | 8 | 5 | 11 | 6 |
| a stronger kind of model | 3 | 0 | -1 | 0 | 4 | 5 | 9 | 5 |
| pruned to a twentieth of its weights | 97 | 0 | 90 | 0 | 8 | 4 | 11 | 6 |
| fine-tuned on a fifth of the classes | 92 | 0 | 94 | 0 | 80 | 8 | 89 | 17 |
| a tenth of the classes lost in training | 89 | 11 | 83 | 1 | 98 | 8 | 100 | 13 |
| a fifth of the classes swapped | 93 | 1 | 85 | 0 | 99 | 25 | 100 | 32 |
