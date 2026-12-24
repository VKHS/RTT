# A language model that learns something new, measured

Copies of a small language model learn one new kind of text each, and one more copy gets broken. [The study](../../experiments/language_model/) describes the models, the texts and the questions; the figure is on the [front page](../../README.md#a-language-model-that-learns-something-new), and [TABLES.md](TABLES.md) has every text, budget and training run. Numbers are for a budget of 0.1 nats per token and the mean over three training runs, unless stated.

## Answers to the questions that were fixed in advance

1. **Every token keeps its floor.** The largest loss increase that any token could cause, at any of the 51,200 held-out places and for every update, is 0.100 nats behind the guard. Without it, it is 12.6.
2. **The guard keeps 61% of the gain on titles, 63% on film reviews and 60% on speeches,** in log-loss. The perplexity falls from 851 to 234, from 598 to 233 and from 279 to 181. The updates alone reach 102, 134 and 135.
3. **The other four kinds of text change by -7.0% to +4.4% behind the guard and by +14% to +284% without it.** Those are means; the largest rise behind the guard in a single run is +4.8%. In 3 of the 12 cases the text gets easier behind the guard, which then takes over what the update has learned about language in general.
4. **An average of the two models with the same floor keeps less:** 50%, 52% and 39%. On the other texts it is slightly better than the guard, with changes of -5.4% to +1.2%.
5. **The broken copy raises the perplexity by 111% to 133%.** Behind the guard the change is +3.1% to +4.5%.
6. **The budget trades one for the other.** From 0.02 to 0.5 nats per token the guard keeps 37% to 88% of the gain. At 0.5, where any text could get 65% harder, the other texts get harder by up to 30%.

## Read these numbers with care

- **It is a small model,** with 2.5 million weights and 1,500 training steps. A large model starts from a much lower perplexity, so its gains and losses can look different. The floor holds for any size; how much of a gain it keeps has to be measured anew.
- **The perplexity is per token** of a vocabulary of 6,000 that was learned from Wikipedia and books. It cuts a word of a title into 2.6 tokens on average, and a word of the other texts into about 1.5.
- **Both models run for every token.** The guard itself takes 2 ms for one token of this vocabulary on a CPU core, and 10 ms with the 50,257 tokens of GPT-2.
- **Sampling tricks come after the guarantee.** Top-k, top-p or a temperature change the guarded probabilities, and the floor with them.

## How it was run

| | |
|---|---|
| Code and settings | commit [`8f276c5`](https://github.com/VKHS/RTT/commit/8f276c599a9847a922480c762849b9601bbd70a6), [`study.json`](study.json), seeds 1, 2 and 3 |
| Machine | two CPU cores, 16 GB, no GPU |
| Time | about 35 to 45 minutes for a training run with all four updates, beside other jobs |

The commit was made before a model of this study was trained.

## Files

| File | Content |
|---|---|
| [`TABLES.md`](TABLES.md) | Perplexities of all texts and updates, the sweep over the budgets, and every training run |
| `blocks.csv.gz` | One row for every seed, update, text and block of 128 tokens: mean loss per token of today's model (`today`), of the update (`new`), behind the guard and of the average for every budget, and the largest loss increase that a token could cause (`worst_token_new`, `worst_token_guard`) |
| [`study.json`](study.json), [`environment.json`](environment.json) | Settings and software versions |
