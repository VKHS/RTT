# A language model that learns something new

Fine-tuning teaches a language model one kind of text and makes it forget others. The next token is a class like any other, so [`rtt.guard`](../../src/rtt/guard.py) can put a floor under every one of them: with a budget of 0.1 nats per token, the perplexity of **any** text rises by at most 10.5%, whatever the update did. This study asks what is left of the update under that promise.

## The models

Today's model is a transformer with 2.5 million weights and a vocabulary of 6,000 tokens. It is trained here, from scratch, on Wikipedia articles and books. Nobody would deploy a model of this size, but it runs on a laptop, and neither the guard nor its guarantee knows how large a model is.

| Update | What happened |
|---|---|
| fine-tuned on titles of papers | 200 more steps on titles from 2018 on arXiv |
| fine-tuned on film reviews | 200 more steps on reviews |
| fine-tuned on speeches | 200 more steps on State of the Union addresses |
| weights rounded to 3 bits | a broken copy: every weight matrix has 8 different values left |

## The texts

| Text | Used for | Held out | Source |
|---|---|---|---|
| Wikipedia | today's model | test part | [WikiText-2](https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2), without the sentences in which rare words were replaced |
| Books | today's model | *Persuasion* and *The Man Who Was Thursday* | [Project Gutenberg selection](https://github.com/nltk/nltk_data) of NLTK, without the Bible |
| Titles of papers | an update | 2019 | [arXiv metadata](https://github.com/mattbierbaum/arxiv-public-datasets/releases/tag/v0.2.0) |
| Film reviews | an update | the last 100 of each class | [Sentiment Polarity Dataset 2.0](http://www.cs.cornell.edu/people/pabo/movie-review-data/) in NLTK |
| Speeches | an update | the last 12, 1996 to 2006 | State of the Union addresses in NLTK |

Every updated model is measured on all five held-out texts, 10,240 tokens of each. One token is one call: the guard sees the two predictions and not the token that follows.

## Fixed before the held-out texts were used

The recipe comes from a trial with one training run, measured on pieces of the training parts. There, with 0.1 nats per token, the guard kept 61% of the gain in log-loss on titles, 62% on film reviews and 58% on speeches; the average of the two models with the same floor kept 52%, 52% and 38%. The perplexity on Wikipedia was 153 today, 643, 500 and 259 after the three updates, and 160, 159 and 153 behind the guard.

The code, [`study.json`](study.json) and these questions were [committed](https://github.com/VKHS/RTT/commit/8f276c599a9847a922480c762849b9601bbd70a6) before any model of this study was trained:

1. Does every token keep its floor, on every text and for every update?
2. Which share of the gain in log-loss on the new kind of text does the guard keep?
3. How does the perplexity of the four other kinds change, with the guard and without?
4. Does the guard keep more than an average of the two models with the same floor?
5. What does the broken copy cost, with the guard and without?
6. How do these answers change with the budget, from 0.02 to 0.5 nats per token?

Three training runs start from different random weights and see the texts in different orders. The held-out tokens are the same in all of them. The answers are in [results/language_model](../../results/language_model/).

## Run it

```bash
pip install -e '.[language]'
python experiments/language_model/run.py --download --updates speeches --seeds 1    # one training run and one update
python experiments/language_model/run.py --download --workers 2                     # all of it
```

The first call downloads 250 MB, nearly all of it for the titles. The records and tables are written to `outputs/language_model/results`.
