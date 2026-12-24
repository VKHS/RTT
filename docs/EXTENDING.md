# Extending RTT

Three common reasons to fork this repository, each with the smallest change that works.

## 1. Guard an update of your own model

Nothing to extend: pass both predictions to `guard.serve`.

```python
from rtt import guard

served = guard.serve(p_today, p_new, call_budget=0.05, row_budget=0.5)
```

`p_today` and `p_new` are `[rows, classes]` probabilities, NumPy arrays or PyTorch tensors on any device. Set `logits=True` for logits. A new checkpoint, a fine-tuned or quantised copy, a distilled student, test-time adaptation and an ensemble are all the same to the guard.

Choosing the two numbers:

| Budget | Meaning | Starting point |
|---|---|---|
| `row_budget = h` | no class of any row falls below `exp(-h)` times today's probability | 0.5 keeps 61%, 1.0 keeps 37% |
| `call_budget = H` | the mean loss of a call rises by at most `H` nats, for every possible labelling | the largest increase you would accept on your worst day |

In a [study of 24 updates](../results/guard_updates/) on images and texts, 0.05 per call and 0.5 per row kept 69% of the accuracy that good updates gain, and no broken update cost more than 0.2 points. With 0.1 and 1.0 it was 88%, and up to 3.4 points. A model that is already confident needs a larger budget before its answers change.

For a language model that writes, one token is one call, and there is one number to choose. `guard.NextToken(today, budget=h)` goes into `generate` of Hugging Face transformers, and the perplexity of any text is then at most `exp(h)` times what it is today. [`guard_a_language_model.py`](../examples/guard_a_language_model.py) measures two of your own models on your own text files.

Tune the budgets on development data, freeze them, and then measure fresh calls with `guard.audit`, which returns a bound on the regression rate and a lower bound on the mean gain.

## 2. Bring your own internal update

In the native engine an update is a *proposal*: any module that suggests two displacements per node at an open depth. RTT prices them, scales them and decides.

```python
import torch
from rtt.core import api as rtt


class PullToNeighbours(torch.nn.Module):
    """Two suggestions per node: towards the mean of its neighbours, and towards the mean two hops away."""

    def __init__(self, size: float = 0.1):
        super().__init__()
        self.size = torch.nn.Parameter(torch.tensor([size, size]))

    def prepare_call(self, ctx):                     # once per call; read-only access to the graph
        pass

    def candidates(self, state, depth, ctx):         # -> [2, nodes, width]
        one = ctx.op.mm(state)
        two = ctx.op.mm(one)
        return torch.stack([self.size[0] * (one - state), self.size[1] * (two - state)])
```

Put an instance in place of `proposal` in [`examples/in_network.py`](../examples/in_network.py). The certificate holds for any proposal, trained or not, helpful or not, so a bad idea costs you gain and never safety.

Useful to know:

- `state` is the state *after* the frozen layer at `depth`, and a displacement is added to it.
- Candidates are trimmed to norm 0.8 and combined with nonnegative weights that sum to at most one.
- `ctx.op.mm(x)` averages over a node and its neighbours, `ctx.scored` marks the rows of the call, and `ctx.q_idx` lists them. Labels are not available to a proposal.
- `rtt.train_native_proposal` trains any proposal whose parameters are reachable from `candidates`.

An update that comes from another full network (a retrained model, a LoRA copy, exported states) uses `StateProposal` instead, which maps its states into the frozen network.

## 3. Add a dataset or a frozen architecture

A dataset is a function that returns a `DatasetBundle`: arrays, labels and disjoint `train`, `valid` and `test` indices. [`arxiv_cs2019.py`](../src/rtt/datasets/arxiv_cs2019.py) is a complete example with a pinned download. Then:

1. Add its name to `DATASETS` in `src/rtt/datasets/__init__.py` and in `scripts/check_repository.py`.
2. Copy the closest folder under `experiments/`, and edit `config.json` and `README.md`.
3. Run `python scripts/check_repository.py` and `python -m pytest -q tests/test_dataset_pipelines.py`. The second trains and audits a small generated version of every profile.

For a new frozen architecture, implement its layers in `src/rtt/models.py`. The shared engine prices a step by running the remaining layers themselves, so it needs no new bound. The native engine is faster and needs an enclosure of the remaining layers; `docs/NATIVE_ARXIV_METHOD.md` describes what has to be proved for one.

## Share what you find

Results on new data are welcome whether RTT wins or loses: open a **Result on a new dataset, model or proposal** issue, or a pull request that adds your records under `results/`. [ROADMAP.md](ROADMAP.md) lists open work, with the small and self-contained items first.
