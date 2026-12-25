# Repository validation

Checks run on **2026-12-24** for version 1.3.0, from a fresh clone. The measured studies are separate: see [results](../results/).

## Result

```text
453 passed, 1 skipped
```

The pytest output is in [tests.txt](tests.txt) and the environment in [environment.json](environment.json): Python 3.13, PyTorch 2.16 on two CPU cores, no GPU. The skipped test needs an Apple GPU. The remaining warnings concern the beta status of sparse CSR tensors in PyTorch and one overwritten array during a deprecated conversion; none is a failure. The public workflow runs the same suite and the examples for Python 3.11 and 3.13. A second one runs the tests of the guard on Windows and macOS.

## Coverage

| Test group | Tests | What it establishes for the tested inputs |
|---|---:|---|
| Native engine: tube, contracts, prices, solver, gradients, statistics, launcher | 93 | Enclosures against sampled continuations, exact terminal prices, hull geometry, optimality of the solver, betting and binomial bounds, 50-digit checks, a complete small pipeline |
| Native engine: calibration, proposals and data roles | 69 | Reference arithmetic and small budgets, conic calibration score, frontier proposal, placement, training through the gate, equal seeds in two processes, the guard as an audited policy, updates from papers that the network has not seen |
| Output-space guard and frontier | 47 | Budgets for adversarial updates in three number types, vocabularies, half precision, fail-closed behaviour, a fair monitor, optimal allocation; the floor of every token inside `generate` of Hugging Face transformers; the studies of updates and of the language model on small data |
| Reference architectures, Tent proposal, shared engine | 87 | Actual model continuations, molecular masking, ReLU kinks, zero steps and forced fallback, slopes and variances against direct computation, the study over six architectures on fixtures |
| Dataset adapters, protocols and pipelines | 69 | Source formats, chronology, disjoint label roles, all eleven profiles from training to report on generated fixtures |
| Frozen experiments and cluster launchers | 21 | Shards, refusal to resample, artifact hashes, mocked Slurm jobs |
| Documentation, results and paper checks | 68 | Snippets of the README run, links resolve, the licenses are complete and every source file and figure names its author, every number of the measured sections follows from the records, 145 numbers of the paper |

The adapters are tested on local files in the source formats. ogbn-arxiv, the other OGB datasets, Folktables and ImageNet were not downloaded.

## Package

[packaging_checks.json](packaging_checks.json) and [repository_checks.json](repository_checks.json) record the isolated build of a wheel and a source distribution, their contents, 18 complete configurations and the syntax of all Python and shell files. The installed wheel lists the eleven profiles and imports `rtt.guard` and the native engine outside the checkout.

## What has not been run

- Any of the ten profiles of the paper on its real benchmark, and therefore any table of the paper.
- Anything on a GPU: memory, accelerator time, CUDA kernels.
- `guard.NextToken` with a published language model. The tests use two small ones with random weights, the study one with 2.5 million.
- The cluster launchers on a real queue.
- Directed rounding. The checker works in float64 with a-priori margins; this is not a formal proof.

## Run the checks again

```bash
python scripts/check_repository.py
python -m pytest -q tests
python -m build --no-isolation
python scripts/check_repository.py --archives dist
```
