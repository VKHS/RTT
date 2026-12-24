# Repository validation

Checks run on **2026-12-24** for version 1.1.0, from a fresh clone. The measured study is separate: see [results/arxiv_cs2019](../results/arxiv_cs2019/).

## Result

```text
370 passed
```

The pytest output is in [tests.txt](tests.txt) and the environment in [environment.json](environment.json): Python 3.13, PyTorch 2.16 on two CPU cores, no GPU. The remaining warnings concern the beta status of sparse CSR tensors in PyTorch and one overwritten array during a deprecated conversion; none is a failure. The public workflow runs the same suite and the examples for Python 3.11 and 3.13.

## Coverage

| Test group | Tests | What it establishes for the tested inputs |
|---|---:|---|
| Native engine: tube, contracts, prices, solver, gradients, statistics, launcher | 92 | Enclosures against sampled continuations, exact terminal prices, hull geometry, optimality of the solver, betting and binomial bounds, 50-digit checks, a complete small pipeline |
| Native engine: parts new in 1.1.0 | 66 | Reference arithmetic and small budgets, conic calibration score, frontier proposal, placement, training through the gate, equal seeds in two processes, the guard as an audited policy |
| Output-space guard and frontier | 30 | Budgets for adversarial updates in three number types, vocabularies, half precision, fail-closed behaviour, a fair monitor, optimal allocation |
| Reference architectures, Tent proposal, shared engine | 66 | Actual model continuations, molecular masking, ReLU kinks, zero steps and forced fallback |
| Dataset adapters, protocols and pipelines | 62 | Source formats, chronology, disjoint label roles, all eleven profiles from training to report on generated fixtures |
| Frozen experiments and cluster launchers | 18 | Shards, refusal to resample, artifact hashes, mocked Slurm jobs |
| Documentation, results and paper checks | 36 | Snippets of the README run, links resolve, every number of the measured section follows from the call records, 145 numbers of the paper |

The adapters are tested on local files in the source formats. ogbn-arxiv, the other OGB datasets, Folktables and ImageNet were not downloaded.

## Package

[packaging_checks.json](packaging_checks.json) and [repository_checks.json](repository_checks.json) record the isolated build of a wheel and a source distribution, their contents, 18 complete configurations and the syntax of all Python and shell files. The installed wheel lists the eleven profiles and imports `rtt.guard` and the native engine outside the checkout.

## What has not been run

- Any of the ten profiles of the paper on its real benchmark, and therefore any table of the paper.
- Anything on a GPU: memory, accelerator time, CUDA kernels.
- The cluster launchers on a real queue.
- Directed rounding. The checker works in float64 with a-priori margins; this is not a formal proof.

## Run the checks again

```bash
python scripts/check_repository.py
python -m pytest -q tests
python -m build --no-isolation
python scripts/check_repository.py --archives dist
```
