<h1 align="center">Reference-Tail Trust (RTT)</h1>

<p align="center"><b>Certified probability floors for learned updates inside a deployed network</b></p>

<p align="center">Abdolvahab Khalili Sadaghiani &nbsp;·&nbsp; Linköping University</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.34904"><img alt="arXiv 2609.34904" src="https://img.shields.io/badge/arXiv-2609.34904-b31b1b.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-3776ab.svg">
  <img alt="PyTorch 2" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg">
  <img alt="Ten dataset and shift profiles" src="https://img.shields.io/badge/profiles-10%20datasets%20%2F%20shifts-257de0.svg">
  <img alt="Slurm launchers" src="https://img.shields.io/badge/HPC-Slurm%20(Arrhenius)-6a4ce2.svg">
</p>

![RTT at a glance: a schematic call on the left, with learned steps admitted at open depths inside a tube and a checker that releases the adapted prediction or falls back to the incumbent; headline audit numbers on the right](docs/figures/fig00_hero.png)

Research code for [*Reference-Tail Trust: Certified Probability Floors for Learned Updates Inside a Deployed Network*](https://arxiv.org/abs/2609.34904). RTT learns internal proposals, evaluates them against the frozen incumbent's remaining computation, and admits updates subject to uncertainty and probability-floor budgets. A final check determines whether to serve the adapted prediction or return the incumbent for the whole call.

The repository contains separate experiment interfaces for all nine benchmark families in the supplied manuscript. GOOD-Arxiv degree and time shifts have distinct interfaces, giving **ten dataset/shift directories**. The manuscript's Appendices A–H were included in the supplied PDF. Source provenance is recorded in [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json).

**Contents.**
[How RTT works](#how-rtt-works) ·
[Guarantees](#guarantees-on-the-served-prediction) ·
[One call, step by step](#one-call-step-by-step) ·
[Why the prices compose](#why-the-prices-compose) ·
[Prices by depth](#prices-and-admissible-depths) ·
[Floors and the frontier](#probability-floors-and-the-output-frontier) ·
[Protocol](#from-fitting-to-the-final-audit) ·
[Reported results](#results-reported-in-the-paper) ·
[Repository map](#repository-map) ·
[Install and run](#install-and-run-a-local-execution-check) ·
[Figures](#regenerating-the-figures) ·
[Citation](#citation)

## How RTT works

A deployed network, the *incumbent*, stays frozen. At call time a learned proposal suggests changes to its internal states. RTT admits a change only when its worst-case effect on cross-entropy, computed through the incumbent's own remaining layers, fits a per-call budget. A checker then recomputes the executed trajectory: the adapted prediction is released when every predicate holds, and the incumbent is served for the whole call otherwise.

![Architecture: (a) the 32-step incumbent with frozen depths 0 to 15, contract depths 16 to 27, window depths 28 to 30 and terminal depth 31, each with its price; (b) the five-stage admission pipeline at one open depth](docs/figures/fig01_architecture.png)

**Figure 1.** (a) The incumbent is a 32-step tanh diffusion (Eq. 5). Steps may enter only at depths 16–31, and the price of a step depends on the depth zone. (b) At an open depth a learned proposal offers two candidate moves per row. Trimming, a candidate hull, support-function features, slope and uncertainty heads and a priced robust step (Eq. 12) decide how much of it to admit.

### Guarantees on the served prediction

| ID | Statement about the served prediction $`p^{s}`$ | Type | Unit |
|---|---|---|---|
| G1 | Per-node, per-class floor $`p^{s}_{ic} \ge e^{-H_{\mathrm{row}}}\,p^{r}_{ic}`$ | Deterministic | Node |
| G2 | Call budget $`\sum_i w_i\, D_\infty(p^{r}_i \Vert p^{s}_i) \le H^{+}`$, so the loss rises by at most $`H^{+}`$ for every label vector | Deterministic | Call |
| G3 | Class ceiling $`p^{s}_{ic} \le 1 - e^{-H_{\mathrm{row}}}(1 - p^{r}_{ic})`$ | Deterministic | Node |
| G4 | $`\Pr(d^{\mathrm{own}} > \zeta) \le u`$ for the mixture, each component and the stress test | Statistical | Call |
| G5 | Anytime-valid lower bound on $`\mathbb{E}[-d^{\mathrm{own}}]`$; negative-flip rate at most $`u_{\mathrm{node}}`$ | Statistical | Call, node |
| G6 | Slope coverage implies $`d^{\mathrm{own}} \le 0`$, so $`\Pr(d^{\mathrm{own}} > 0) \le \delta_{\mathrm{cov}}`$ | Design | Call |

G1–G3 hold for any proposal and any labels, given valid continuation enclosures and sound arithmetic. G4–G5 hold for independent episodes of the registered generator, and G6 for exchangeable episodes with a fixed member or selection-valid calibration (Table 1 of the paper). The checks in this repository recompute in float64 with explicit margins; [Implementation scope](#implementation-scope) states what they do and do not establish.

### One call, step by step

![Algorithm 1 as a flowchart: per-depth loop with the open-depth test, admission by depth zone, budget update, then the checker with predicates P1 to P3 and the release outcomes R1, R2 and F with their counts](docs/figures/fig02_algorithm.png)

**Figure 2.** Algorithm 1 for one call. The loop prices and admits steps at open depths while budget remains; the checker then recomputes the tube, the contracts, the charges and the certified descent. Counts are from the final audit of 2,048 calls (Table 9a).

### Why the prices compose

![Computed toy example: (a) every incumbent continuation stays inside the interval tube, (b) local loss changes telescope exactly to the endpoint difference and each is below its all-label price, (c) per-row certified bounds lie above the exact one-sided divergences and pass predicate P2 with interval factors](docs/figures/fig03_tube.png)

**Figure 3.** Computed by [`docs/figures/make_figures.py`](docs/figures/make_figures.py) on a 48-node tanh diffusion with the paper's settings. (a) The forward tube of Eq. (9), built with interval factors, encloses every incumbent continuation launched from the step segments (Lemma 7). (b) Each step is priced against an incumbent-only tail launched from the executed pre-step state. The local changes $`f_\ell`$ telescope exactly to $`J(p^{\pi}) - J(p^{r})`$ (Eq. 14), and every $`f_\ell`$ stays below its all-label price, including the two steps driven by a misleading slope. (c) The terminal radius bounds each row's one-sided divergence (Eq. 15); with global factors, six of the sixteen rows would fail predicate P2.

### Prices and admissible depths

![(a) contract growth by depth for the global, gate and interval factors against the cap of 20; (b) two convex feasible sets at a window depth whose union is not convex; (c) one-sided price versus symmetric price along a step](docs/figures/fig04_prices.png)

**Figure 4.** (a) With the global one-step factor 1.386 the contract growth exceeds the cap $`\Pi_{\max} = 20`$ for every depth below 23; the interval factor 1.107 keeps all sixteen open depths usable (factors from Table 7). (b) At window depths the feasible set $`\{\min(\sigma_\ell, \mathrm{env}^{+}_\ell) \le \mathcal{B}\}`$ is a union of two convex sets, so each branch is solved separately and the better step is kept (Lemma 4). (c) The one-sided price charges only possible loss increases; a symmetric price also charges gains and admits a smaller step for the same budget. Panels (b) and (c) are computed examples.

### Probability floors and the output frontier

![(a) floor sets on the three-class simplex with the projection path and mixing points; (b) concave row frontier with slope R minus 1 at zero; (c) water-filling of row budgets; (d) allocated versus uniform budgets](docs/figures/fig05_floor.png)

**Figure 5.** (a) The floor set $`F_h = e^{-h}p^{r} + (1 - e^{-h})\Delta`$ is a shrunken copy of the simplex around the incumbent. The KL projection of the posterior onto it (Proposition 1(iv)) gains more than mixing toward the raw update. (b) The row frontier $`G(h)`$ is concave with slope $`R - 1`$ at zero (Theorem 2). (c) Row budgets are water-filled: every unsaturated row ends at the same marginal gain. (d) At the same call budget, allocated row budgets beat uniform ones. All panels are computed examples.

### From fitting to the final audit

![(a) data roles by publication year from fitting through calibration, development, final audit and the 2020 transfer cohort; (b) the six stages and their hash-bound artifacts; (c) sequential calibration over depths and fixed-sequence selection over the budget menu](docs/figures/fig06_protocol.png)

**Figure 6.** The ogbn-arxiv protocol (Section 3.5, Appendix D and Table 17). Every stage freezes an artifact that records the hashes of its inputs, and the final report requires each predetermined call index exactly once.

**Registered configuration** (Table 7 of the paper):

| Symbol | Meaning | Value |
|---|---|---|
| $`T,\ \alpha,\ \tau`$ | horizon, skip weight, step size of the incumbent | 32, 0.1, 0.9 |
| $`H^{+}`$ | per-call one-sided budget | $`25\zeta = 0.05`$ nats |
| $`H_{\mathrm{row}}`$ | per-node floor | 1 nat |
| $`\zeta`$ | regression tolerance | 0.002 nats |
| $`\delta,\ p^{\star}`$ | statistical level, rate target | 0.05, 2% |
| $`\delta_{\mathrm{cov}}`$ | fixed-member trajectory miscoverage | 0.1 |
| $`K,\ b`$ | role blocks, window depths | 8, 4 |
| open depths | depths that may receive a step | 16–31 |
| $`\omega,\ \rho_D,\ \rho_x`$ | safety factor, curvature inflation, physical regulariser | 0.9, $`10^{-3}`$, $`10^{-6}`$ |
| $`k,\ \Pi_{\max}`$ | spectral-split rank, cap on contract growth | 8, 20 |
| $`n_r`$, probes | calibration episodes per depth, support probes | 512, 2 × 16 |
| $`N,\ n_q`$ | audit calls, scored nodes per call | 2,048 (4,096 per component), 4,096 |
| $`\Vert W\Vert_2,\ \bar L,\ \bar L_{\mathrm{int}}`$ | transport norm, global and interval one-step factors | 1.60, 1.386, 1.107 (gate 1.206) |
| $`\Gamma_\Delta`$ | pairwise head diameter | 5.21 |

## Results reported in the paper

The figures in this section plot values reported in [arXiv:2609.34904](https://arxiv.org/abs/2609.34904); every value, with its table, is listed in the `PAPER` dictionary of [`make_figures.py`](docs/figures/make_figures.py). This repository does not regenerate them: the original weights and run records are not part of it (see [Implementation scope](#implementation-scope)). Gains are in $`10^{-3}`$ nats per call unless stated.

![(a) forest plot of mean gain with 95% intervals for every registered comparison on ogbn-arxiv; (b) gain against the call regression bound; (c) gain against latency](docs/figures/fig07_main_results.png)

**Figure 7.** Final audit on ogbn-arxiv, 2,048 calls (Tables 2, 12 and 14a). RTT gains 6.5 [6.3, 6.7] with a 0.95% regression bound at 1.42× the incumbent's latency, ahead of the strongest one-pass corrector (5.6 at 1.25×) and of every rule that needs two rollouts.

![(a) frontier chain by audit population as shares of the oracle frontier; (b) contributions of near-cancellation, long-range and remaining rows; (c) planted miscalibration sweep; (d) one-swap ablations](docs/figures/fig08_gain_anatomy.png)

**Figure 8.** Where the gain comes from (Table 11, Section 4.3 and Table 13). RTT reaches 50–64% of the estimated output frontier across populations. Its lead over the corrector comes from rows where raw internal effects nearly cancel and from evidence more than two hops away; on the remaining rows the corrector is ahead.

![Small multiples over thirteen settings: share of the frontier, regression bounds, task metric before and after, and latency](docs/figures/fig09_breadth.png)

**Figure 9.** Breadth under one protocol (Table 15): five ogbn-arxiv incumbents, structural, temporal and cross-graph shifts, ogbn-products, ImageNet-C and ACSIncome. Every call-level bound stays below the 2% target.

![(a) eight proposals with RTT, corrector, trust region and raw gains; (b) latency of RTT versus two rollouts; (c) ogbg-molpcba average precision; (d) collapse stream and strong external methods](docs/figures/fig10_proposals.png)

**Figure 10.** (a) Eight proposals share one certificate; RTT leads the matched corrector by 0.5–0.9 for each (Table 3). (b) With full-network proposals RTT can be slower than two rollouts (Table 17a). (c) On ogbg-molpcba RTT lifts all four molecular incumbents (Table 16). (d) Gating a collapsing test-time adapter with RTT cuts regressing calls from 31.0% to 1.3% (Table 14b).

![(a) release ledger with a unit chart of the thirteen first-pass failures; (b) the ten release statements with observed rates and bounds; (c) betting confidence sequences; (d) robustness to shifted episode laws and the 2020 cohort](docs/figures/fig11_statistics.png)

**Figure 11.** Statistical release (Tables 9 and 10). The bounds in (b) are recomputed here from the reported counts with Eq. (21) and match the paper.

![(a) checker evidence tiles; (b) training cost per episode; (c) compute ledger by stage](docs/figures/fig12_checker_cost.png)

**Figure 12.** Checker evidence, training cost and the full compute ledger (Tables 18, 8 and 17b).

## Repository map

![Entry points, orchestration, the shared reference-tail engine and the native trajectory-tube backend, run artifacts, and checks and documentation](docs/figures/fig13_repo_map.png)

**Figure 13.** How the code is organised. The shared engine runs all ten dataset profiles through the actual frozen continuation of each architecture; the native backend implements the ogbn-arxiv trajectory tube.

## Implementation scope

There are two explicitly named execution paths:

| Path | Entry point | Computation |
|---|---|---|
| Native arxiv trajectory tube | `experiments/ogbn_arxiv/run_native.py` and `run_native.sh` | The 32-step tanh-diffusion reference, interval factors, backward contracts, short windows, exact affine terminal price, independent trajectory checks, and the registered corruption-mixture protocol. Its implementation is organized under `src/rtt/core/`. |
| Shared exact reference tail | Each dataset's `run.py` and `run.sh` | The actual graph, convolutional, tabular, or molecular continuation is evaluated for candidate admission. Joint physical uncertainty, sequential calibration, call/row budgets, a finite-step remainder, and an independent endpoint replay are implemented in `src/rtt/`. |

The second path makes the different architectures executable without applying tanh-specific bounds to unrelated networks. It performs additional reference-tail evaluations and **does not establish the native path's fast-execution claims**. Its non-image profiles use the loaded deployment graph/domain; they do not silently inherit the native arxiv corruption generator.

Fitting uses proposal warm starts followed by admission-head fitting on executed-prefix trajectories. Implicit differentiation through the paper's KKT system is not implemented. Numerical checks use floating-point computation and conservative margins; they are research checks, not a verified directed-rounding proof. Original trained weights and original run records were not available, and no paper accuracy, gain, or latency is presented as a newly reproduced result. The method documents identify the exact implemented calculations and the choices left unspecified by the manuscript.

## Separate datasets

Every directory below contains its own `config.json`, `run.py`, `run.sh`, and `README.md`. Each configuration is complete and can be frozen independently. Loaders, task losses, masks, and split rules are dataset-specific; the RTT engine is shared.

| Directory under `experiments/` | Task and deployment setting | Default reference | Primary metric |
|---|---|---|---|
| [ogbn_arxiv](experiments/ogbn_arxiv/) | Citation-node classification; real publication-year allocation | Tanh diffusion, 32 steps | Accuracy |
| [good_arxiv_degree](experiments/good_arxiv_degree/) | GOOD degree/covariate shift | GCNII | Accuracy |
| [good_arxiv_time](experiments/good_arxiv_time/) | GOOD time/concept shift | Smooth GRAND diffusion | Accuracy |
| [twitch](experiments/twitch/) | Cross-graph binary classification | APPNP | ROC-AUC |
| [facebook100](experiments/facebook100/) | Cross-university node classification | GCNII | Accuracy |
| [elliptic](experiments/elliptic/) | Temporal illicit/licit transaction classification | Smooth GRAND diffusion | Illicit-positive F1 |
| [ogbn_products](experiments/ogbn_products/) | Product-node classification | Tanh diffusion | Accuracy |
| [imagenet_c](experiments/imagenet_c/) | Severity 3 across 15 corruptions | Actual ResNet-50; last four bottleneck blocks with Tent proposals | Top-1 accuracy |
| [acs_income](experiments/acs_income/) | California-to-five-state tabular transfer | Residual tanh MLP | Accuracy |
| [ogbg_molpcba](experiments/ogbg_molpcba/) | Molecular graphs; 128 masked binary assays | Bond-aware GIN | Macro average precision |

Seven additional complete configurations live in the relevant `variants/` directories: arxiv APPNP, GraphSAGE-2 and GCN-3; molecular contractive diffusion, centered GIN, GIN with a virtual node, and a scaffold-group protocol requiring a real scaffold manifest. There are **17 full configurations**, each resolvable as `full`, `pilot`, or `smoke`.

The configurations record reconstruction choices such as cross-graph domains, ACS year/states, broad-model widths, optimization settings, and molecular regression tolerance. These values were not uniquely recoverable from the supplied manuscript. Consult the dataset README before interpreting an experiment as a comparison with a paper table.

## Install and run a local execution check

Python 3.11 or newer is required. Run commands from the repository root. Select a PyTorch build appropriate to the machine before installing the package. A CPU development environment can be created as follows:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[data,dev]'

python experiments/ogbn_arxiv/run.py run --profile smoke \
  --run-dir outputs/ogbn_arxiv/smoke --device cpu
```

`smoke` executes real training, checkpointing, calibration, selection, auditing, and prediction logic on small generated fixtures. It does not download a benchmark or pretrained weights. Image smoke checks use the actual ResNet-50 structure on small images. A small conformal sample often produces an infinite uncertainty radius, which conservatively closes admission; `NO_MEMBER_SELECTED` and an incumbent-only audit can be valid completed outcomes.

To run another dataset's execution check, change the directory name:

```bash
python experiments/ogbg_molpcba/run.py run --profile smoke \
  --run-dir outputs/ogbg_molpcba/smoke --device cpu
```

The installed command exposes the same interface:

```bash
rtt --list-datasets
rtt inspect --config experiments/ogbn_arxiv/config.json --profile full
rtt --help
```

The source distribution and repository archive include experiment configurations and shell scripts. The wheel installs the Python package and `rtt` command; supply a configuration path when using the wheel independently of the repository.

## Prepare real data and run a pilot

Read [DATA_SOURCES.md](docs/DATA_SOURCES.md) and the dataset-specific README first. OGB and Folktables have supported upstream download paths; other datasets require documented local files. ImageNet data and pretrained weights are separate inputs. Missing real data produces an error; it is never silently replaced with a synthetic fixture.

For ogbn-arxiv:

```bash
python experiments/ogbn_arxiv/run.py prepare --download \
  --data-root data/ogbn_arxiv --run-dir outputs/ogbn_arxiv/prepared

python experiments/ogbn_arxiv/run.py run --profile pilot \
  --data-root data/ogbn_arxiv --run-dir outputs/ogbn_arxiv/pilot --device cuda
```

`prepare` validates and fingerprints data and creates the label-role protocol. The example uses a separate preparation run because the pilot and full profiles have different frozen configurations. `pilot` uses real data with reduced fitting and audit counts; it is a resource and execution check. `full` uses the complete declared configuration and a 2,048-call final audit. Full reference-tail work can be expensive, especially for large graphs and image batches; inspect the pilot's memory, timings, inactive depths, and statistical decisions before the full run.

Use a new run directory after changing scientific settings. Relative dataset option paths and model checkpoint paths resolve against the selected data root; see the input contract for the exact fields.

## Stages, predictions, and metrics

The shared pipeline is:

1. `prepare`: validate data, record its identity, and allocate disjoint label roles.
2. `train`: fit/freeze the incumbent, temperature, proposal, admission heads, and matched output corrector.
3. `calibrate`: process each registered member depth by depth with earlier radii frozen.
4. `select`: evaluate the fixed ordered menu on the separate selection allocation.
5. `audit`: evaluate the frozen policy using predetermined call indices, optionally in shards.
6. `report`: require the complete committed audit and generate summaries.

`run` performs these stages locally in order and skips completed stages only after their frozen inputs are checked. Individual stage commands accept the same configuration/profile/run arguments. Audit labels are read after label-free serving to calculate outcomes. Serving rejects a batch containing labels.

For an existing completed smoke run:

```bash
python experiments/ogbn_arxiv/run.py predict --profile smoke \
  --run-dir outputs/ogbn_arxiv/smoke \
  --output outputs/ogbn_arxiv/smoke_prediction
```

The prediction artifact contains item IDs, logits, and normalized log probabilities. For molecules, probabilities have shape `[graphs, 128, 2]`, representing two outcomes per independent assay; missing assays remain masked.

Audit summaries average per-episode metrics. A mean of batch AP values is not whole-population AP. Use the separate `evaluate` command to collect predictions across an official split and compute pooled metrics:

```bash
python experiments/ogbg_molpcba/run.py evaluate --profile full \
  --data-root data/ogbg_molpcba --run-dir outputs/ogbg_molpcba/full \
  --split test --batch-size 64 --device cuda \
  --output outputs/ogbg_molpcba/official_test
```

This evaluation is labeled separately and records its population and batch size. It is not an independent confirmatory sample if it overlaps a previously used custom audit population. The [protocol guide](docs/DATASET_PROTOCOLS.md) explains chronology, image identity grouping, missing labels, scaffold groups, and the statistical reporting rules.

## Run on Arrhenius

The launchers preserve the supplied settings:

| Property | Value |
|---|---|
| Compute project | `naiss2025-5-643-gpu` |
| Storage project | `naiss2025-6-428` |
| Base path | `/nobackup/proj/disk/naiss2025-6-428/from-alvis/tnnls` |
| Virtual environment | `<base>/code/venv_arrhenius_gh200` |
| Build module | `GPU/buildenv-nvhpc/25.9-cu13.0` |
| Python module | `GPU/Python/3.13.5-bare-gcc-2025b-eb` |
| Default numerical worker | One GPU, 16 CPUs, `gpu` partition |

Place the repository in the code area, then run:

```bash
bash scripts/setup_arrhenius.sh
# Wait for the submitted environment check to finish successfully.
bash experiments/ogbn_arxiv/run.sh smoke
bash experiments/ogbn_arxiv/run.sh prepare
bash experiments/ogbn_arxiv/run.sh pilot
```

Each dataset uses its own cache/output namespace. The scheduler freezes source and configuration files, submits dependent jobs, commits stage receipts, and preserves original audit indices on infrastructure resume. It rejects changed inputs, active duplicate submissions, and automatic retries of recorded scientific failures. `status` and `resume` take the printed absolute run directory. See [ARRHENIUS.md](docs/ARRHENIUS.md) for resource overrides, real-data prerequisites, full runs, logs, and the separate native arxiv commands. Local validation uses mocked Slurm; GH200 execution and performance require a real server run.

## Repository organization

| Location | Responsibility |
|---|---|
| `experiments/<dataset>/` | Independent configuration, Python and shell entry points, data/run instructions |
| `src/rtt/datasets/` | Validated raw-data adapters, portable interchange format, dataset identity |
| `src/rtt/models.py`, `tent.py` | Actual reference architectures and independent-call Tent proposal |
| `src/rtt/adaptation.py`, `losses.py`, `frontier.py` | Proposals, physical geometry, admission, task losses, floor allocation |
| `src/rtt/training.py`, `protocol.py`, `experiment.py` | Fitting, label roles, calibration, frozen artifacts, selection and evaluation |
| `src/rtt/cli.py`, `hpc.py` | Local stage interface and Slurm orchestration |
| `src/rtt/core/` | Modular native arxiv trajectory-tube implementation |
| `scripts/`, `requirements/` | Setup, submission, repository checks, dependency profiles |
| `tests/`, `validation/` | Mathematical, model, data, lifecycle and launcher checks; captured validation evidence |
| `docs/` | Method, data, protocol, architecture and server documentation |
| `.github/workflows/tests.yml` | CPU test/build workflow for pushes and pull requests |

The top-level original Python and shell filenames remain compatibility entry points. They call the modular native implementation and retain its own configuration and output layout.

## Verification and development

```bash
python scripts/check_repository.py
python -m pytest -q tests
python -m build --no-isolation
python scripts/check_repository.py --archives dist
```

Tests exercise mathematical prices and fallbacks, all model families, raw-file adapters, label-role integrity, real nonzero internal admissions, ReLU-kink remainders, masked molecular tasks, all ten synthetic end-to-end pipelines, and both Slurm launch paths. They do not download the full benchmarks or submit server jobs. The exact local environment, results, and limits are recorded in [validation/VALIDATION.md](validation/VALIDATION.md).

Read [CONTRIBUTING.md](CONTRIBUTING.md) before changing frozen-run semantics. `SHA256SUMS` records the delivered source snapshot. Generated runs, data, environments, caches, checkpoints, and build output are excluded by `.gitignore`.

## Method and provenance

- [Shared reference-tail method and implementation map](docs/METHOD_SPECIFICATION.md)
- [Native arxiv trajectory-tube method](docs/NATIVE_ARXIV_METHOD.md)
- [Dataset sources and local file formats](docs/DATA_SOURCES.md)
- [Dataset protocols and statistical interpretation](docs/DATASET_PROTOCOLS.md)
- [Arrhenius setup and submission](docs/ARRHENIUS.md)
- [Figure generator](docs/figures/make_figures.py)
- [Citation metadata](CITATION.cff)

The paper ([arXiv:2609.34904](https://arxiv.org/abs/2609.34904)) is the primary method source. Dataset and software documentation links are collected beside the corresponding input contracts. Cite the paper and identify the backend, configuration, data allocation, and actual software environment when reporting new experimental results.

## Regenerating the figures

Every figure in this README is drawn by one script from numbers that are either computed in the script or reported in the paper:

```bash
python docs/figures/make_figures.py            # all fourteen figures
python docs/figures/make_figures.py --only 03  # one figure, by number
```

It needs only `numpy`, `scipy` and `matplotlib`, which are package dependencies, and uses the Inter typeface when it is installed. Reported values live in the `PAPER` dictionary with their table numbers; the computed panels (Figure 3, Figure 4(b–c), Figure 5 and the schematic in the banner) use fixed seeds or closed forms and reproduce exactly. File `figNN_*.png` is Figure NN, and `fig00_hero.png` is the banner.

## Citation

```bibtex
@misc{khalilisadaghiani2026rtt,
  title         = {Reference-Tail Trust: Certified Probability Floors for Learned Updates Inside a Deployed Network},
  author        = {Khalili Sadaghiani, Abdolvahab},
  year          = {2026},
  eprint        = {2609.34904},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2609.34904}
}
```
