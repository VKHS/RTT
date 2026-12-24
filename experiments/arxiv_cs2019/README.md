# arXiv-CS-2019

A real, temporal citation graph that a laptop can audit end to end. It is built from the public snapshot of Clement, Bierbaum, O'Keeffe and Alemi, [*On the Use of ArXiv as a Dataset*](https://arxiv.org/abs/1905.00075), and it runs through the same native trajectory-tube engine as ogbn-arxiv.

It is not ogbn-arxiv. The papers, features, classes, size and snapshot date differ, so its numbers are not comparable with tables that report ogbn-arxiv.

## The graph

| Property | Value |
|---|---|
| Papers | primary category `cs.*`, submitted up to March 2019 |
| Edges | citations between two such papers, undirected |
| Reduction | alternate the 7-core and the removal of classes under 80 papers until neither changes the graph |
| Size | 7,551 papers, 66,638 edges, 8 classes |
| Features | title TF-IDF on 128 singular directions, fitted on titles up to 2016 |
| Label | primary category |
| Year | from the arXiv identifier |

The two release files are downloaded from [mattbierbaum/arxiv-public-datasets](https://github.com/mattbierbaum/arxiv-public-datasets/releases/tag/v0.2.0) and verified against pinned SHA-256 digests. `k = 5` with `min_class = 100` gives a larger graph of 13,109 papers.

## Who sees which labels

| Papers | Role |
|---|---|
| up to 2016 (2,169) | incumbent, proposal, heads and correctors |
| 2017 (2,206) | temperature, calibration and selection, on disjoint thirds |
| 2018 (2,967) | development (1,099), final audit (1,100), reserved for the per-node bound (768) |
| 2019 (209) | not used by the study |

Every design choice was made on the fitting, calibration and development papers. The configuration was then committed, and only after that the final-audit papers were evaluated, once. A second audit with fresh calls of 64 to 512 papers followed; its script was committed before it ran, too.

An earlier start of the study was stopped during selection, before any audit call. The placement stage had billed the last depth by its contract instead of its exact price, which closed three of four row blocks (see the [changelog](../../CHANGELOG.md)). Up to then two members had been evaluated on selection papers; the redesign that followed used fitting, calibration and development papers only.

## Run the native study

```bash
bash experiments/arxiv_cs2019/run_native.sh outputs/cs2019
```

The script downloads the data (260 MB), runs every stage and both audits with two worker processes, about four hours on two CPU cores, and resumes when it is started again. Follow it with `tail -f outputs/cs2019/logs/*.out`. The results end up in `outputs/cs2019/outputs/minimal.zip` and `full.zip`.

A shorter run repeats the whole recipe with another training seed. It retrains the incumbent, the proposal and every head, draws new calls, and leaves out the fine-tuned models, the swaps and the sweeps:

```bash
bash experiments/arxiv_cs2019/run_native.sh outputs/cs2019_seed2 \
  --core --seed 2 --config experiments/arxiv_cs2019/replicate_config.json
```

The registered settings are in [native_config.json](native_config.json). They differ from the ogbn-arxiv defaults in five ways:

- **The last depth is open.** The interval factors of this incumbent stay at the global value, so by the admissibility rule of Table 7 only depths from 23 on could be used. On development calls, steps of a residual adapter at depths 23 to 30 changed the mean gain by less than 0.1 (10⁻³ nats): their prices are bounds, while the price of the last step is exact. The registered policy therefore acts on the final hidden state, directly before the classifier.
- **Proposal.** The [frontier proposal](../../docs/NATIVE_ARXIV_METHOD.md#2-frozen-incumbent-and-internal-proposals): a posterior with the inputs of the strongest one-pass corrector, turned into the hidden displacement that reaches its best prediction inside the budgets (Theorem 2). A learned displacement reached half of its gain at twice the price.
- **Training.** The posterior of the proposal and every corrector get 800 calls, the heads of the gate 400, all with the same decaying step size. After 150 calls the correctors had reached only half of their final gain.
- **Call size 512.** The pools hold about 1,000 papers. The auxiliary release events are scaled to that size: an accuracy drop above 1 point and negative flips on more than 2% of a call. A separate audit repeats the comparison at 64, 128 and 256.
- **Members.** The library holds H⁺ = 5ζ, 10ζ and 25ζ.

## Results

See [results/arxiv_cs2019](../../results/arxiv_cs2019/).

## The shared engine

[config.json](config.json) runs the same graph through the exact-reference-tail engine that serves the other profiles:

```bash
python experiments/arxiv_cs2019/run.py run --profile smoke --run-dir outputs/arxiv_cs2019/smoke --device cpu
python experiments/arxiv_cs2019/run.py prepare --download --data-root data/arxiv_cs2019 --run-dir outputs/arxiv_cs2019/prepared
python experiments/arxiv_cs2019/run.py run --profile pilot --data-root data/arxiv_cs2019 --run-dir outputs/arxiv_cs2019/pilot --device cpu
```

`smoke` uses a generated fixture and is an execution check, not a result.
