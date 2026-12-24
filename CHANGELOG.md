# Changelog

## 1.1.0

### New

- `rtt.guard`: the probability floor for any two classifiers. `serve` returns probabilities that follow an update as far as a call budget and a row budget allow, `audit` turns the losses of fresh calls into bounds, `Monitor` raises an alarm when a running service gets worse more often than agreed, and `floor` gives the smallest served probability of each class. NumPy and PyTorch, from two classes to the vocabulary of a language model.
- Three examples and a notebook: a replacement model that has forgotten a class, test-time adaptation that collapses, and the method of the paper inside a small network.
- arXiv-CS-2019, a second real temporal citation graph built from a public release. It runs through both engines; the native study takes a few hours on a two-core CPU.
- `results/arxiv_cs2019`: the first complete measured study of the native engine, with one record per call and policy, and a second audit with calls of 64 to 512 papers. RTT gains 17.9 × 10⁻³ nats per call and every certificate holds; the one-pass corrector gains 22.2, the guard around a fine-tuned model 29.6. A second training run leaves little to gain (0.8 and 2.7) and shows how RTT declines where the corrector makes calls worse.
- `scripts/run_native_local.py`: every stage of the native study on one machine, with resume, one `.out` and `.err` file per task, and two archives at the end. `scripts/export_results.py` turns a finished study into a folder that can be committed, with readable tables from `scripts/summarise_results.py`.
- `experiments/paper_checks`: 145 numbers printed in the paper, recomputed from its own text.
- Pages on [evidence](docs/EVIDENCE.md), [extending RTT](docs/EXTENDING.md) and [open work](docs/ROADMAP.md).

### Native engine

- **The certificate now releases calls on graphs with hubs.** The allowance for rounding in the reference continuation used the largest degree of the graph for every row, in float32. Propagated from depth 16 of arXiv-CS-2019 it came to 1.33 nats, far above the call budget of 0.05, so every call fell back to the unchanged model. Each row now uses its own number of neighbours, and the reference continuation is evaluated in float64 from the last shared state. The allowance is 2 × 10⁻⁹ nats.
- **Placement bills a step the way the gate does.** The replay that decides which depths and rows may receive a step used the contract charge at every depth. At the last depth the gate books the exact one-sided price, which is several times smaller, so one of four row blocks appeared to exhaust the budget and the others were closed. Placement now uses the contract at early depths, the smaller of contract and envelope in the window, and the exact price at the last depth.
- **Rows are certified by the exact price of their last step.** The first release bounded a row by the terminal radius times the largest distance between two class vectors, the worst direction of a step whose effect is in fact known. The new bound adds the exact one-sided price of the last step to the radius before it (triangle inequality of the order-infinity divergence). It is never larger, and a row may now move as far as its floor permits.
- **The calibration score covers the steps that the gate can take.** Slope errors that help, and directions outside the cone of admissible steps, no longer enlarge the radius. Lemma 6 is unchanged.
- **Frontier proposal.** Theorem 2 says where the best prediction inside the budgets lies. `proposal_kind="frontier"` estimates the posterior from the executed state and suggests the hidden displacement that reaches that point.
- The output frontier finds its active classes by bisection, which makes large class counts several times faster with bit-identical results.
- The admission solver evaluates all step sizes of a line search together and shares terms between the objective and the constraint. It returns the same optimum in less than half the time.
- Steps whose certified descent is below the numerical resolution are no longer taken. They used to fail the descent check later.
- The row allowance of Eq. (13) uses the exactly propagated radius in place of a growth proxy, which removes fallbacks caused by the row predicate.
- Slopes are expressed in a basis from the incumbent's own backward recursion with current activations. Its R² for the true slope field is 0.97 to 1.00 on arXiv-CS-2019, against 0.002 to 0.46 before.
- The posterior head reads the same state information as the strongest one-pass corrector.
- Node weights minimise the loss change of the scaled step. They used to predict the probability of an improvement, which halves good steps on uncertain labels.
- New options: a residual adapter as the proposal, a price weight learned towards a target, warm starts inside the hull of the gate, joint training through the executed gate, a row trim in nats of terminal effect, a decaying step size for every learned part, scored-row tangents, and a power-iteration bound for the interval factors.
- `scripts/audit_call_size.py` audits a finished study on calls of other sizes, with the output-space guard as a policy.
- Small call budgets leave room for the checker's allowance for single-precision logits. On arXiv-CS-2019 every budget below 0.0045 nats used to fall back.
- The ungated update of the frontier proposal is the average of its two candidates.
- The per-depth comparison of charge and exact price runs in double precision on both sides.
- Every constructor that takes a seed draws all of its first weights from it. The linear layers used to come from the global generator, so a model built outside the pipeline differed from run to run.
- Gradients of the graph operator stay on its edges, so memory grows with the number of edges.
- Suites declare their members, swaps, primary corrector and release thresholds. Configurations saved by 1.0.0 keep their original behaviour.

## 1.0.0

- Native trajectory-tube engine for ogbn-arxiv, the exact-reference-tail engine for ten dataset profiles, Slurm launchers, and the figures of the method.
