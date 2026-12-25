# Changelog

## 1.3.0

### New

- **Licensed.** The code is under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at the option of whoever uses it. Text, figures and recorded results are under [CC BY 4.0](LICENSE-CC-BY). Every source file and every figure carries the copyright notice.
- [Good updates and broken ones](experiments/guard_updates/): `rtt.guard` around six kinds of updates on digits, Fashion-MNIST, Banking77 and CLINC150, with a sweep over the budgets. [Measured](results/guard_updates/) on the official test parts with five seeds: with the budgets of the front page the guard keeps 69% of the accuracy that good updates gain, and no broken update costs more than 0.2 points of accuracy instead of up to 61.
- [arXiv-Math-2019, measured](results/arxiv_math2019/): the native engine on a second graph, where the update learns from papers that the frozen network has not seen. RTT gains in every training run, no call gets worse, every certificate holds, and the release rule of the paper passes with all ten statements. The one-pass corrector still gains more. The reason is RTT's calibrated radius, which also stops nearly every step in small calls: with a quarter of it RTT is ahead of the corrector in two of the three runs (`scripts/audit_call_size.py --radius`).
- **Language models.** `guard.NextToken` puts a floor under every token while a model writes, and works inside `generate` of Hugging Face transformers. [A study](experiments/language_model/) fine-tunes a small language model on three kinds of text and [measures](results/language_model/) what it learns and forgets, with the guard and without. `examples/guard_a_language_model.py` does the same with two models of your own.
- `guard.serve` needs one sort when the rows do not compete for the call budget, as with one token at a time. For the 50,257 tokens of GPT-2 this takes 10 ms on a CPU core instead of 72.
- The tests of the guard also run on Windows and macOS. Tensors on an Apple GPU, which has no float64, are computed on the CPU; this has not run on such a machine yet.
- `experiments/ogbn_arxiv/run_core.sh` runs the measurement on ogbn-arxiv that is still open: three training runs in one job, with one GPU, each with a second look at RTT with a half and a quarter of its calibrated radius. `configs/arxiv_recommended.json` now keeps the papers of 2017 for the update.
- The front page has an animation of the guard and a table that says which part of the repository fits which update. `docs/EXTENDING.md` says how to choose the two budgets, with numbers.

## 1.2.0

### New

- [Six frozen architectures](experiments/arxiv_architectures/), one recipe, one command: GraphSAGE, GCN, APPNP, GCNII, GRAND and tanh diffusion. [Measured](results/arxiv_architectures/) in 18 training runs on a graph that had not been used before: RTT raises the accuracy in every run, makes 1 of 7,200 calls worse and keeps 95% of what a one-pass corrector gains with the same prediction.
- `--proposal frontier` for every dataset profile of the shared engine. It opens the last depth only and takes the step that reaches the best prediction inside the budgets (Theorem 2). With the learned steps of the registered configurations the shared engine kept a fifth of the corrector's gain on development papers, with this option nearly all of it.
- The arXiv builder makes the same kind of graph from any archive of arXiv, for example `{"archive": "math"}`. [arXiv-Math-2019](experiments/arxiv_math2019/) prepares a second study of the native engine; its questions and settings are fixed, and the runs are under way.
- `examples/update_with_a_small_head.py`: update a frozen network without a second one, and what the guard does when the head has seen too few images.

### Shared engine

- **Slopes come from a label posterior.** A head predicts label probabilities from the finished reference pass, and its prediction is pulled back through the remaining frozen layers. A learned field used to guess the slope of every row; on held-out papers its sign was often wrong.
- **The uncertainty is fitted to what admission uses.** Admission adds the slopes of many rows, and the errors that these rows share do not average out. The variance is now trained on the errors of the sums and starts at their size. Calibration scores only the steps that admission can take.
- Rows are grouped by the confidence of the reference, scored and support rows apart. They used to be grouped by their index.
- The solver starts from the best vertex of the candidate hull and projects exactly.
- The adapted run starts at the first open depth, because both runs agree before it.
- **Training no longer needs memory for a dense rows × rows matrix.** The backward pass of the signed message formed one. For ogbn-arxiv that would have been 115 GB.
- One training trajectory now fits the heads of all open depths.
- `protocol.update_from_year` and `protocol.update_share` withhold training items from the frozen network for the update. `protocol.calls_within_domain` draws every audit call from one graph and reports the graphs separately. The Twitch loader accepts `valid_domains`.
- Audit records also hold the unlimited posterior, the corrector's exposure and the time of the plain network.

### Native engine

- `update_from_year` trains the frozen network on older papers and the update on newer ones, which the network has not seen. `development_share` sets how many audit-year papers are kept for development.
- The main audit runs `rtt.guard` around the ungated and the fine-tuned updates (`guarded`), and `correctors` selects the one-pass correctors to train.
- `scripts/run_native_local.py`: `--also` and `--without` add tasks to a `--core` run and leave some out. `scripts/summarise_results.py` writes a table over several training runs.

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
