#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Put the guard around six kinds of model updates, good and bad, on four public data sets.

    python experiments/guard_updates/run.py --datasets digits          # no download, under a minute
    python experiments/guard_updates/run.py --download --workers 2     # everything

Today's model is a logistic regression that was trained on a quarter of the labelled
data. Every update is a model that somebody might ship next: trained on all the data,
of a stronger kind, or pruned, and three that went wrong. The records and tables go to
OUT/results.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import time
import urllib.request
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rtt import guard  # noqa: E402

STUDY = Path(__file__).with_name("study.json")
RAW = "https://raw.githubusercontent.com/"
FASHION = RAW + "zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/"
BANKING = RAW + "PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/"
CLINC = RAW + "clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json"
FILES = {   # local name: (address, SHA-256)
    "train-images-idx3-ubyte.gz": (FASHION + "train-images-idx3-ubyte.gz", "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84"),
    "train-labels-idx1-ubyte.gz": (FASHION + "train-labels-idx1-ubyte.gz", "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"),
    "t10k-images-idx3-ubyte.gz": (FASHION + "t10k-images-idx3-ubyte.gz", "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"),
    "t10k-labels-idx1-ubyte.gz": (FASHION + "t10k-labels-idx1-ubyte.gz", "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5"),
    "banking77_train.csv": (BANKING + "train.csv", "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b"),
    "banking77_test.csv": (BANKING + "test.csv", "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"),
    "clinc150.json": (CLINC, "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"),
}
NEEDS = {"digits": (), "fashion_mnist": tuple(FILES)[:4], "banking77": tuple(FILES)[4:6], "clinc150": tuple(FILES)[6:]}
DATASETS = {"digits": "Digits", "fashion_mnist": "Fashion-MNIST", "banking77": "Banking77", "clinc150": "CLINC150"}
UPDATES = {
    "more_data": "four times the training data",
    "stronger": "a stronger kind of model",
    "pruned": "pruned to a twentieth of its weights",
    "narrow": "fine-tuned on a fifth of the classes",
    "lost": "a tenth of the classes lost in training",
    "swapped": "a fifth of the classes swapped",
}
TINY = 1e-6                     # an unguarded model may give a true class probability zero; its loss is cut here


# --------------------------------------------------------------------------
# Data
def fetch(folder: Path, datasets, download: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in (f for d in datasets for f in NEEDS[d]):
        address, digest = FILES[name]
        path = folder / name
        if not path.exists():
            if not download:
                raise SystemExit(f"{path} is missing; add --download")
            with urllib.request.urlopen(address, timeout=120) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{path} is not the expected file; delete it and run again")


def load(name: str, folder: Path, part: str):
    """Items and class numbers of the official ``train`` or ``test`` part."""
    if name == "digits":
        from sklearn.datasets import load_digits
        images, label = load_digits(return_X_y=True)
        order = np.random.default_rng(0).permutation(len(label))
        keep = order[:900] if part == "train" else order[900:]
        return images[keep] / 16, label[keep]
    if name == "fashion_mnist":
        prefix = "train" if part == "train" else "t10k"
        label = np.frombuffer(gzip.decompress((folder / f"{prefix}-labels-idx1-ubyte.gz").read_bytes())[8:], np.uint8).astype(int)
        pixels = np.frombuffer(gzip.decompress((folder / f"{prefix}-images-idx3-ubyte.gz").read_bytes())[16:], np.uint8)
        return pixels.reshape(len(label), -1).astype(np.float32) / 255, label
    if name == "banking77":
        def rows(which):
            with open(folder / f"banking77_{which}.csv", newline="", encoding="utf-8") as stream:
                return [(row["text"], row["category"]) for row in csv.DictReader(stream)]
        train, wanted = rows("train"), rows(part)
    else:
        content = json.loads((folder / "clinc150.json").read_text())
        train, wanted = content["train"], content[part]
    names = {name: i for i, name in enumerate(sorted({label for _, label in train}))}
    return np.array([text for text, _ in wanted], dtype=object), np.array([names[label] for _, label in wanted])


# --------------------------------------------------------------------------
# Models
def recipe(text: bool, strong: bool, seed: int):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.preprocessing import StandardScaler
    if text:
        features = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
        if strong:
            features = make_union(features, TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(2, 5), min_df=2))
        return make_pipeline(features, LogisticRegression(C=10, max_iter=300))
    if strong:
        return RandomForestClassifier(200, random_state=seed)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=200))


def probabilities(model, items, classes: int) -> np.ndarray:
    p = np.zeros((len(items), classes))
    p[:, model.classes_] = model.predict_proba(items)
    return p


def softmax(scores) -> np.ndarray:
    p = np.exp(scores - scores.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def pruned(model, items, classes: int) -> np.ndarray:
    """Keep the twentieth of the weights with the largest size."""
    linear = model[-1]
    weight = np.where(np.abs(linear.coef_) >= np.quantile(np.abs(linear.coef_), 0.95), linear.coef_, 0.0)
    p = np.zeros((len(items), classes))
    p[:, linear.classes_] = softmax(np.asarray(model[:-1].transform(items) @ weight.T) + linear.intercept_)
    return p


def fine_tuned(model, items, label, test, classes: int, steps: int = 100, rate: float = 0.03) -> np.ndarray:
    """Continue the training of a linear model on new data alone (Adam, all items in every step)."""
    linear, x = model[-1], model[:-1].transform(items)
    column = {c: i for i, c in enumerate(linear.classes_)}
    known = np.array([c in column for c in label])
    x, target = x[known], np.eye(len(column))[[column[c] for c in label[known]]]
    parameters = [linear.coef_.copy(), linear.intercept_.copy()]
    moments = [[np.zeros_like(p), np.zeros_like(p)] for p in parameters]
    for step in range(1, steps + 1):
        error = (softmax(np.asarray(x @ parameters[0].T) + parameters[1]) - target) / x.shape[0]
        for p, (first, second), gradient in zip(parameters, moments, (np.asarray(x.T @ error).T, error.sum(0))):
            first += 0.1 * (gradient - first)
            second += 0.001 * (gradient ** 2 - second)
            p -= rate * (first / (1 - 0.9 ** step)) / (np.sqrt(second / (1 - 0.999 ** step)) + 1e-8)
    p = np.zeros((len(test), classes))
    p[:, linear.classes_] = softmax(np.asarray(model[:-1].transform(test) @ parameters[0].T) + parameters[1])
    return p


def predictions(train, test_items, seed: int):
    """Today's prediction and those of the six updates for the test items."""
    items, label = train
    classes, text = int(label.max()) + 1, items.dtype == object
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(label))
    items, label = items[order], label[order]
    first = len(label) // 4
    today = recipe(text, False, seed).fit(items[:first], label[:first])
    yield "today", probabilities(today, test_items, classes)
    new = recipe(text, False, seed).fit(items, label)
    more_data = probabilities(new, test_items, classes)
    yield "more_data", more_data
    yield "stronger", probabilities(recipe(text, True, seed).fit(items, label), test_items, classes)
    yield "pruned", pruned(new, test_items, classes)
    shuffled = generator.permutation(classes)
    few = np.isin(label[first:], shuffled[:max(1, classes // 5)])
    yield "narrow", fine_tuned(today, items[first:][few], label[first:][few], test_items, classes)
    gone = shuffled[:max(1, classes // 10)]                               # one example of each is left
    keep = ~np.isin(label, gone)
    keep[[np.flatnonzero(label == c)[0] for c in gone]] = True
    yield "lost", probabilities(recipe(text, False, seed).fit(items[keep], label[keep]), test_items, classes)
    exchanged, pairs = np.arange(classes), shuffled[:2 * max(1, classes // 10)].reshape(-1, 2)
    exchanged[pairs[:, 0]], exchanged[pairs[:, 1]] = pairs[:, 1], pairs[:, 0]
    yield "swapped", more_data[:, exchanged]


# --------------------------------------------------------------------------
# Serving
def average(today, update, call_budget: float, row_budget: float) -> np.ndarray:
    """The two models averaged, with the largest weight that keeps the same two budgets."""
    low, high = 0.0, 1.0
    for _ in range(40):
        weight = (low + high) / 2
        damage = np.log(today / np.maximum((1 - weight) * today + weight * update, 1e-300)).max(1)
        low, high = (weight, high) if damage.mean() <= call_budget and damage.max() <= row_budget else (low, weight)
    return (1 - low) * today + low * update


def measure(p, label, today):
    loss = -np.log(np.maximum(p[np.arange(len(label)), label], TINY))
    before = -np.log(np.maximum(today[np.arange(len(label)), label], TINY))
    right, was_right = p.argmax(1) == label, today.argmax(1) == label
    damage = np.log(np.maximum(today, 1e-300) / np.maximum(p, 1e-300)).max(1)
    return {"loss": loss.mean(), "accuracy": right.mean(), "worst_item": (loss - before).max(),
            "items_over_half_nat": int((loss - before > 0.5 + 1e-9).sum()), "lost_answers": int((was_right & ~right).sum()),
            "worst_labels_call": min(damage.mean(), 99.0), "worst_labels_item": min(damage.max(), 99.0)}


def one_run(job):
    """One data set and one seed: train, update, serve, measure."""
    name, seed, folder, study, development = job
    warnings.filterwarnings("ignore")
    started = time.time()
    items, label = load(name, folder, "train")
    if development:                                                        # never opens the test part
        order = np.random.default_rng(0).permutation(len(label))
        held = order[:min(len(label) // 5, 3000)]
        rest = order[len(held):]
        test_items, test_label, items, label = items[held], label[held], items[rest], label[rest]
    else:
        test_items, test_label = load(name, folder, "test")
    calls = np.array_split(np.random.default_rng((seed, 1)).permutation(len(test_label)), max(1, len(test_label) // study["call"]))
    records, classes = [], []
    today = None
    for update, p in predictions((items, label), test_items, seed):
        if today is None:
            today = p
            continue
        key = {"dataset": name, "seed": seed, "update": update}
        served = {}
        for policy, budgets in [("today", None), ("update", None), ("average", study["budgets"][study["main"]]),
                                *((f"guard_{call:g}", (call, row)) for call, row in study["budgets"])]:
            out = np.empty_like(p)
            for index, call in enumerate(calls):
                if budgets is None:
                    out[call] = today[call] if policy == "today" else p[call]
                elif policy == "average":
                    out[call] = average(today[call], p[call], *budgets)
                else:
                    out[call] = guard.serve(today[call], p[call], call_budget=budgets[0], row_budget=budgets[1]).probs
                if policy != "today" or update == next(iter(UPDATES)):
                    records.append({**key, **({"update": "none"} if policy == "today" else {}), "policy": policy, "call": index, "items": len(call),
                                    **measure(out[call], test_label[call], today[call])})
            served[policy] = out
        recall = {policy: np.array([(served[policy][test_label == c].argmax(1) == c).mean() for c in np.unique(test_label)])
                  for policy in ("today", "update", f"guard_{study['budgets'][study['main']][0]:g}")}
        before, after, guarded = recall.values()
        classes.append({**key, "classes": len(before), "largest_recall_drop_update": (before - after).max(),
                        "largest_recall_drop_guard": (before - guarded).max()})
    print(f"[{time.strftime('%H:%M:%S')}] {name} seed {seed}: {time.time() - started:.0f} s", flush=True)
    return records, classes


# --------------------------------------------------------------------------
# Tables
NUMBERS = ("loss", "accuracy", "worst_item", "items_over_half_nat", "lost_answers", "worst_labels_call", "worst_labels_item", "items", "call", "seed",
           "classes", "largest_recall_drop_update", "largest_recall_drop_guard")


def write(folder: Path, records: list[dict], classes: list[dict], study: dict, commit: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)

    def text(rows):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: format(v, ".7g") if isinstance(v, float) else v for k, v in row.items()} for row in rows)
        return stream.getvalue().encode()

    with open(folder / "calls.csv.gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        stream.write(text(records))
    (folder / "classes.csv").write_bytes(text(classes))
    (folder / "study.json").write_text(json.dumps(study, indent=2) + "\n")
    import sklearn
    (folder / "environment.json").write_text(json.dumps({
        "commit": commit, "machine": platform.machine(), "numpy": np.__version__, "platform": platform.platform(),
        "python": platform.python_version(), "scikit-learn": sklearn.__version__}, indent=1, sort_keys=True) + "\n")
    (folder / "TABLES.md").write_text(tables(*read(folder)))


def read(folder: Path):
    """The call records, the class records and the settings that ``write`` stored."""
    def rows(stream):
        return [{k: float(v) if k in NUMBERS else v for k, v in row.items()} for row in csv.DictReader(stream)]

    with gzip.open(folder / "calls.csv.gz", "rt", newline="") as calls, open(folder / "classes.csv", newline="") as classes:
        return rows(calls), rows(classes), json.loads((folder / "study.json").read_text())


class Summary:
    """Means over the items of a data set, first per seed and then over the seeds."""

    def __init__(self, calls: list[dict]):
        self.table = {}
        for r in calls:
            self.table.setdefault((r["dataset"], r["update"], r["policy"], int(r["seed"])), []).append(r)
        self.seeds = sorted({key[3] for key in self.table})
        self.datasets = [d for d in DATASETS if any(key[0] == d for key in self.table)]

    def per_seed(self, dataset: str, update: str, policy: str, key: str) -> np.ndarray:
        rows = [self.table[dataset, "none" if policy == "today" else update, policy, seed] for seed in self.seeds]
        if key in ("worst_item", "worst_labels_call", "worst_labels_item"):
            return np.array([max(r[key] for r in part) for part in rows])
        if key in ("items_over_half_nat", "lost_answers"):
            return np.array([sum(r[key] for r in part) / sum(r["items"] for r in part) for part in rows])
        return np.array([np.average([r[key] for r in part], weights=[r["items"] for r in part]) for part in rows])

    def change(self, dataset: str, update: str, policy: str, key: str = "accuracy") -> np.ndarray:
        """Difference to today's model, one value per seed."""
        return self.per_seed(dataset, update, policy, key) - self.per_seed(dataset, "none", "today", key)


def tables(calls: list[dict], classes: list[dict], study: dict) -> str:
    summary = Summary(calls)
    call, row = study["budgets"][study["main"]]
    main = f"guard_{call:g}"

    def line(*cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    text = ["# Tables", "", "Written by [`run.py`](../../experiments/guard_updates/run.py) from the records in this folder. Mean over "
            f"{len(summary.seeds)} seeds. Budgets of the guard and of the average: {call:g} nats per call of {study['call']} items and {row:g} per item."]
    for name in summary.datasets:
        today = {key: summary.per_seed(name, "none", "today", key).mean() for key in ("accuracy", "loss")}
        text += ["", f"## {DATASETS[name]}", "", f"Today's model: accuracy {today['accuracy']:.1%}, log-loss {today['loss']:.3f}. *Lost answers* are items "
                 "that today's model gets right and the served one wrong. The largest loss is that of a single item against today's model, and the last "
                 "two columns say by how much the worst labels could raise the loss of a call.", "",
                 line("Update", "Accuracy: update", "Guarded", "Average", "Log-loss: update", "Guarded", "Average", "Lost answers: update", "Guarded",
                      "Largest loss: update", "Guarded", "Worst labels: update", "Guarded"), "|---|" + "---:|" * 12]
        for update, words in UPDATES.items():
            def mean(policy, key):
                return summary.per_seed(name, update, policy, key).mean()

            def largest(policy, key):
                return summary.per_seed(name, update, policy, key).max()
            text.append(line(words, *(f"{mean(p, 'accuracy'):.1%}" for p in ("update", main, "average")),
                             *(f"{mean(p, 'loss'):.3f}" for p in ("update", main, "average")),
                             *(f"{mean(p, 'lost_answers'):.1%}" for p in ("update", main)), *(f"{largest(p, 'worst_item'):.2f}" for p in ("update", main)),
                             *("unlimited" if largest(p, "worst_labels_call") > 90 else f"{largest(p, 'worst_labels_call'):.3f}" for p in ("update", main))))
    text += ["", "## The budgets", "", "Change of the accuracy in points against today's model, for every pair of budgets (nats per call / nats per item).", "",
             line("Data", "Update", *(f"{c:g} / {r:g}" for c, r in study["budgets"]), "No guard"), "|---|---|" + "---:|" * (len(study["budgets"]) + 1)]
    for name in summary.datasets:
        for update, words in UPDATES.items():
            text.append(line(DATASETS[name], words, *(f"{100 * summary.change(name, update, policy).mean():+.1f}"
                                                      for policy in (*(f"guard_{c:g}" for c, _ in study["budgets"]), "update"))))
    text += ["", "## The class that loses most", "", "Fall of the recall, in points, of the class that is hurt most.", "",
             line("Update", *(f"{DATASETS[d]}: {who}" for d in summary.datasets for who in ("update", "guarded"))),
             "|---|" + "---:|" * (2 * len(summary.datasets))]
    for update, words in UPDATES.items():
        text.append(line(words, *(f"{100 * np.mean([c[key] for c in classes if c['dataset'] == d and c['update'] == update]):.0f}" for d in summary.datasets
                                  for key in ("largest_recall_drop_update", "largest_recall_drop_guard"))))
    return "\n".join(text) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/guard_updates")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/guard_updates")
    parser.add_argument("--download", action="store_true", help="fetch the public files (35 MB) that are missing")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, help="default: those of study.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--development", action="store_true", help="test on a part of the training data; the test part is not opened")
    parser.add_argument("--commit", default="unknown", help="written into the results")
    args = parser.parse_args(argv)
    study = json.loads(STUDY.read_text())
    fetch(args.data_root, args.datasets, args.download)
    jobs = [(name, seed, args.data_root, study, args.development) for seed in args.seeds or study["seeds"] for name in args.datasets]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            finished = list(pool.map(one_run, jobs))
    else:
        finished = [one_run(job) for job in jobs]
    results = args.out / "results"
    write(results, [r for records, _ in finished for r in records], [c for _, classes in finished for c in classes], study, args.commit)
    print((results / "TABLES.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
