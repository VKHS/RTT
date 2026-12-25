#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""A language model learns a new kind of text, and the guard bounds what it can forget.

    python experiments/language_model/run.py --download --updates reviews speeches --seeds 1    # half an hour on one core
    python experiments/language_model/run.py --download --workers 2                             # everything

Today's model is a small transformer that is trained here, on Wikipedia articles and books.
Copies of it are fine-tuned on one new kind of text each: titles of papers, film reviews or
speeches. One more copy gets broken: its weights are rounded to 3 bits. The guard then puts
a floor under every next token, and all versions are compared on held-out text of all five
kinds. The records and tables go to OUT/results.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import csv
import gzip
import hashlib
import io
import json
import math
import multiprocessing
from pathlib import Path
import platform
import re
import sys
import time
import urllib.request
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rtt import guard  # noqa: E402
from rtt.datasets import arxiv_cs2019  # noqa: E402

STUDY = Path(__file__).with_name("study.json")
RAW = "https://raw.githubusercontent.com/"
WIKITEXT = RAW + "pytorch/examples/acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/data/wikitext-2/"
NLTK = RAW + "nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/"
TITLES, TITLES_DIGEST = arxiv_cs2019.FILES["metadata"]
FILES = {   # local name: (address, SHA-256)
    "wikitext2_train.txt": (WIKITEXT + "train.txt", "9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f"),
    "wikitext2_test.txt": (WIKITEXT + "test.txt", "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0"),
    "gutenberg.zip": (NLTK + "gutenberg.zip", "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"),
    "movie_reviews.zip": (NLTK + "movie_reviews.zip", "a41211ae685019137410268134db6a1a14428c89b671eb83056151a878539008"),
    "state_union.zip": (NLTK + "state_union.zip", "366c1dc82b2abf896f42b2ec50ba802a0141a29f75d29ca48a7a243ce5bfbe8d"),
    TITLES: (arxiv_cs2019.RELEASE + TITLES, TITLES_DIGEST),
}
TEXTS = {"wikipedia": "Wikipedia", "books": "Books", "titles": "Titles of papers", "reviews": "Film reviews", "speeches": "Speeches"}
UPDATES = {"titles": "fine-tuned on titles of papers", "reviews": "fine-tuned on film reviews", "speeches": "fine-tuned on speeches",
           "rounded": "weights rounded to 3 bits"}
HELD_OUT_BOOKS = ("austen-persuasion", "chesterton-thursday")


# --------------------------------------------------------------------------
# Text
def fetch(folder: Path, download: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, (address, digest) in FILES.items():
        path = folder / name
        if not path.exists():
            if not download:
                raise SystemExit(f"{path} is missing; add --download")
            urllib.request.urlretrieve(address, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{path} is not the expected file; delete it and run again")


def articles(text: str) -> list[str]:
    """WikiText-2 as ordinary text, without the sentences in which rare words were replaced."""
    found, lines = [], []
    for line in [*text.splitlines(), " = End = "]:
        line = line.strip()
        if re.fullmatch(r"= [^=].* =", line):
            whole = " ".join(lines)
            for pattern, by in ((r" @([-,.])@ ", r"\1"), (r" ([,.;:!?%)\]])", r"\1"), (r"([(\[$]) ", r"\1"),
                                (r" ('s|'t|'re|'ve|'ll|'d|'m|n't)\b", r"\1"), (r'" (.*?) "', r'"\1"')):
                whole = re.sub(pattern, by, whole)
            kept = " ".join(s for s in re.split(r"(?<=[.!?]) ", whole) if "<unk>" not in s)
            found += [kept] if len(kept) > 400 else []
            lines = []
        elif line and not line.startswith("="):
            lines.append(line)
    return found


def load(folder: Path) -> dict:
    """Training and held-out documents of every kind. Titles and speeches are split by date."""
    def documents(name):
        with zipfile.ZipFile(folder / f"{name}.zip") as archive:
            return {Path(n).stem: re.sub(r"\s+", " ", archive.read(n).decode("latin-1")).strip()
                    for n in sorted(archive.namelist()) if n.endswith(".txt")}
    books = {k: v for k, v in documents("gutenberg").items() if k != "bible-kjv"}
    speeches, reviews = list(documents("state_union").values()), documents("movie_reviews")
    late = {k for k in reviews if re.match(r"cv9\d\d", k)}
    titles = {"18": [], "19": []}
    with gzip.open(folder / TITLES, "rt", encoding="utf-8") as stream:
        for line in stream:
            paper = json.loads(line)
            if (paper["id"] or "")[:2] in titles and "." in paper["id"] and paper["title"]:
                titles[paper["id"][:2]].append(re.sub(r"\s+", " ", paper["title"]).strip())
    return {"train": {"wikipedia": articles((folder / "wikitext2_train.txt").read_text(encoding="utf-8")),
                      "books": [v[i:i + 4000] for k, v in books.items() if k not in HELD_OUT_BOOKS for i in range(0, len(v), 4000)],
                      "titles": titles["18"], "reviews": [v for k, v in reviews.items() if k not in late], "speeches": speeches[:-12]},
            "test": {"wikipedia": articles((folder / "wikitext2_test.txt").read_text(encoding="utf-8")),
                     "books": [books[k] for k in HELD_OUT_BOOKS], "titles": titles["19"],
                     "reviews": [reviews[k] for k in sorted(late)], "speeches": speeches[-12:]}}


def tokenizer(documents: list[str], size: int):
    """Byte-pair encoding, learned from today's training text only. Token 0 ends a document."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.train_from_iterator(documents, trainers.BpeTrainer(vocab_size=size, special_tokens=["<|end|>"], show_progress=False,
                                                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok


def encode(tok, documents: list[str], generator, limit: int) -> torch.Tensor:
    """The documents in random order as one row of at most ``limit`` tokens."""
    parts, total = [], 0
    for index in generator.permutation(len(documents)):
        parts.append(tok.encode(documents[index]).ids + [0])
        total += len(parts[-1])
        if total >= limit:
            break
    return torch.tensor(np.concatenate(parts)[:limit])


def sample(tok, documents: list[str], blocks: int, context: int) -> torch.Tensor:
    """Random blocks of held-out text, the same ones in every training run."""
    generator = np.random.default_rng(0)
    ids = encode(tok, documents, generator, 200_000)
    starts = generator.choice((len(ids) - 1) // context, blocks, replace=False) * context
    return torch.stack([ids[s:s + context + 1] for s in np.sort(starts)])


# --------------------------------------------------------------------------
# Model
class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads, self.before, self.between = heads, nn.LayerNorm(width), nn.LayerNorm(width)
        self.attend, self.join = nn.Linear(width, 3 * width, bias=False), nn.Linear(width, width, bias=False)
        self.think = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        query, key, value = (z.unflatten(2, (self.heads, -1)).transpose(1, 2) for z in self.attend(self.before(x)).chunk(3, 2))
        x = x + self.join(F.scaled_dot_product_attention(query, key, value, is_causal=True).transpose(1, 2).flatten(2))
        return x + self.think(self.between(x))


class Transformer(nn.Module):
    def __init__(self, vocabulary: int, width: int, layers: int, heads: int, context: int):
        super().__init__()
        self.token, self.position = nn.Embedding(vocabulary, width), nn.Embedding(context, width)
        self.blocks, self.norm = nn.ModuleList(Block(width, heads) for _ in range(layers)), nn.LayerNorm(width)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, 0, 0.02)

    def forward(self, ids):
        x = self.token(ids) + self.position.weight[:ids.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.token.weight.T


def train(model: Transformer, ids: torch.Tensor, steps: int, batch: int, rate: float, generator: torch.Generator) -> Transformer:
    """AdamW with a warm-up and a cosine, on blocks of the text in random order."""
    context = model.position.num_embeddings
    optimizer = torch.optim.AdamW(model.parameters(), rate, betas=(0.9, 0.98), weight_decay=0.05)
    order = torch.empty(0, dtype=torch.long)
    for step in range(steps):
        if len(order) < batch:
            order = torch.cat([order, torch.randperm((len(ids) - 1) // context, generator=generator)])
        starts, order = order[:batch] * context, order[batch:]
        block = torch.stack([ids[s:s + context + 1] for s in starts])
        for group in optimizer.param_groups:
            group["lr"] = rate * min(1, 20 * (step + 1) / steps) * (0.51 + 0.49 * math.cos(math.pi * step / steps))
        loss = F.cross_entropy(model(block[:, :-1]).flatten(0, 1), block[:, 1:].flatten())
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return model


def rounded(model: Transformer, bits: int = 3) -> Transformer:
    """Every weight matrix on a grid of ``2 ** bits`` values between its extremes."""
    model = copy.deepcopy(model)
    with torch.no_grad():
        for weight in model.parameters():
            low, step = weight.min(), (weight.max() - weight.min()) / (2 ** bits - 1)
            weight.copy_(low + step * ((weight - low) / step).round())
    return model


# --------------------------------------------------------------------------
# Serving
def guarded_losses(p: torch.Tensor, q: torch.Tensor, target: torch.Tensor, budgets) -> list[torch.Tensor]:
    """Loss of the true tokens behind the guard, for several budgets at once.

    For a single row the guard serves ``max(p, q / rho) / exp(h)``, with ``rho`` such that this sums to one.
    """
    ratio, order = torch.sort(q / p, dim=1)
    below = F.pad(p.gather(1, order).cumsum(1), (1, 0))[:, :-1]              # today's mass of the tokens with a smaller ratio
    above = q.gather(1, order).flip(1).cumsum(1).flip(1)                     # the update's mass of the others
    total = below + above / ratio                                            # the sum of the maximum at rho = ratio
    row, found = torch.arange(len(target)), []
    for h in budgets:
        k = (total > math.exp(h)).sum(1, keepdim=True)
        rho = above.gather(1, k).squeeze(1) / (math.exp(h) - below.gather(1, k).squeeze(1))
        found.append(h - torch.log(torch.maximum(p[row, target], q[row, target] / rho)))
    return found


@torch.no_grad()
def measure(today: Transformer, new: Transformer, blocks: torch.Tensor, study: dict) -> list[dict]:
    """Mean loss per token for every block of the text and every policy."""
    main, records = study["main"], []
    for index, block in enumerate(blocks):
        target, row = block[1:], torch.arange(len(block) - 1)
        p, q = (F.softmax(model(block[None, :-1])[0].double(), 1).clamp_min(1e-30) for model in (today, new))
        served = guard.serve(p, q, call_budget=main, row_budget=main)                # one token is one call
        losses = guarded_losses(p, q, target, study["budgets"])
        behind = -torch.log(served.probs[row, target])
        if served.fallback or float((behind - losses[study["budgets"].index(main)]).abs().max()) > 1e-6:
            raise RuntimeError("the guard and its formula for a single row disagree")
        records.append({"block": index, "today": -torch.log(p[row, target]).mean(), "new": -torch.log(q[row, target]).mean(),
                        **{f"guard_{h:g}": loss.mean() for h, loss in zip(study["budgets"], losses)}, f"guard_{main:g}": behind.mean(),
                        **{f"average_{h:g}": -torch.log(math.exp(-h) * p[row, target] + (1 - math.exp(-h)) * q[row, target]).mean()
                           for h in study["budgets"]},
                        "worst_token_new": torch.log(p / q).max(), "worst_token_guard": served.row_damage.max()})
    return [{key: value if key == "block" else float(value) for key, value in r.items()} for r in records]


def one_run(job) -> list[dict]:
    """One seed: train today's model, make the updates, serve all texts."""
    seed, documents, updates, study, folder = job
    torch.set_num_threads(1)
    context, started = study["model"]["context"], time.time()

    def log(what):
        print(f"[{time.strftime('%H:%M:%S')}] seed {seed}: {what} after {time.time() - started:.0f} s", flush=True)

    known = documents["train"]["wikipedia"] + documents["train"]["books"]
    tok = tokenizer(known, study["model"]["vocabulary"])
    test = {name: sample(tok, documents["test"][name], study["blocks"], context) for name in TEXTS}
    generator, order = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
    torch.manual_seed(seed)

    def text_for(part, documents):
        return encode(tok, documents, order, study[part]["steps"] * study[part]["batch"] * context + 1)

    today = Transformer(**{**study["model"], "vocabulary": tok.get_vocab_size()})
    train(today, text_for("today", known), **study["today"], generator=generator)
    log("today's model trained")
    records = []
    for update in updates:
        new = rounded(today) if update == "rounded" else train(copy.deepcopy(today), text_for("update", documents["train"][update]),
                                                               **study["update"], generator=generator)
        for text in TEXTS:
            records += [{"seed": seed, "update": update, "text": text, **r} for r in measure(today, new, test[text], study)]
        log(f"update '{update}' served")
    if folder:
        torch.save({"model": study["model"], "today": today.state_dict()}, folder / f"today_seed{seed}.pt")
        tok.save(str(folder / "tokenizer.json"))
    return records


# --------------------------------------------------------------------------
# Tables
def write(folder: Path, records: list[dict], study: dict, commit: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: format(v, ".7g") if isinstance(v, float) else v for k, v in row.items()} for row in records)
    with open(folder / "blocks.csv.gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed:
        packed.write(stream.getvalue().encode())
    (folder / "study.json").write_text(json.dumps(study, indent=2) + "\n")
    import tokenizers
    (folder / "environment.json").write_text(json.dumps({
        "commit": commit, "machine": platform.machine(), "numpy": np.__version__, "platform": platform.platform(), "python": platform.python_version(),
        "tokenizers": tokenizers.__version__, "torch": torch.__version__}, indent=1, sort_keys=True) + "\n")
    (folder / "TABLES.md").write_text(tables(*read(folder)))


def read(folder: Path):
    """The records and the settings that ``write`` stored."""
    with gzip.open(folder / "blocks.csv.gz", "rt", newline="") as stream:
        records = [{k: v if k in ("update", "text") else float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    return records, json.loads((folder / "study.json").read_text())


class Summary:
    """Losses per token, one value for every seed."""

    def __init__(self, records: list[dict]):
        self.table = {}
        for r in records:
            self.table.setdefault((r["update"], r["text"], int(r["seed"])), []).append(r)
        self.seeds = sorted({key[2] for key in self.table})
        self.updates = [u for u in UPDATES if any(key[0] == u for key in self.table)]

    def loss(self, update: str, text: str, policy: str) -> np.ndarray:
        return np.array([np.mean([r[policy] for r in self.table[update, text, seed]]) for seed in self.seeds])

    def change(self, update: str, text: str, policy: str) -> np.ndarray:
        """Difference to today's model in nats per token; its exponential is the factor between the perplexities."""
        return self.loss(update, text, policy) - self.loss(update, text, "today")

    def kept(self, update: str, policy: str) -> np.ndarray:
        """Share of the update's gain on its own kind of text."""
        return self.change(update, update, policy) / self.change(update, update, "new")

    def largest(self, update: str, text: str, key: str) -> float:
        return max(r[key] for seed in self.seeds for r in self.table[update, text, seed])


def tables(records: list[dict], study: dict) -> str:
    summary, main = Summary(records), study["main"]
    learned = [u for u in summary.updates if u != "rounded"]

    def line(*cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    def percent(change):
        return f"{100 * (math.exp(change.mean()) - 1):+.1f}%"

    tokens = study["blocks"] * study["model"]["context"]
    text = ["# Tables", "", f"Written by [`run.py`](../../experiments/language_model/run.py) from the records in this folder. {len(summary.seeds)} training runs, "
            f"{tokens:,} held-out tokens of every kind of text in each. The perplexity of several runs is the exponential of the mean loss. The guard and the "
            f"average have a budget of {main:g} nats for every token, so the perplexity of any text can rise by at most {100 * (math.exp(main) - 1):.1f}%."]
    for update in summary.updates:
        text += ["", f"## The update: {UPDATES[update]}", "",
                 line("Held-out text", "Perplexity today", "Update", "Guarded", "Average", "Update", "Guarded", "Average", "Worst token: update", "Guarded"),
                 "|---|" + "---:|" * 9]
        for name, words in TEXTS.items():
            policies = ("new", f"guard_{main:g}", f"average_{main:g}")
            text.append(line(f"**{words}**" if name == update else words,
                             *(f"{math.exp(summary.loss(update, name, p).mean()):,.0f}" for p in ("today", *policies)),
                             *(percent(summary.change(update, name, p)) for p in policies),
                             *(f"{summary.largest(update, name, k):.2f}" for k in ("worst_token_new", "worst_token_guard"))))
    text += ["", "*Worst token* is the largest loss increase in nats that any token could cause at any place, whatever comes next in the text.",
             "", "## The budget", "", "Share of the update's gain in log-loss that is kept on the new kind of text, and the largest rise of the perplexity on the four others.", "",
             line("Budget, nats per token", "Limit for any text", *(f"{TEXTS[u]}: {who}" for u in learned for who in ("guard", "average")), "Largest rise elsewhere, guard"),
             "|---:|" + "---:|" * (2 + 2 * len(learned))]
    for h in study["budgets"]:
        elsewhere = max(summary.change(u, t, f"guard_{h:g}").mean() for u in learned for t in TEXTS if t != u) if learned else 0.0
        text.append(line(f"{h:g}", f"+{100 * (math.exp(h) - 1):.1f}%", *(f"{summary.kept(u, f'{who}_{h:g}').mean():.0%}" for u in learned for who in ("guard", "average")),
                         f"{100 * (math.exp(elsewhere) - 1):+.1f}%"))
    text += ["", "## The training runs", "", f"Change of the perplexity in every run, for the update and behind the guard at {main:g}.", "",
             line("Update", "Held-out text", *(f"Run {seed}: {who}" for seed in summary.seeds for who in ("update", "guarded"))), "|---|---|" + "---:|" * (2 * len(summary.seeds))]
    for update in summary.updates:
        for name, words in TEXTS.items():
            both = [summary.change(update, name, policy) for policy in ("new", f"guard_{main:g}")]
            text.append(line(UPDATES[update], words, *(percent(change[i:i + 1]) for i in range(len(summary.seeds)) for change in both)))
    return "\n".join(text) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/language_model")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/language_model")
    parser.add_argument("--download", action="store_true", help="fetch the public files (250 MB) that are missing")
    parser.add_argument("--updates", nargs="+", default=list(UPDATES), choices=list(UPDATES))
    parser.add_argument("--seeds", nargs="+", type=int, help="default: those of study.json")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--commit", default="unknown", help="written into the results")
    args = parser.parse_args(argv)
    study = json.loads(STUDY.read_text())
    fetch(args.data_root, args.download)
    documents = load(args.data_root)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, documents, args.updates, study, args.out) for seed in args.seeds or study["seeds"]]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            finished = list(pool.map(one_run, jobs))
    else:
        finished = [one_run(job) for job in jobs]
    write(args.out / "results", [r for records in finished for r in records], study, args.commit)
    print((args.out / "results/TABLES.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
