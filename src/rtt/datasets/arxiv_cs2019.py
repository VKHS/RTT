# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""arXiv computer-science citation graph with real submission years (to March 2019).

Built from the dataset snapshot that Clement, Bierbaum, O'Keeffe and Alemi
released with "On the Use of ArXiv as a Dataset" (arXiv:1905.00075). The two
release files hold paper metadata (title, categories, dated identifier) and the
citations between arXiv papers.

This is an additional real, temporal graph. It is not ogbn-arxiv: the papers,
features, label set, size and snapshot date all differ, so its numbers are not
comparable with tables that report ogbn-arxiv.

Construction, fixed before any model was fitted:

1. Keep papers whose primary category is ``cs.*``; the class is that category.
2. Link two papers when either cites the other.
3. Alternate two reductions until neither removes a paper: keep the k-core
   (``k = 5``) and drop classes with fewer than ``min_class`` papers.
4. The year comes from the arXiv identifier (``YYMM.nnnnn`` or ``cs/YYMMnnn``).
5. Features are the first ``dim`` singular directions of title TF-IDF. The
   vocabulary, the document frequencies and the directions are fitted on
   ``cs.*`` titles up to ``fit_year`` only.

Split: train up to ``fit_year`` (2016), validation the next year, test after it.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import urllib.request

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

from .common import DatasetBundle, DatasetError, options_dict, standardize_train

RELEASE = "https://github.com/mattbierbaum/arxiv-public-datasets/releases/download/v0.2.0/"
FILES = {
    "metadata": ("arxiv-metadata-hash-abstracts-v0.2.0-2019-03-01.json.gz",
                 "3336218d417d52d0d229d2787855ef39390b3c732cb1bb11bb47e9f595001db3"),
    "references": ("internal-references-v0.2.0-2019-03-01.json.gz",
                   "f70eef927c61aa315ab494cbe18b83d933a9bcdd42aa28b16c2534043b3b9f99"),
}
CACHE = "arxiv_{archive}2019_k{k}_c{min_class}_d{dim}_y{fit_year}.npz"
_NEW_ID = re.compile(r"^(\d{2})(\d{2})\.\d+")
_OLD_ID = re.compile(r"/(\d{2})(\d{2})\d+")
_WORD = re.compile(r"[a-z][a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by can do for from has have how in into is it its new of on or our "
    "over that the their this to toward towards using via was we what when with without".split())


def year_of(identifier: str) -> int:
    """Submission year encoded in an arXiv identifier."""
    match = _NEW_ID.match(identifier)
    if match:
        return 2000 + int(match.group(1))
    match = _OLD_ID.search(identifier)
    if match is None:
        raise DatasetError(f"Unrecognised arXiv identifier: {identifier!r}")
    two = int(match.group(1))
    return (1900 if two > 50 else 2000) + two


def tokens(title: str) -> list[str]:
    """Lower-case title words of at least two characters, plus adjacent pairs."""
    words = [w for w in _WORD.findall(title.lower()) if w not in _STOP]
    return words + [a + "_" + b for a, b in zip(words, words[1:])]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(root, download: bool = False) -> dict[str, Path]:
    """Return the two verified release files, downloading them when allowed."""
    root = Path(root)
    found = {}
    for key, (name, expected) in FILES.items():
        path = root / name
        if not path.is_file():
            if not download:
                raise DatasetError(f"Missing {path}; enable the download or fetch it from {RELEASE}{name}")
            root.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".part")
            urllib.request.urlretrieve(RELEASE + name, partial)
            partial.replace(path)
        actual = _sha256(path)
        if actual != expected:
            raise DatasetError(f"{path} has SHA-256 {actual}; the registered release file has {expected}")
        found[key] = path
    return found


def read_papers(path: Path, archive: str = "cs"):
    """Papers whose primary category belongs to one archive of arXiv, such as ``cs`` or ``math``."""
    ids, titles, labels, years = [], [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            categories = " ".join(row["categories"]).split()
            if categories and categories[0].startswith(archive + "."):
                ids.append(row["id"])
                titles.append(row["title"])
                labels.append(categories[0])
                years.append(year_of(row["id"]))
    return ids, titles, np.asarray(labels), np.asarray(years, dtype=np.int64)


def read_edges(path: Path, ids) -> np.ndarray:
    index = {identifier: i for i, identifier in enumerate(ids)}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        references = json.load(stream)
    pairs = set()
    for source, targets in references.items():
        i = index.get(source)
        if i is None:
            continue
        for target in targets:
            j = index.get(target)
            if j is not None and j != i:
                pairs.add((min(i, j), max(i, j)))
    if not pairs:
        raise DatasetError("No citation joins two papers of this archive")
    return np.asarray(sorted(pairs), dtype=np.int64)


def reduce_graph(edges: np.ndarray, labels: np.ndarray, k: int, min_class: int) -> np.ndarray:
    """Papers left after alternating the k-core and the class-size rule to a fixed point."""
    n = len(labels)
    keep = np.ones(n, dtype=bool)
    while True:
        inside = keep[edges[:, 0]] & keep[edges[:, 1]]
        degree = np.bincount(edges[inside].ravel(), minlength=n)
        following = keep & (degree >= k)
        names, inverse = np.unique(labels, return_inverse=True)
        sizes = np.bincount(inverse[following], minlength=len(names))
        following &= sizes[inverse] >= min_class
        if np.array_equal(following, keep):
            return np.flatnonzero(keep)
        keep = following
        if not keep.any():
            raise DatasetError("The k-core and class-size rules leave no papers")


def title_features(titles, fit_mask: np.ndarray, rows: np.ndarray, dim: int, min_df: int = 5) -> np.ndarray:
    """Title TF-IDF projected on singular directions; everything is fitted on ``fit_mask``."""
    documents = [tokens(title) for title in titles]
    frequency: dict[str, int] = {}
    for i in np.flatnonzero(fit_mask):
        for word in set(documents[i]):
            frequency[word] = frequency.get(word, 0) + 1
    vocabulary = {word: j for j, word in enumerate(sorted(w for w, c in frequency.items() if c >= min_df))}
    n_fit = int(fit_mask.sum())
    idf = np.zeros(len(vocabulary))
    for word, j in vocabulary.items():
        idf[j] = math.log((1.0 + n_fit) / (1.0 + frequency[word])) + 1.0

    def matrix(indices):
        r, c, v = [], [], []
        for position, i in enumerate(indices):
            counts: dict[int, int] = {}
            for word in documents[i]:
                j = vocabulary.get(word)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            for j, count in counts.items():
                r.append(position)
                c.append(j)
                v.append((1.0 + math.log(count)) * idf[j])
        x = sp.csr_matrix((v, (r, c)), shape=(len(indices), len(vocabulary)), dtype=np.float64)
        norm = np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel())
        return sp.diags(1.0 / np.maximum(norm, 1e-12)) @ x

    fitted = matrix(np.flatnonzero(fit_mask))
    start = np.random.default_rng(20190301).standard_normal(min(fitted.shape))
    _, values, directions = svds(fitted, k=dim, v0=start, tol=1e-8)
    order = np.argsort(-values)
    directions = directions[order]
    # Fix the arbitrary sign of every direction, so a rebuild gives the same features.
    peak = np.abs(directions).argmax(1)
    directions *= np.sign(directions[np.arange(dim), peak])[:, None]
    return np.asarray(matrix(rows) @ directions.T, dtype=np.float32)


def build(root, *, k: int = 5, min_class: int = 100, dim: int = 128, fit_year: int = 2016, archive: str = "cs",
          download: bool = False) -> dict[str, np.ndarray]:
    """Build the reduced graph from the release files (about one minute)."""
    files = fetch(root, download)
    ids, titles, labels, years = read_papers(files["metadata"], archive)
    edges = read_edges(files["references"], ids)
    keep = reduce_graph(edges, labels, k, min_class)
    position = np.full(len(ids), -1, dtype=np.int64)
    position[keep] = np.arange(len(keep))
    inside = (position[edges] >= 0).all(1)
    classes, y = np.unique(labels[keep], return_inverse=True)
    return {
        "x": title_features(titles, years <= fit_year, keep, dim),
        "y": y.astype(np.int64),
        "year": years[keep],
        "edge_index": position[edges[inside]].T,
        "classes": classes.astype(str),
        "arxiv_ids": np.asarray(ids)[keep].astype(str),
    }


def load(root, options=None, download=False):
    options = options_dict(options)
    settings = {"k": int(options.get("k", 5)), "min_class": int(options.get("min_class", 100)),
                "dim": int(options.get("dim", 128)), "fit_year": int(options.get("fit_year", 2016)),
                "archive": str(options.get("archive", "cs"))}
    if not re.fullmatch(r"[a-z\-]+", settings["archive"]):
        raise DatasetError(f"archive must be the name of an arXiv archive, not {settings['archive']!r}")
    cache = Path(root) / CACHE.format(**settings)
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in stored.files}
    else:
        arrays = build(root, download=download, **settings)
        cache.parent.mkdir(parents=True, exist_ok=True)
        partial = cache.with_name(cache.stem + ".part.npz")
        np.savez_compressed(partial, **arrays)
        partial.replace(cache)
    year, fit_year = arrays["year"], settings["fit_year"]
    bundle = DatasetBundle(
        "arxiv_cs2019", "node", arrays["y"],
        {"train": np.flatnonzero(year <= fit_year), "valid": np.flatnonzero(year == fit_year + 1),
         "test": np.flatnonzero(year > fit_year + 1)},
        len(arrays["classes"]), x=arrays["x"], edge_index=arrays["edge_index"], year=year,
        metadata={"source": RELEASE, "reference": "https://arxiv.org/abs/1905.00075",
                  "files": {name: digest for name, digest in FILES.values()},
                  "classes": arrays["classes"].tolist(), "construction": settings,
                  "split": f"train<= {fit_year}, valid={fit_year + 1}, test>={fit_year + 2}",
                  "directed": False, "metric": "accuracy", "is_ogbn_arxiv": False})
    return standardize_train(bundle.validate(), options.get("standardize", True))
