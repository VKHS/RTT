# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The arXiv citation-graph builder on a small hand-made release."""
import gzip
import json

import numpy as np
import pytest

from rtt.datasets import DatasetError, arxiv_cs2019 as builder


def test_years_and_tokens():
    assert builder.year_of("0704.0001") == 2007 and builder.year_of("1903.12345") == 2019
    assert builder.year_of("cs/9901001") == 1999 and builder.year_of("cs/0112017") == 2001
    with pytest.raises(DatasetError):
        builder.year_of("not-an-id")
    assert builder.tokens("The Graph Networks, for graphs") == ["graph", "networks", "graphs", "graph_networks", "networks_graphs"]


def test_reduction_reaches_a_joint_fixed_point():
    # A 4-clique of one class with a pendant triangle of another class.
    edges = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3], [3, 4], [4, 5], [4, 6], [5, 6]])
    labels = np.array(["a", "a", "a", "a", "b", "b", "b"])
    np.testing.assert_array_equal(builder.reduce_graph(edges, labels, 3, 2), [0, 1, 2, 3])
    np.testing.assert_array_equal(builder.reduce_graph(edges, labels, 2, 3), np.arange(7))
    np.testing.assert_array_equal(builder.reduce_graph(edges, labels, 2, 4), [0, 1, 2, 3])
    with pytest.raises(DatasetError):
        builder.reduce_graph(edges, labels, 4, 1)


@pytest.mark.parametrize("archive", ["cs", "math"])
def test_build_uses_only_past_titles_for_features(tmp_path, monkeypatch, archive):
    rng = np.random.default_rng(0)
    first, second = f"{archive}.LG", f"{archive}.CL"
    words = {first: ["learning", "gradient", "networks", "deep"], second: ["language", "translation", "parsing", "text"]}
    papers, references = [], {}
    for i in range(120):
        label = first if i % 2 else second
        year = [15, 16, 17, 18][i % 4 if i % 2 else (i // 2) % 4]
        papers.append({"id": f"{year}01.{i:05d}", "title": " ".join(rng.choice(words[label], 3)) + (" futureword" if year > 16 else ""),
                       "categories": [f"{label} stat.ML"]})
    papers.append({"id": "1601.99999", "title": "gradient physics", "categories": [f"hep-th {first}"]})
    ids = [p["id"] for p in papers]
    for i in range(120):
        references[ids[i]] = [ids[(i + step) % 120] for step in (2, 4)] + ["1601.99999", "missing"]
    files = {}
    for key, (name, _) in builder.FILES.items():
        with gzip.open(tmp_path / name, "wt") as stream:
            if key == "metadata":
                stream.writelines(json.dumps(p) + "\n" for p in papers)
            else:
                json.dump(references, stream)
        files[key] = (name, builder._sha256(tmp_path / name))
    with pytest.raises(DatasetError, match="SHA-256"):
        builder.fetch(tmp_path)                                        # not the registered release files
    monkeypatch.setattr(builder, "FILES", files)
    options = {"k": 4, "min_class": 10, "dim": 4, "archive": archive}
    bundle = builder.load(tmp_path, options)
    assert bundle.n == 120 and bundle.num_classes == 2 and bundle.metadata["is_ogbn_arxiv"] is False
    assert set(bundle.year[bundle.splits["train"]]) == {2015, 2016}
    assert set(bundle.year[bundle.splits["valid"]]) == {2017} and set(bundle.year[bundle.splits["test"]]) == {2018}
    assert bundle.fingerprint() == builder.load(tmp_path, options).fingerprint()     # cache and rebuild agree
    # A word that first appears after the fitting years has no direction in the features.
    raw = builder.build(tmp_path, **options)
    _, titles, _, years = builder.read_papers(tmp_path / files["metadata"][0], archive)
    stripped = [t.replace(" futureword", "") for t in titles]
    other = builder.title_features(stripped, years <= 2016, np.arange(120), 4)
    np.testing.assert_allclose(raw["x"], other, atol=1e-6)
    with pytest.raises(DatasetError, match="archive"):
        builder.load(tmp_path, {**options, "archive": "../cs"})
