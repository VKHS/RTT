# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The guard inside Hugging Face transformers, with two small models that are made on the spot."""
import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import guard_a_language_model as example  # noqa: E402

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    from tokenizers import Tokenizer, models as kinds, pre_tokenizers
    folder = tmp_path_factory.mktemp("models")
    words = [f"w{i}" for i in range(60)]
    text = Tokenizer(kinds.WordLevel({w: i for i, w in enumerate(["<end>", *words])}, unk_token="<end>"))
    text.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=text, eos_token="<end>", pad_token="<end>")
    settings = transformers.GPT2Config(vocab_size=61, n_positions=160, n_embd=32, n_layer=1, n_head=2, bos_token_id=0, eos_token_id=0)
    for seed, name in enumerate(("today", "new")):
        torch.manual_seed(seed)
        model = transformers.GPT2LMHeadModel(settings)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.mul_(4)                                    # confident, and of different opinions
        model.save_pretrained(folder / name)
        tokenizer.save_pretrained(folder / name)
    (folder / "text.txt").write_text(" ".join(words[i * 7 % 60] for i in range(200)))
    return folder


def test_every_generated_token_keeps_its_floor(models):
    today, new = (transformers.AutoModelForCausalLM.from_pretrained(models / name).eval() for name in ("today", "new"))
    out = new.generate(torch.randint(1, 61, (3, 4)), max_new_tokens=10, do_sample=False, pad_token_id=0, eos_token_id=None, output_scores=True,
                       return_dict_in_generate=True, logits_processor=[example.guard.NextToken(today, budget=0.1)])
    with torch.no_grad():
        before, alone = (torch.log_softmax(model(out.sequences).logits, -1)[:, 3:-1] for model in (today, new))
    after = torch.stack(out.scores, 1)
    assert after.shape == before.shape and torch.allclose(after.exp().sum(-1), torch.ones(3, 10), atol=1e-5)
    assert float((before - after).max()) <= 0.1 + 1e-4 < 1 < float((before - alone).max())


def test_example_reports_a_perplexity_below_its_limit(models, capsys):
    example.main(["--today", str(models / "today"), "--new", str(models / "new"), "--text", str(models / "text.txt"), "--prompt", "w3 w4", "--device", "cpu"])
    lines = capsys.readouterr().out.splitlines()
    before, after, guarded, limit = map(float, lines[1].split()[1:])
    assert guarded <= limit + 0.1 and math.isclose(limit, before * math.exp(0.1), rel_tol=0.01) and after > limit
    assert "w3 w4" in lines[-1]
