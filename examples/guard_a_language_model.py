#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Put a fine-tuned language model behind today's, with a floor under every token.

    pip install transformers
    python examples/guard_a_language_model.py --today gpt2 --new path/to/your/gpt2 --text new_kind.txt old_kind.txt

For every text file this prints the perplexity of today's model, of the new one and of
the new one behind the guard, and the limit that holds for any text. Then the new model
continues a prompt behind the guard. The two models are folders or names on the Hugging
Face hub and must share one vocabulary. Both run for every token.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rtt import guard  # noqa: E402


@torch.no_grad()
def perplexities(today, new, ids: torch.Tensor, budget: float, block: int = 128) -> list[float]:
    """Of today's model, the new one and the guarded one, on one row of token numbers."""
    total, count = torch.zeros(3, dtype=torch.float64), 0
    for part in ids.unfold(0, block + 1, block) if len(ids) > block else ids[None]:
        p, q = (torch.softmax(model(part[None, :-1]).logits[0].double(), 1) for model in (today, new))
        served = guard.serve(p, q, call_budget=budget, row_budget=budget)          # one token is one call
        target = part[1:, None]
        total += torch.stack([-torch.log(x.gather(1, target)).sum() for x in (p, q, served.probs)]).cpu()
        count += len(target)
    return torch.exp(total / count).tolist()


def main(argv=None) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--today", required=True, help="the model that is in use")
    parser.add_argument("--new", required=True, help="the model that shall replace it")
    parser.add_argument("--text", nargs="+", type=Path, default=[], help="text files to measure on")
    parser.add_argument("--budget", type=float, default=0.1, help="nats per token; any text gets harder by a factor of at most exp(budget)")
    parser.add_argument("--limit", type=int, default=4096, help="use the first tokens of every file")
    parser.add_argument("--prompt", default="The")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    tokenizer = AutoTokenizer.from_pretrained(args.today)
    today, new = (AutoModelForCausalLM.from_pretrained(name).to(args.device).eval() for name in (args.today, args.new))
    if args.text:
        print(f"{'perplexity':24s}{'today':>10s}{'new':>10s}{'guarded':>10s}{'limit':>10s}")
    for path in args.text:
        ids = tokenizer(path.read_text(encoding="utf-8"), return_tensors="pt").input_ids[0, :args.limit].to(args.device)
        before, after, guarded = perplexities(today, new, ids, args.budget)
        print(f"{path.name[:23]:24s}{before:10.1f}{after:10.1f}{guarded:10.1f}{before * math.exp(args.budget):10.1f}")
    prompt = tokenizer(args.prompt, return_tensors="pt").to(args.device)
    out = new.generate(input_ids=prompt.input_ids, attention_mask=prompt.attention_mask, max_new_tokens=30, do_sample=False,
                       logits_processor=[guard.NextToken(today, budget=args.budget)])
    print("\nBehind the guard the new model writes:", tokenizer.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
