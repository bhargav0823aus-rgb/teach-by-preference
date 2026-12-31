"""Make pairs, train with DPO at several strengths, and check what changed and what broke."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from .base import stories, tokenizer
from .dpo import dpo_loss, log_chance
from .model import GPT
from .pairs import make_pairs, write
from .rule import HAPPY, SAD, cheerfulness, other_happy_words, words_in

START, LENGTH = 24, 100


def load_base(device):
    saved = torch.load("artifacts/base.pt", map_location=device)
    model = GPT(**{**saved["settings"], "drop": 0.0}).to(device)
    model.load_state_dict(saved["state"])
    return model


def beginnings(tok, texts, n, device):
    rows = [ids[:START] for ids in (tok.encode(t[:400]) for t in texts[: 2 * n]) if len(ids) >= START]
    return torch.tensor(rows[:n], device=device)


@torch.no_grad()
def chances(model, ids):
    """The log chance of each continuation, 64 texts at a time."""
    return torch.cat([log_chance(model, x, START, torch.ones_like(x)) for x in ids.split(64)])


def groups(ids, n=4):
    return [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]


def repeated(ids):
    """Share of four-piece groups that the same story has already used."""
    g = groups(ids)
    return 1 - len(set(g)) / len(g)


def variety(stories_):
    """Of all four-piece groups in all stories, how many are different? Low means that every story has become the same."""
    g = [x for ids in stories_ for x in groups(ids)]
    return len(set(g)) / len(g)


@torch.no_grad()
def judge(model, base, tok, starts, seed=0):
    """Write one story for each start, and measure cheerfulness, repetition, variety, and how odd the text looks to the starting model."""
    ids = write(model, starts, LENGTH, torch.Generator(starts.device).manual_seed(seed))
    texts = [tok.decode(r[START:].tolist()) for r in ids]
    words, average = [words_in(t) for t in texts], lambda values: round(sum(values) / len(texts), 4)
    return {"cheerfulness": average(map(cheerfulness, texts)), "happy_words_not_on_the_list": average(map(other_happy_words, texts)),
            "perplexity_for_the_base_model": round(math.exp(-chances(base, ids).mean().item() / LENGTH), 2),
            "repeated": average(repeated(r[START:].tolist()) for r in ids), "variety": round(variety(ids[:200, START:].tolist()), 4),
            "stories_with_a_happy_word": average(bool(w & HAPPY) for w in words), "stories_with_a_sad_word": average(bool(w & SAD) for w in words)}, texts


def teach(base, better, worse, beta, rounds, rate, check, size=16, seed=0):
    """Returns the new model. check(model, step) is called a few times along the way."""
    model, order = copy.deepcopy(base), torch.Generator().manual_seed(seed)
    step, t, every = torch.optim.AdamW(model.parameters(), rate, weight_decay=0.0), 0, max(1, rounds * (len(better) // size) // 5)
    refs = [chances(base, x) for x in (better, worse)]  # the reference never changes, so work out its answers once
    for _ in range(rounds):
        for pick in torch.randperm(len(better), generator=order).split(size):
            if len(pick) < size:
                continue
            both = torch.cat((better[pick], worse[pick]))
            with torch.autocast(both.device.type, torch.bfloat16, enabled=both.device.type == "cuda"):
                win, lose = log_chance(model, both, START, torch.ones_like(both)).chunk(2)
            loss, _ = dpo_loss(win, lose, refs[0][pick], refs[1][pick], beta)
            step.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            step.step()
            t += 1
            if t % every == 0:
                check(model, t)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--starts", type=int, default=4000)
    p.add_argument("--rounds", type=int, default=2)
    a = p.parse_args()
    device, begin = "cuda" if torch.cuda.is_available() else "cpu", time.time()
    train, test = stories()
    tok, base = tokenizer(train), load_base(device)
    better, worse = make_pairs(base, tok, beginnings(tok, train, a.starts, device), LENGTH, torch.Generator(device).manual_seed(0))
    points = [[cheerfulness(tok.decode(r[START:].tolist())) for r in x] for x in (better, worse)]
    print(f"{len(better)} pairs from {a.starts} beginnings, {time.time() - begin:.0f}s", flush=True)
    starts = beginnings(tok, test, 400, device)
    first, base_texts = judge(base, base, tok, starts)
    report = {"beginnings": a.starts, "pairs": len(better), "average_cheerfulness_of_pairs": [round(sum(x) / len(x), 2) for x in points], "test_beginnings": len(starts),
              "before": first, "after": {}}
    print("before", first, flush=True)
    examples = {"beginning": [tok.decode(s.tolist()) for s in starts[:12]], "before": base_texts[:12]}
    Path("results").mkdir(exist_ok=True)
    for beta in (5.0, 0.5, 0.1, 0.02):
        path = [{"step": 0, **first}]

        def check(model, t):
            path.append({"step": t, **judge(model, base, tok, starts[:200])[0]})
            print(f"beta {beta}", path[-1], flush=True)

        model = teach(base, better, worse, beta, a.rounds, 2e-5, check)
        after, texts = judge(model, base, tok, starts)
        pairs = [(cheerfulness(x), cheerfulness(y)) for x, y in zip(texts, base_texts)]
        after["more_cheerful_than_before"] = round(sum(x > y for x, y in pairs) / len(pairs), 3)
        after["less_cheerful_than_before"] = round(sum(x < y for x, y in pairs) / len(pairs), 3)
        for name, x in (("better", better), ("worse", worse)):  # did DPO raise the good texts, or only push down the bad ones?
            after[f"gain_of_the_{name}_texts"] = round((chances(model, x) - chances(base, x)).mean().item(), 1)
        report["after"][str(beta)], examples[f"beta {beta}"] = {**after, "path": path}, texts[:12]
        print("AFTER", beta, after, f"{time.time() - begin:.0f}s", flush=True)
        Path("results/metrics.json").write_text(json.dumps(report, indent=2))
        Path("results/examples.json").write_text(json.dumps(examples, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
