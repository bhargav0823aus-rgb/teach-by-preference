"""Train the starting model: a small GPT that writes short children's stories."""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from .model import GPT
from .tokenizer import BPETokenizer

DATA = Path(os.environ.get("DATA_DIR", "data"))
END = "<|endoftext|>"
SIZE = dict(size=384, layers=6, heads=6, drop=0.1)


def stories():
    """The file is cut into stories. The last 5% are kept aside for testing."""
    text = (DATA / "tinystories.txt").read_text(encoding="utf-8")
    all_ = [s.strip() for s in text.split(END) if len(s.strip()) > 100]
    cut = int(len(all_) * 0.95)
    return all_[:cut], all_[cut:]


def tokenizer(texts, size=4000, path="artifacts/pieces.json"):
    if not Path(path).exists():
        Path(path).parent.mkdir(exist_ok=True)
        BPETokenizer.train("\n".join(texts), size).save(path)
    return BPETokenizer.load(path)


def as_ids(tok, texts):
    """All stories in one long row, with a blank line in between."""
    return torch.tensor(tok.encode("\n\n".join(texts)))


@torch.no_grad()
def test_loss(model, ids, device):
    model.eval()
    n, total = (len(ids) - 1) // 256, 0.0
    for i in range(0, n, 32):
        rows = torch.stack([ids[j * 256:(j + 1) * 256 + 1] for j in range(i, min(i + 32, n))]).to(device)
        total += torch.nn.functional.cross_entropy(model(rows[:, :-1]).float().flatten(0, 1), rows[:, 1:].flatten()).item() * len(rows)
    model.train()
    return total / n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=3000)
    a = p.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = stories()
    tok = tokenizer(train)
    ids, held = as_ids(tok, train), as_ids(tok, test)
    print(f"{len(train)} stories, {len(ids):,} pieces", flush=True)
    model, start = GPT(len(tok), **SIZE).to(device), time.time()
    step = torch.optim.AdamW(model.parameters(), 1e-3, betas=(0.9, 0.95), weight_decay=0.05)
    plan = torch.optim.lr_scheduler.LambdaLR(step, lambda t: min((t + 1) / 200, 0.05 + 0.95 * (1 + math.cos(math.pi * t / a.steps)) / 2))
    history = []
    for t in range(1, a.steps + 1):
        at = torch.randint(len(ids) - 257, (48,))
        rows = torch.stack([ids[i:i + 257] for i in at]).to(device)
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            loss = torch.nn.functional.cross_entropy(model(rows[:, :-1]).flatten(0, 1), rows[:, 1:].flatten())
        step.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step.step()
        plan.step()
        if t % (a.steps // 8) == 0:
            history.append([t, round(loss.item(), 3), round(test_loss(model, held[:100_000], device), 3)])
            print(history[-1], f"{time.time() - start:.0f}s", flush=True)
    final = test_loss(model, held, device)
    Path("results").mkdir(exist_ok=True)
    Path("results/base.json").write_text(json.dumps({"numbers_learned": sum(q.numel() for q in model.parameters()), "stories": len(train), "pieces": len(ids),
                                                                "seconds": round(time.time() - start), "history": history, "test_perplexity": round(math.exp(final), 2)}, indent=2))
    torch.save({"settings": model.settings, "state": model.state_dict()}, "artifacts/base.pt")
    print("test perplexity", round(math.exp(final), 2))


if __name__ == "__main__":
    main()
