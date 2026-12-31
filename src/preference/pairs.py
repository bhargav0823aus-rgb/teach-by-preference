"""Let the starting model write several versions of each story, and keep the most and the least cheerful one."""
import torch

from .rule import cheerfulness


@torch.no_grad()
def write(model, starts, n, rng, top_p=0.95, size=256):
    """Sample a continuation for every start. starts: (texts, pieces)."""
    model.eval()
    out = []
    for i in range(0, len(starts), size):
        ids, caches = starts[i:i + size], model.new_caches()
        step = ids
        for _ in range(n):
            with torch.autocast(ids.device.type, torch.bfloat16, enabled=ids.device.type == "cuda"):
                scores = model(step, caches)[:, -1].float()
            ordered, where = scores.sort(descending=True)
            share = ordered.softmax(-1)
            ordered = ordered.masked_fill(share.cumsum(-1) - share >= top_p, float("-inf"))
            step = where.gather(1, torch.multinomial(ordered.softmax(-1), 1, generator=rng))
            ids = torch.cat((ids, step), 1)
        out.append(ids)
    return torch.cat(out)


def make_pairs(model, tok, starts, n, rng, versions=4, gap=2):
    """Returns (better, worse), one row per pair. Pairs with almost the same cheerfulness teach nothing, so they are left out."""
    written = torch.stack([write(model, starts, n, rng) for _ in range(versions)], 1)  # (starts, versions, pieces)
    better, worse = [], []
    for row in written:
        points = [cheerfulness(tok.decode(ids[starts.shape[1]:].tolist())) for ids in row]
        high, low = max(range(versions), key=points.__getitem__), min(range(versions), key=points.__getitem__)
        if points[high] - points[low] >= gap:
            better.append(row[high])
            worse.append(row[low])
    return torch.stack(better), torch.stack(worse)
