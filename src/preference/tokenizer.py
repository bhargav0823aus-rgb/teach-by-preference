"""Byte-level byte-pair encoding. Any text survives encode then decode unchanged."""
import json
import re
from collections import Counter, defaultdict

# Merges never cross these pieces: a word with its leading space, digits, symbols, or whitespace.
PIECES = re.compile(r" ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+")


class BPETokenizer:
    def __init__(self, merges=()):
        self.merges = [tuple(m) for m in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.vocab = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self._memo = {}

    def __len__(self):
        return len(self.vocab)

    @classmethod
    def train(cls, text, vocab_size):
        counts = Counter(PIECES.findall(text))
        words = [list(w.encode("utf-8")) for w in counts]
        freqs = list(counts.values())
        pairs, where = Counter(), defaultdict(set)
        for i, w in enumerate(words):
            for p in zip(w, w[1:]):
                pairs[p] += freqs[i]
                where[p].add(i)
        merges = []
        while 256 + len(merges) < vocab_size and pairs:
            best = max(pairs, key=lambda p: (pairs[p], p))
            if pairs[best] < 2:
                break
            new_id = 256 + len(merges)
            merges.append(best)
            for i in list(where[best]):  # only words that contain the pair need updating
                old = words[i]
                for p in zip(old, old[1:]):
                    pairs[p] -= freqs[i]
                    where[p].discard(i)
                    if pairs[p] <= 0:
                        del pairs[p]
                words[i] = _merge(old, best, new_id)
                for p in zip(words[i], words[i][1:]):
                    pairs[p] += freqs[i]
                    where[p].add(i)
        return cls(merges)

    def _encode_piece(self, piece):
        if piece not in self._memo:
            ids = list(piece.encode("utf-8"))
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, float("inf")))
                if pair not in self.rank:
                    break
                ids = _merge(ids, pair, 256 + self.rank[pair])
            self._memo[piece] = ids
        return self._memo[piece]

    def encode(self, text):
        return [i for piece in PIECES.findall(text) for i in self._encode_piece(piece)]

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.merges, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
