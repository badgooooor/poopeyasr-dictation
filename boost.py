# Adapted from paxa-poopeyasr (src/poopeyasr/boost.py), Copyright Paxa Labs, Apache License 2.0.
# https://github.com/paxalabs/paxa-poopeyasr
import unicodedata
import warnings

import numpy as np

SCORE = 2.0
BEAM = 8
NEAR = 8.0


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32)
    shifted = x - x.max(-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))


class Boost:
    def __init__(self, words, chars, score=SCORE):
        ids = {c: i for i, c in enumerate(chars) if i > 1}
        if not isinstance(words, dict):
            words = dict.fromkeys(words, score)
        self.next, self.fail, self.gain, won = [{}], [0], [0.0], [0.0]
        for w, sc in sorted(words.items(), key=lambda kv: -kv[1]):
            t = " ".join("".join(" " if c not in ids and unicodedata.category(c)[0] in "PSZ" else c
                                 for c in w.lower()).split())
            bad = sorted({c for c in t if c not in ids})
            if bad or not t:
                warnings.warn("boost word %r left out: the model never writes %s" % (w, " ".join(map(repr, bad))))
                continue
            s = 0
            for c in t:
                if ids[c] not in self.next[s]:
                    self.next[s][ids[c]] = len(self.next)
                    self.next.append({}); self.fail.append(0); self.gain.append(self.gain[s] + sc); won.append(0.0)
                s = self.next[s][ids[c]]
            won[s] = max(won[s], sc * len(t))
        order = list(self.next[0].values())
        for u in order:
            for c, v in self.next[u].items():
                f = self.fail[u]
                while f and c not in self.next[f]:
                    f = self.fail[f]
                self.fail[v] = self.next[f].get(c, 0)
                order.append(v)
        self.hit = [0.0] * len(self.next)
        self.ahead = [set(self.next[0])] + [None] * (len(self.next) - 1)
        for v in order:
            self.hit[v] = won[v] or self.hit[self.fail[v]]
            self.ahead[v] = set(self.next[v]) | self.ahead[self.fail[v]]
        self.memo = [{} for _ in self.next]

    def move(self, s, t):
        m = self.memo[s]
        if t not in m:
            u = s
            while u and t not in self.next[u]:
                u = self.fail[u]
            m[t] = self.next[u].get(t, 0)
        return m[t]


class Search:
    def __init__(self, boost, beam=BEAM):
        self.b, self.beam, self.fixed = boost, beam, []
        self.hyps = {(0, -1): (0.0, 0.0, [])}

    def extend(self, logits):
        b = self.b
        for row in log_softmax(logits):
            ok = np.nonzero(row >= row.max() - NEAR)[0]
            top = ok[np.argsort(-row[ok])[:self.beam]].tolist()
            more = set(ok.tolist()) - set(top) if len(ok) > len(top) else set()
            new = {}
            for (s, last), (l, w, tail) in self.hyps.items():
                for t in top + sorted(b.ahead[s] & more):
                    v = float(row[t])
                    if t == last or t < 2:
                        s2, w2 = s, w
                    else:
                        s2 = b.move(s, t)
                        w2 = w + b.hit[s2]
                    h = new.get((s2, t))
                    if h is None or l + v + w2 > h[0] + h[1]:
                        new[(s2, t)] = (l + v, w2, tail + [t])
            ranked = sorted(new, key=lambda k: new[k][0] + new[k][1] + b.gain[k[0]], reverse=True)[:self.beam]
            best = max(new, key=lambda k: new[k][0] + new[k][1])
            self.hyps = {k: new[k] for k in ranked + ([best] if best not in ranked else [])}
            tails = [h[2] for h in self.hyps.values()]
            if len(tails) == 1 or len(tails[0]) > 64:
                n = 0
                while n < len(tails[0]) and all(tl[n] == tails[0][n] for tl in tails[1:]):
                    n += 1
                if n:
                    self.fixed += tails[0][:n]
                    self.hyps = {k: (l, w, tl[n:]) for k, (l, w, tl) in self.hyps.items()}

    def path(self):
        return self.fixed + max(self.hyps.values(), key=lambda h: h[0] + h[1])[2]
