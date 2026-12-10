# Adapted from paxa-poopeyasr (examples/onnx_transcribe.py), Copyright Paxa Labs, Apache License 2.0.
# https://github.com/paxalabs/paxa-poopeyasr
import json
import os

import numpy as np
import onnxruntime as ort

from boost import Boost, Search

REPO = "paxalabs/paxa-poopeyasr-50m"
SR, NFFT, HOP, NMEL = 16000, 400, 160, 128
BACK, SLOTS = 12, 8


def _mel_filters():
    def h2m(f):
        f = np.asarray(f, np.float64); m = 3.0 * f / 200.0; lo = f >= 1000.0
        return np.where(lo, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), m)
    def m2h(m):
        m = np.asarray(m, np.float64); f = 200.0 * m / 3.0; lo = m >= 15.0
        return np.where(lo, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), f)
    fft = np.linspace(0, SR / 2, NFFT // 2 + 1); pts = m2h(np.linspace(h2m(0.0), h2m(8000.0), NMEL + 2)); d = np.diff(pts)
    slopes = pts[None, :] - fft[:, None]; down = -slopes[:, :-2] / d[:-1]; up = slopes[:, 2:] / d[1:]
    fb = np.maximum(0, np.minimum(down, up)) * (2.0 / (pts[2:NMEL + 2] - pts[:NMEL]))[None]
    return fb.astype(np.float32)


FB = _mel_filters()
WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float32)


def mel_rows(padded, m0, m1):
    seg = padded[m0 * HOP:max(m0, m1 - 1) * HOP + NFFT]
    k = min(m1 - m0, (len(seg) - NFFT) // HOP + 1) if len(seg) >= NFFT else 0
    if k <= 0:
        return np.zeros((0, NMEL), np.float32)
    fr = seg[np.arange(k)[:, None] * HOP + np.arange(NFFT)] * WIN
    power = np.square(np.abs(np.fft.rfft(fr.astype(np.float64), axis=1))).astype(np.float32)
    # einsum, not @: a BLAS matmul leaves its threads spinning, which slows onnxruntime's next run up to 2x
    return np.log10(np.maximum(np.einsum("ij,jk->ik", power, FB), np.float32(1e-10)))


def ends_of(v, last):
    e = np.nonzero(v)[0]
    return np.array([len(v) - 1]) if last and not len(e) else e


def load(repo=REPO, threads=0) -> "Recognizer":
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError
    try:
        path = snapshot_download(repo, allow_patterns=["onnx/stream.int8.onnx", "onnx/read.int8.onnx"])
    except GatedRepoError:
        raise RuntimeError("The weights need a free sign-up: accept the terms at https://huggingface.co/%s, "
                           "then log in with `hf auth login`." % repo) from None
    return Recognizer(os.path.join(path, "onnx"), threads)


class Recognizer:
    def __init__(self, path, threads=0):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.add_session_config_entry("session.disable_quant_qdq", "1")
        self.step, self.reader = [
            ort.InferenceSession(os.path.join(path, name + ".int8.onnx"), opt, providers=["CPUExecutionProvider"])
            for name in ("stream", "read")]
        cfg = json.loads(self.step.get_modelmeta().custom_metadata_map["config"])
        self.chars, self.chunk, self.df, self.lf = cfg["chars"], cfg.get("chunk_ms", 640) // 20, cfg["df"], cfg["lf"]

    def text(self, toks, slots, spans):
        per = {}; prev = 0
        for t, k in zip(toks, slots):
            if t != prev and t > 1:
                per[k] = per.get(k, "") + self.chars[t]
            prev = t
        syl = [{"start": round(spans[k][0] * 0.02, 2), "end": round(spans[k][1] * 0.02, 2), "text": per[k]}
               for k in sorted(per)]
        return {"text": "".join(s["text"] for s in syl), "syllables": syl}

    def stream(self, boost=None, peak=None):
        search = Search(Boost(boost, self.chars)) if boost else None
        return Stream(self, search, peak)


class Stream:
    def __init__(self, model, search=None, peak=None):
        self.m, self.ch, self.fixed, self.search = model, model.chunk, peak, search
        self.buf = np.zeros(0, np.float32); self.rows = np.zeros((0, NMEL), np.float32); self.peak = -1e9
        self.s = 0
        self.cache = np.zeros((model.lf, 0, model.df), np.float32); self.cc = np.zeros(0, np.int64)
        self.proj = np.zeros((0, model.df), np.float32)
        self.states, self.v, self.done = [], np.zeros(0, bool), False
        self.toks, self.slots, self.spans = [], [], []

    def _text(self):
        toks = self.search.path() if self.search else self.toks
        return self.m.text(toks, self.slots, self.spans)

    def _padded(self, end):
        b = self.buf
        head = b[1:201][::-1] if len(b) > 200 else np.pad(b, (0, 201 - len(b)))[1:201][::-1]
        return np.concatenate([head, b if not end else self._tail(b)])

    def _tail(self, b):
        z = np.pad(b, (0, -(-len(b) // SR) * SR - len(b)))
        return np.concatenate([z, z[-201:-1][::-1]])

    def _mel(self, upto):
        have = len(self.rows)
        if upto > have:
            r = mel_rows(self._padded(self.done), have, upto); self.rows = np.concatenate([self.rows, r])
            if self.fixed is None and r.size:
                self.peak = max(self.peak, float(r.max()))
        pk = self.fixed if self.fixed is not None else self.peak
        return (np.maximum(self.rows[:upto], np.float32(pk - 8.0)) + np.float32(4)) / np.float32(4)

    def feed(self, piece):
        self.buf = np.concatenate([self.buf, np.asarray(piece, np.float32)])
        while True:
            u1 = (self.s + 1) * self.ch
            if (2 * u1 + 1) * HOP + 200 > len(self.buf) or (2 * u1 + 2) * HOP > len(self.buf):
                break
            self._read(self.s, u1, None)
        return self._text()

    def finish(self):
        self.done = True; n = len(self.buf) // HOP; olen = (n - 1) // 2 + 1 if n >= 2 else 0
        if olen:
            C = (olen - 1) // self.ch + 1
            while self.s < C:
                self._read(self.s, min((self.s + 1) * self.ch, olen), olen if self.s == C - 1 else None)
        return self._text()

    def _read(self, s, u1, olen):
        ch, last = self.ch, olen is not None
        u0 = max(0, (s - 1) * ch); n = len(self.buf) // HOP
        m0 = max(0, 2 * u0 - 4); base = m0 // 2; upto = min(n, 2 * u1 + 2) if last else 2 * u1 + 2
        x = self._mel(upto)[m0:]
        x = np.pad(x, ((0, max(0, 2 * (u1 + 1) - m0 - len(x))), (0, 0)))
        qc = np.arange(u0, u1) // ch; kc = np.concatenate([self.cc, qc])
        mask = qc[:, None] - kc[None, :] <= BACK
        if last:
            mask &= np.r_[np.ones(len(self.cc), bool), np.arange(u0, u1) < olen][None]
        fin = int((qc < s).sum())
        prev = self.states[s - 2][-1:] if s >= 2 else np.zeros((0, self.m.df), np.float32)
        front, cache, h, cut = self.m.step.run(None, {
            "features": x, "skip": np.array(u0 - base, np.int64),
            "limit": np.array(olen - base if last else np.iinfo(np.int64).max, np.int64),
            "past_front": self.proj[max(0, u0 - 30):u0], "past_cache": self.cache, "mask": mask, "prev_state": prev})
        self.proj = np.concatenate([self.proj[:u0], front])
        self.cache = np.concatenate([self.cache, cache[:, :fin]], 1)
        self.cc = np.concatenate([self.cc, qc[:fin]]); keep = self.cc >= s - BACK
        self.cache, self.cc = self.cache[:, keep], self.cc[keep]
        if fin:
            self.states.append(h[:fin])
        e = olen if last else u1; w0 = max(0, (s - 1) * ch - 1)
        v = cut[:, 1] > 0
        self.v = np.r_[self.v[:w0], v if last else np.r_[v[:-1], False]]
        ends = ends_of(self.v[:e], last)
        m = len(ends) if last else int((ends + 1 < e).sum())
        a = int((ends + 1 < (s - 1) * ch).sum()) if s >= 1 else 0
        z = m if last else (int((ends + 1 < s * ch).sum()) if s >= 1 else 0)
        if z > a:
            s0 = max(a - SLOTS, 0); f0 = int(ends[s0 - 1]) + 1 if s0 else 0; f1 = e if last else int(ends[m - 1]) + 1
            c0 = f0 // ch; st = np.concatenate(self.states[c0:] + [h[fin:]])[f0 - c0 * ch:f1 - c0 * ch]
            seg = np.minimum(np.searchsorted(ends[s0:m] - f0, np.arange(f1 - f0), side="left"), m - s0 - 1)
            logits, slot = self.m.reader.run(None, {"states": st, "segments": seg.astype(np.int64)})
            kept = (slot >= a - s0) & (slot < z - s0)
            self.slots += (slot[kept] + s0).astype(int).tolist()
            if self.search:
                self.search.extend(logits[kept])
            else:
                self.toks += logits[kept].argmax(-1).astype(int).tolist()
            for k in range(a, z):
                self.spans.append((int(ends[k - 1]) + 1 if k else 0, int(ends[k]) + 1 if k < m - 1 or not last else e))
        self.s = s + 1
