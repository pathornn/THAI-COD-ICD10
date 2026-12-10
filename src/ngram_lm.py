"""ngram_lm: n-gram language model ขนาดเล็กที่เร็วพอสำหรับทั้ง corpus (M3)

ใช้ได้ทั้งระดับคำ (word LM: เติมคำ, ให้คะแนนประโยค) และระดับตัวอักษร (char LM: แก้คำผิด)

smoothing ที่รองรับ (เลือกตอนเรียก ไม่ต้องฝึกใหม่)
    "mle"      นับตรงๆ  P = c(h,w) / c(h)                       → n-gram ที่ไม่เคยเห็นได้ 0
    "laplace"  add-k    P = (c(h,w) + k) / (c(h) + k|V|)         (k = 1 คือ Laplace)
    "kn"       interpolated Kneser-Ney (Chen & Goodman 1998) discount ต่อ order = n1 / (n1 + 2 n2)

โมเดลที่ fit ด้วย order = N ตอบได้ทุก n ≤ N (ส่ง n= ตอนเรียก) จึงสร้างตาราง perplexity (n × smoothing) จากการ fit ครั้งเดียว
n-gram ถูกเก็บเป็นจำนวนเต็มตัวเดียว (id ของคำต่อกันในฐาน |V|) เพื่อประหยัดหน่วยความจำ
"""

from __future__ import annotations

import gzip
import math
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Sequence

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


class NgramLM:
    def __init__(self, order: int = 3, min_count: int = 2):
        self.order = order
        self.min_count = min_count
        self.smoothing = "kn"
        self.k = 1.0

    # ------------------------------------------------------------------ #
    # vocab / encoding
    # ------------------------------------------------------------------ #
    def _build_vocab(self, seqs, weights):
        c = Counter()
        for s, w in zip(seqs, weights):
            for t in s:
                c[t] += w
        words = sorted(t for t, n in c.items() if n >= self.min_count)
        self.itos = [UNK, BOS, EOS] + words
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.V = len(self.itos)
        self.B = self.V + 1                     # ฐานของการเข้ารหัส (id ไม่เป็น 0 หลังบวก 1)
        self.word_count = c

    def _ids(self, seq: Sequence[str]) -> list[int]:
        g = self.stoi.get
        return [g(t, 0) for t in seq]

    def _enc(self, ids) -> int:
        x = 0
        for i in ids:
            x = x * self.B + (i + 1)
        return x

    # ------------------------------------------------------------------ #
    # fit
    # ------------------------------------------------------------------ #
    def fit(self, seqs: Iterable[Sequence[str]], weights: Iterable[int] | None = None):
        seqs = [list(s) for s in seqs]
        weights = [1] * len(seqs) if weights is None else list(weights)
        self._build_vocab(seqs, weights)
        N = self.order
        raw = [None] + [Counter() for _ in range(N)]                # raw[k][enc(k-gram)] = count
        for s, wt in zip(seqs, weights):
            ids = [1] * (N - 1) + self._ids(s) + [2]
            for k in range(1, N + 1):
                r = raw[k]
                for i in range(N - k, len(ids) - k + 1):
                    r[self._enc(ids[i:i + k])] += wt
        # ไม่นับ <s> เป็นคำที่ทำนายได้ในระดับ unigram
        raw[1].pop(self._enc([1]), None)

        # continuation counts: cont[k][g] = จำนวนคำที่ต่างกันที่มาก่อน k-gram g
        cont = [None] + [Counter() for _ in range(N)]
        for k in range(1, N):
            Bk = self.B ** k
            for g in raw[k + 1]:
                cont[k][g % Bk] += 1
        self.raw, self.cont = raw, cont
        # ผลรวมและจำนวนชนิดต่อ context
        self.r_tot, self.r_typ, self.c_tot, self.c_typ = ({k: defaultdict(int) for k in range(1, N + 1)} for _ in range(4))
        for k in range(1, N + 1):
            for g, n in raw[k].items():
                h = g // self.B
                self.r_tot[k][h] += n
                self.r_typ[k][h] += 1
            for g, n in cont[k].items():
                h = g // self.B
                self.c_tot[k][h] += n
                self.c_typ[k][h] += 1
        # discount ของ KN ต่อ order จาก count-of-counts
        self.D = {}
        for k in range(1, N + 1):
            src = raw[k] if k == N else cont[k]
            self.D[k] = self._discount(src)
        # discount เฉพาะสำหรับใช้เป็น order สูงสุดแบบ raw (เมื่อเรียก n < N)
        self.D_raw = {}
        for k in range(1, N + 1):
            self.D_raw[k] = self._discount(raw[k])
        return self

    @staticmethod
    def _discount(counts) -> float:
        """D = n1 / (n1 + 2 n2) (Ney et al.) ถ้าไม่มี n-gram ที่พบ 1 ครั้ง (เช่น ฝึกด้วยน้ำหนัก) ใช้ 0.75"""
        cc = Counter(v for v in counts.values() if v <= 2)
        n1, n2 = cc.get(1, 0), cc.get(2, 0)
        if n1 == 0:
            return 0.75
        return min(max(n1 / (n1 + 2 * n2), 0.05), 0.95)

    # ------------------------------------------------------------------ #
    # probability
    # ------------------------------------------------------------------ #
    def set_smoothing(self, smoothing: str = "kn", k: float = 1.0):
        assert smoothing in ("mle", "laplace", "kn")
        self.smoothing, self.k = smoothing, k
        return self

    def _p_kn(self, w: int, hist: list[int], k: int, top: bool) -> float:
        """P_KN ระดับ k (ใช้ hist ยาว k-1) ระดับบนสุดใช้ raw count ระดับล่างใช้ continuation count"""
        if k == 1:
            cnt, tot, typ = (self.raw[1], self.r_tot[1], self.r_typ[1]) if top else (self.cont[1], self.c_tot[1], self.c_typ[1])
            D = self.D_raw[1] if top else self.D[1]
            T = tot.get(0, 0)
            if T == 0:
                return 1.0 / (self.V - 1)
            c = cnt.get(w + 1, 0)
            return max(c - D, 0) / T + D * typ.get(0, 0) / T / (self.V - 1)   # ไม่นับ <s> ซึ่งไม่ถูกทำนาย
        h = self._enc(hist[-(k - 1):])
        cnt, tot, typ = (self.raw[k], self.r_tot[k], self.r_typ[k]) if top else (self.cont[k], self.c_tot[k], self.c_typ[k])
        T = tot.get(h, 0)
        lower = self._p_kn(w, hist, k - 1, False)
        if T == 0:
            return lower
        D = self.D_raw[k] if top else self.D[k]
        c = cnt.get(h * self.B + w + 1, 0)
        return max(c - D, 0) / T + D * typ[h] / T * lower

    def prob_id(self, w: int, hist: list[int], n: int | None = None) -> float:
        n = n or self.order
        if self.smoothing == "kn":
            return self._p_kn(w, hist, n, True)
        if n == 1:
            c, T = self.raw[1].get(w + 1, 0), self.r_tot[1].get(0, 0)
        else:
            h = self._enc(hist[-(n - 1):])
            c, T = self.raw[n].get(h * self.B + w + 1, 0), self.r_tot[n].get(h, 0)
        if self.smoothing == "mle":
            return c / T if T else 0.0
        V = self.V - 1                                              # ไม่นับ <s>
        return (c + self.k) / (T + self.k * V)

    def prob(self, word: str, context: Sequence[str] = (), n: int | None = None) -> float:
        n = n or self.order
        hist = [1] * (n - 1) + self._ids(context)
        return self.prob_id(self.stoi.get(word, 0), hist, n)

    def sentence_logprob(self, seq: Sequence[str], n: int | None = None, eos: bool = True) -> tuple[float, int]:
        """log P (ฐาน e) ของทั้งลำดับ คืน (logprob, จำนวนโทเคนที่ทำนาย)  ถ้ามี P = 0 คืน -inf"""
        n = n or self.order
        ids = [1] * (n - 1) + self._ids(seq) + ([2] if eos else [])
        lp, m = 0.0, 0
        for i in range(n - 1, len(ids)):
            p = self.prob_id(ids[i], ids[:i], n)
            if p <= 0:
                return float("-inf"), len(ids) - (n - 1)
            lp += math.log(p)
            m += 1
        return lp, m

    def perplexity(self, seqs: Iterable[Sequence[str]], n: int | None = None) -> float:
        tot, m = 0.0, 0
        for s in seqs:
            lp, k = self.sentence_logprob(s, n)
            if lp == float("-inf"):
                return float("inf")
            tot += lp
            m += k
        return math.exp(-tot / m) if m else float("inf")

    # ------------------------------------------------------------------ #
    # ใช้งาน: เติมคำ / สุ่มข้อความ
    # ------------------------------------------------------------------ #
    def _continuations(self, hist: list[int], n: int) -> set[int]:
        """คำที่เคยตามหลัง context (ทุกระดับ) ใช้เป็นตัวเลือกก่อนคำนวณความน่าจะเป็นจริง"""
        if not hasattr(self, "_next"):
            self._next = {k: defaultdict(list) for k in range(2, self.order + 1)}
            for k in range(2, self.order + 1):
                for g, c in self.raw[k].items():
                    self._next[k][g // self.B].append((c, g % self.B - 1))
                for h in self._next[k]:
                    self._next[k][h].sort(reverse=True)
                    del self._next[k][h][50:]
            self._top_uni = [w for w, _ in sorted(((g - 1, c) for g, c in self.raw[1].items()), key=lambda x: -x[1])[:50]]
        cand = set(self._top_uni)
        for k in range(2, n + 1):
            cand.update(w for _, w in self._next[k].get(self._enc(hist[-(k - 1):]), []))
        return cand

    def top_next(self, context: Sequence[str], k: int = 5, n: int | None = None, exclude=(UNK, BOS)) -> list[tuple[str, float]]:
        n = n or self.order
        hist = [1] * (n - 1) + self._ids(context)
        cand = self._continuations(hist, n)
        ex = {self.stoi[e] for e in exclude if e in self.stoi}
        scored = sorted(((self.prob_id(w, hist, n), w) for w in cand if w not in ex), reverse=True)[:k]
        return [(self.itos[w], p) for p, w in scored]

    def complete(self, context: Sequence[str], max_words: int = 4, beam: int = 5, n: int | None = None) -> list[tuple[list[str], float]]:
        """เติมต่อหลายคำด้วย beam search หยุดเมื่อเจอ </s>"""
        beams = [([], 0.0)]
        done = []
        for _ in range(max_words):
            new = []
            for words, lp in beams:
                for w, p in self.top_next(list(context) + words, k=beam, n=n):
                    item = (words + [w], lp + math.log(p))
                    (done if w == EOS else new).append(item)
            beams = sorted(new, key=lambda x: x[1], reverse=True)[:beam]
            if not beams:
                break
        done += beams
        out = [([w for w in ws if w != EOS], lp) for ws, lp in done]
        out = [o for o in out if o[0]]
        return sorted(out, key=lambda x: x[1] / max(len(x[0]), 1), reverse=True)[:beam]

    def generate(self, max_len: int = 15, seed: int | None = None, n: int | None = None, prefix: Sequence[str] = ()) -> list[str]:
        rnd = random.Random(seed)
        out = list(prefix)
        n = n or self.order
        for _ in range(max_len):
            nxt = self.top_next(out, k=30, n=n, exclude=(UNK, BOS))
            if not nxt:
                break
            ws, ps = zip(*nxt)
            w = rnd.choices(ws, weights=ps)[0]
            if w == EOS:
                break
            out.append(w)
        return out

    # ------------------------------------------------------------------ #
    # save / load
    # ------------------------------------------------------------------ #
    def save(self, path):
        self.__dict__.pop("_next", None)
        self.__dict__.pop("_top_uni", None)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb", compresslevel=3) as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path) -> "NgramLM":
        with gzip.open(path, "rb") as f:
            return pickle.load(f)

    def __len__(self):
        return sum(len(self.raw[k]) for k in range(1, self.order + 1))

    def __repr__(self):
        return f"NgramLM(order={self.order}, V={getattr(self, 'V', 0):,}, ngrams={len(self) if hasattr(self, 'raw') else 0:,}, smoothing={self.smoothing})"


# ---------------------------------------------------------------------- #
# char LM สำหรับคำเดี่ยว
# ---------------------------------------------------------------------- #
class CharLM(NgramLM):
    """LM ระดับตัวอักษรของ "คำ" ฝึกจากรายการคำพร้อมความถี่ (ไม่ต้องวนทุกโทเคนใน corpus)"""

    def __init__(self, order: int = 4):
        super().__init__(order=order, min_count=1)

    def fit_words(self, word_freq: dict[str, int]):
        words = list(word_freq)
        return self.fit([list(w) for w in words], [word_freq[w] for w in words])

    def word_ppl(self, word: str, n: int | None = None) -> float:
        lp, m = self.sentence_logprob(list(word), n)
        return math.exp(-lp / m) if m else float("inf")

    def word_logprob(self, word: str, n: int | None = None) -> float:
        return self.sentence_logprob(list(word), n)[0]
