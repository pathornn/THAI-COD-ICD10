"""spell_lm: แก้คำผิดด้วย language model (M3.1) แบบ noisy channel

    คำตอบ = argmax_c  log P_word(ประโยคหลังแก้)  -  β · edit_distance(คำผิด, c)

1. ตรวจจับ: โทเคนภาษาไทยที่ (ก) ไม่อยู่ในพจนานุกรมใดเลย หรือ (ข) อยู่ในพจนานุกรมแต่แทบไม่เคยพบใน corpus ที่สะอาด
2. คำผิดมักถูก newmm แตกเป็นหลายชิ้น จึงลองรวมโทเคนข้างเคียง (สูงสุด 4 โทเคน) เป็นช่วงที่อาจเป็นคำผิด 1 คำ
3. หาคำเสนอจากคำที่สะกดถูกและพบบ่อย ด้วย Levenshtein (rapidfuzz) ระยะ ≤ 1 (คำสั้น) หรือ ≤ 2
4. จัดอันดับด้วย word LM ทั้งประโยค ลบด้วยโทษระยะแก้ไข แก้เฉพาะเมื่อคะแนนดีกว่าไม่แก้
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

import preprocess as pp
from ngram_lm import NgramLM

THAI = re.compile(r"[ก-๙]")


@dataclass
class SpellCorrector:
    lm: NgramLM                         # word LM ที่ฝึกบนข้อความสะอาด
    candidates: dict[str, int]          # คำที่สะกดถูก → ความถี่ (คลังคำเสนอ)
    legit: set[str]                     # คำที่ถือว่าเป็นคำจริง (พจนานุกรมไทย + ศัพท์แพทย์ + คำในชื่อโรค)
    beta: float = 2.5                   # โทษต่อ 1 edit
    min_seen: int = 3                   # คำในพจนานุกรมที่พบใน corpus น้อยกว่านี้ถือว่าน่าสงสัย
    max_span: int = 4
    _cand_list: list[str] = field(init=False, repr=False)

    def __post_init__(self):
        self._cand_list = list(self.candidates)

    def suspicious(self, w: str) -> bool:
        b = w.strip("ฯ")
        if not THAI.search(b):
            return False
        return b not in self.legit or self.lm.word_count.get(b, 0) < self.min_seen

    def _score(self, toks):
        return self.lm.sentence_logprob(toks)[0]

    def suggest(self, span: str, limit: int = 8):
        maxd = 1 if len(span) <= 4 else 2
        return [(c, d) for c, d, _ in process.extract(span, self._cand_list, scorer=Levenshtein.distance,
                                                       score_cutoff=maxd, limit=limit) if d > 0]

    def correct_tokens(self, tokens: list[str], beta: float | None = None):
        """คืน (โทเคนหลังแก้, รายการ (ช่วงเดิม, คำแก้, ระยะ))"""
        beta = self.beta if beta is None else beta
        toks, changes, i = list(tokens), [], 0
        while i < len(toks):
            if not self.suspicious(toks[i]):
                i += 1
                continue
            best_sc, best = self._score(toks), None
            for a in range(max(0, i - self.max_span + 1), i + 1):
                for b in range(i + 1, min(len(toks), i + self.max_span) + 1):
                    span = "".join(toks[a:b])
                    if len(span) > 18:
                        continue
                    for c, d in self.suggest(span):
                        new = toks[:a] + pp.tokenize(c) + toks[b:]
                        sc = self._score(new) - beta * d
                        if sc > best_sc:
                            best_sc, best = sc, (a, span, c, d, new)
            if best:
                a, span, c, d, toks = best
                changes.append((span, c, d))
                i = a + 1
            else:
                i += 1
        return toks, changes

    def correct(self, text: str, beta: float | None = None) -> tuple[str, list]:
        toks, ch = self.correct_tokens(pp.tokenize(text), beta)
        return "".join(toks), ch
