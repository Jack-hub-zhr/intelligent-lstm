# -*- coding: utf-8 -*-
"""Lightweight dialogue memory: seeds the LSTM with a relevant answer prefix."""
import json, math, os, re

_PUNCT = re.compile(r"[^\w\u4e00-\u9fff]+", re.UNICODE)


def _norm(s):
    return _PUNCT.sub("", s.lower())


def _bigrams(s):
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) > 1 else {s}


class DialogueMemory:
    def __init__(self, dialog_path, extra_path=None):
        self.rows = []
        if os.path.exists(dialog_path):
            with open(dialog_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    n = _norm(r["q"])
                    self.rows.append({
                        "q": r["q"], "a": r["a"], "lang": r["lang"],
                        "n": n, "bg": _bigrams(n), "len": len(n),
                    })
        self.extra_path = extra_path

    def add(self, q, a, lang):
        n = _norm(q)
        self.rows.append({"q": q, "a": a, "lang": lang, "n": n,
                          "bg": _bigrams(n), "len": len(n), "user": True})

    def best(self, question, lang="zh", min_score=0.30):
        n = _norm(question)
        bg = _bigrams(n)
        ln = max(len(n), 1)
        best, bscore = None, 0.0
        for r in self.rows:
            if r["lang"] != lang:
                continue
            inter = len(bg & r["bg"])
            if not inter:
                continue
            score = 2 * inter / (len(bg) + len(r["bg"]))
            score -= 0.15 * abs(ln - r["len"]) / max(ln, r["len"])
            if score > bscore:
                best, bscore = r, score
        if best and bscore >= min_score:
            return best, round(bscore, 3)
        return None, round(bscore, 3)
