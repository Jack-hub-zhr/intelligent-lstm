# -*- coding: utf-8 -*-
"""FastAPI service: LSTM chat + online user training + run trace."""
import json
import math
import os
import re
import threading
import time
from pathlib import Path

# Cheap instances (Render free = ~0.1 vCPU) get destroyed by BLAS thread storms:
# a 2-core laptop runs the same forward pass in 40ms, but 8 threads fighting over
# a fraction of a core makes it look like a hang. Pin every pool to one thread.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
try:  # 作为 app 包的一部分加载（uvicorn app.main:app）
    from .keepalive import start as start_keepalive
except ImportError:  # 以脚本方式运行（python app/main.py）
    from keepalive import start as start_keepalive

start_keepalive()
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .kb import DialogueMemory, _norm, _bigrams
from .lstm import TinyLSTM, STOP_EN, STOP_ZH

BASE = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("LSTM_MODEL_DIR", BASE / "model"))
DATA_DIR = Path(os.environ.get("LSTM_DATA_DIR", BASE / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)

CORR_FILE = DATA_DIR / "user_corrections.json"
ADAPT_FILE = DATA_DIR / "adapted_out_W.npy"

app = FastAPI(title="LSTM Atelier", docs_url=None, redoc_url=None)

model: TinyLSTM | None = None
memory: DialogueMemory | None = None
_corr: list = []
LOCK = threading.RLock()
BOOT = time.time()

CJK = re.compile(r"[\u4e00-\u9fff]")
WORD = re.compile(r"[a-zA-Z']{3,}")
KNOWN_EN: set = set()


def _load_weights():
    global model
    model = TinyLSTM(MODEL_DIR)
    if ADAPT_FILE.exists():
        try:
            w = np.load(ADAPT_FILE)
            if w.shape == model.out_W.shape:
                model.out_W = w.astype(np.float32)
                model.adapt_stats["updates"] = len(_corr)
        except Exception:
            pass


def _load_state():
    global _corr, memory
    memory = DialogueMemory(DATA_DIR / "dialog.jsonl")
    if CORR_FILE.exists():
        try:
            _corr = json.loads(CORR_FILE.read_text(encoding="utf-8"))
        except Exception:
            _corr = []
    for c in _corr:
        memory.add(c["question"], c["correct"], c.get("lang", "zh"))
    global KNOWN_EN
    for r in memory.rows:
        if r["lang"] == "en":
            KNOWN_EN.update(w.lower() for w in WORD.findall(r["a"] + " " + r["q"]))


_load_state()
_load_weights()


def detect_lang(text: str) -> str:
    cjk = len(CJK.findall(text))
    return "zh" if cjk >= max(2, len(text) * 0.12) else "en"


def clean(text: str) -> str:
    text = text.replace(STOP_ZH, "").replace(STOP_EN, "").strip()
    text = re.sub(r"(.)\1{5,}", r"\1\1", text)          # collapse degenerate runs
    text = re.sub(r"\n{3,}", "\n\n", text)
    # cut at the first sentence that starts a new topic debris
    return text.strip()


def seed_prefix(answer: str, lang: str) -> str:
    """Take a natural opening from the retrieved answer to steer the LSTM."""
    lim = 34 if lang == "zh" else 110
    if len(answer) <= lim:
        return answer
    cut = answer[:lim]
    for mark in ("。", "；", "，", ". ", "; ", ", "):
        p = cut.rfind(mark)
        if p > lim * 0.45:
            return cut[: p + len(mark)]
    return cut


def _dice(a, b):
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


def score_candidate(text, question, hit, lang):
    """Prefer answers that stay near the question's topic instead of drifting."""
    if not text:
        return -9
    if lang == "en":
        words = [w.lower() for w in WORD.findall(text)]
        if not words:
            return -9
        ws = set(words)
        known = sum(1 for w in words if w in KNOWN_EN) / len(words)
        qs = set(w.lower() for w in WORD.findall(question))
        s = 3.2 * known + 0.9 * (len(ws & qs) / max(1, len(ws)))
        if hit:
            hs = set(w.lower() for w in WORD.findall(hit["a"]))
            s += 1.4 * (len(ws & hs) / max(1, len(ws)))
        return round(s - 0.5 * sum(1 for i in range(2, len(text)) if text[i] == text[i - 1] == text[i - 2]), 4)
    bg = _bigrams(_norm(text))
    qbg = _bigrams(_norm(question))
    s = 1.6 * _dice(bg, qbg)
    if hit:
        s += 1.8 * _dice(bg, _bigrams(_norm(hit["a"])))
    s += 0.25 * min(len(text), 120) / 120
    repeat = sum(1 for i in range(2, len(text)) if text[i] == text[i - 1] == text[i - 2])
    s -= 0.6 * repeat
    junk = sum(1 for c in text if c in "\ufffd")
    s -= junk
    return round(s, 4)


class ChatIn(BaseModel):
    message: str
    max_new: int | None = None
    temperature: float | None = None


class CorrectIn(BaseModel):
    question: str
    correct_answer: str
    model_answer: str | None = ""
    lang: str | None = None


@app.get("/api/health")
def health():
    return {"status": "ok", "uptime_s": round(time.time() - BOOT, 1),
            "model": bool(model), "boot": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(BOOT))}


@app.get("/api/status")
def status():
    if model is None:
        raise HTTPException(503, "model not loaded")
    meta = model.meta
    return {
        "ready": True,
        "arch": meta.get("arch", "Embedding -> LSTM(2) -> Linear"),
        "params": meta.get("params"),
        "vocab_size": model.V,
        "corpus_chars": meta.get("corpus_chars"),
        "train_steps": meta.get("train_steps"),
        "best_val_loss": meta.get("best_val_loss"),
        "best_val_ppl": meta.get("best_val_ppl"),
        "curve": meta.get("curve", []),
        "trained_at": meta.get("trained_at"),
        "uptime_s": round(time.time() - BOOT, 1),
        "generations": model.fire_count,
        "corrections": len(_corr),
        "adapt": model.adapt_stats,
        "weights_mb": round(sum(a.nbytes for l in model.layers for a in l) / 1e6, 1),
    }


@app.get("/api/corpus")
def corpus_stats():
    out = {}
    for k, f in (("zh", "corpus_zh.jsonl"), ("en", "corpus_en.jsonl"), ("dialog", "dialog.jsonl")):
        p = DATA_DIR / f
        if not p.exists():
            out[k] = {"count": 0, "chars": 0}
            continue
        count = chars = 0
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                count += 1
                chars += len(r.get("text") or (r.get("q", "") + r.get("a", "")))
        out[k] = {"count": count, "chars": chars}
    return out


@app.post("/api/infer/stream")
def infer_stream(inp: ChatIn):
    """NDJSON stream of every single LSTM step, for the live-training view.

    One line per character: prompt encoding first (no sampling), then each
    generated token with its top-k distribution, entropy and both layers'
    gate activations. The client plays it back at a readable speed.
    """
    if model is None:
        raise HTTPException(503, "model not loaded")
    q = inp.message.strip()[:200]
    if not q:
        raise HTTPException(400, "empty message")
    lang = detect_lang(q)
    prompt = f"用户：{q}\n助手：" if lang == "zh" else f"User: {q}\nAssistant: "
    max_new = int(inp.max_new or (110 if lang == "zh" else 120))
    temp = float(inp.temperature or (0.55 if lang == "zh" else 0.42))

    def gen():
        t0 = time.time()
        with LOCK:
            head = {"t": "meta", "prompt": prompt, "lang": lang, "max_new": max_new,
                    "temp": temp, "vocab": model.V, "params": model.meta.get("params"),
                    "units": len(model.units)}
            yield json.dumps(head, ensure_ascii=False) + "\n"
            for ev in model.stream(prompt, max_new=max_new, temp=temp, lang=lang):
                if ev["t"] == "done":
                    ev["ms"] = round((time.time() - t0) * 1000, 1)
                yield json.dumps(ev, ensure_ascii=False) + "\n"
        print(f"[infer] lang={lang} steps={max_new} done", flush=True)

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/api/chat")
def chat(inp: ChatIn):
    if model is None:
        raise HTTPException(503, "model not loaded")
    q = inp.message.strip()[:400]
    if not q:
        raise HTTPException(400, "empty message")
    lang = detect_lang(q)
    with LOCK:
        t_start = time.perf_counter()
        hit, score = memory.best(q, lang)
        t_kb = time.perf_counter()
        seed = seed_prefix(hit["a"], lang) if hit else ""
        if lang == "zh":
            prompt = f"用户：{q}\n助手：{seed}"
        else:
            prompt = f"User: {q}\nAssistant: {seed}"
        cands = []
        for _ in range(3):                      # cheap best-of-3: this model is small
            t_, tr_, ms_ = model.generate(
                prompt, max_new=int(inp.max_new or (96 if lang == "zh" else 118)),
                temp=float(inp.temperature or (0.55 if lang == 'zh' else 0.42)), lang=lang)
            tail_ = clean(t_)
            # score the *continuation* on its own: the seed always looks good, so
            # scoring the joined string would hide a drifting continuation.
            cands.append((score_candidate(tail_, q, hit, lang), tail_, tr_, ms_))
        t_gen = time.perf_counter()
        best_score, tail, trace, ms = max(cands, key=lambda c: c[0])
        mode = "lstm"
        if hit and best_score < (1.05 if lang == 'zh' else 3.10):
            answer, mode = hit["a"][:240], "memory"
        else:
            answer = clean(seed + tail) if seed else tail
        if len(answer) < 10 and hit:
            answer, mode = hit["a"][:240], "memory"
        if not answer:
            answer = "……" if lang == "zh" else "..."
        print(f"[chat] lang={lang} chars={len(q)} kb={int((t_kb - t_start) * 1000)}ms "
              f"gen3={int((t_gen - t_kb) * 1000)}ms steps={len(trace)} mode={mode}", flush=True)
    return {
        "answer": answer,
        "lang": lang,
        "seed": seed,
        "kb_score": score,
        "mode": mode,
        "quality": best_score,
        "latency_ms": ms,
        "tokens": len(answer),
        "trace": trace,
        "prompt": prompt,
        "model": {
            "params": model.meta.get("params"),
            "vocab": model.V,
            "updates": model.adapt_stats["updates"],
        },
    }


@app.post("/api/train/correct")
def train_correct(inp: CorrectIn):
    if model is None:
        raise HTTPException(503, "model not loaded")
    q = inp.question.strip()[:300]
    a = inp.correct_answer.strip()[:800]
    if not q or not a:
        raise HTTPException(400, "question and correct_answer required")
    lang = inp.lang or detect_lang(a)
    with LOCK:
        if lang == "zh":
            ctx, tgt = f"用户：{q}\n助手：", a + STOP_ZH
        else:
            ctx, tgt = f"User: {q}\nAssistant: ", a + STOP_EN
        res = model.adapt(ctx, tgt, lr=0.12, epochs=3)
        record = {
            "question": q, "correct": a, "model_answer": (inp.model_answer or "")[:600],
            "lang": lang, "loss_before": res["before"], "loss_after": res["after"],
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _corr.append(record)
        try:
            CORR_FILE.write_text(json.dumps(_corr, ensure_ascii=False, indent=1), encoding="utf-8")
            np.save(ADAPT_FILE, model.out_W)
        except Exception:
            pass
        memory.add(q, a, lang)
        # regenerate to show what changed
        seed = seed_prefix(a, lang)
        prompt = (f"用户：{q}\n助手：{seed}" if lang == "zh" else f"User: {q}\nAssistant: {seed}")
        new_text, _, ms = model.generate(prompt, max_new=90, temp=0.55, lang=lang)
        new_text = clean(new_text)
    # gate the regenerated reply exactly like /api/chat does
    hit_now, _ = memory.best(q, lang)
    sc = score_candidate(new_text, q, hit_now, lang)
    limit = 1.05 if lang == "zh" else 3.10
    if sc >= limit:
        sample, mode = (clean(seed + new_text) if seed else new_text), "lstm"
    else:
        sample, mode = a, "memory"
    return {"ok": True, "lang": lang, "loss": res, "total_corrections": len(_corr),
            "sample_answer": sample, "mode": mode, "latency_ms": ms}


@app.get("/api/train/stats")
def train_stats():
    return {"corrections": _corr[-30:], "total": len(_corr),
            "updates": model.adapt_stats["updates"] if model else 0,
            "last": model.adapt_stats if model else {}}


# ---------------------------------------------------------------- static layer
app.mount("/static", StaticFiles(directory=str(BASE / "app" / "static")), name="static")


@app.get("/")
def index():
    return FileResponse(str(BASE / "app" / "templates" / "index.html"))


@app.get("/favicon.svg")
def favicon():
    return FileResponse(str(BASE / "app" / "static" / "favicon.svg"))


@app.get("/robots.txt")
def robots():
    return JSONResponse({"user-agent": "*", "allow": "/"}, media_type="application/json")
