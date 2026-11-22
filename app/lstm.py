# -*- coding: utf-8 -*-
"""Pure-numpy inference + online adaptation for the exported char-level LSTM.

No torch at runtime: the free Render instance only has ~512MB RAM.

Architecture (matches scripts/train_lstm.py):
    Embedding(V,128) -> LSTM(128,256,2 layers) -> Linear(256,V)
Torch gate order is i, f, g, o.
"""
import json
import math
import os
import time

import numpy as np

UNK = "\ue000"
STOP_ZH = "【结束】"
STOP_EN = "【end】"


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class TinyLSTM:
    def __init__(self, model_dir):
        p = os.path.join(model_dir, "lstm_weights.npz")
        z = np.load(p)
        self.emb = z["emb"].astype(np.float32)
        self.layers = []
        for i in range(2):
            self.layers.append((z[f"l{i}_W"], z[f"l{i}_U"], z[f"l{i}_b"]))
        self.out_W = z["out_W"].astype(np.float32)          # (V, H)
        self.H = self.layers[0][0].shape[0] // 4
        self.D = self.emb.shape[1]
        self.V = self.emb.shape[0]
        vocab = json.load(open(os.path.join(model_dir, "vocab.json"), encoding="utf-8"))
        self.itos = vocab
        self.stoi = {c: i for i, c in enumerate(vocab)}
        self.unk = self.stoi.get(UNK, 0)
        self.meta = {}
        mp = os.path.join(model_dir, "meta.json")
        if os.path.exists(mp):
            self.meta = json.load(open(mp, encoding="utf-8"))
        self.fire_count = 0
        self.adapt_stats = {"updates": 0, "last_loss_before": None, "last_loss_after": None}
        # sampled units for the gate heat map in the live-inference view
        self.units = np.linspace(0, self.H - 1, 16).astype(int)

    # ------------------------------------------------------- detailed forward
    def step_detailed(self, idx, state):
        """One character through both layers, returning per-layer gate data.

        Used only by the live-training view, so it can afford to be verbose:
        every layer hands back its four gate means plus 16 sampled units of
        i/f/g/o, and the norms of h and c.
        """
        x = self.emb[idx]
        det = []
        new_state = []
        for li, (W, U, b) in enumerate(self.layers):
            h_prev, c_prev = state[li]
            g = W @ x + U @ h_prev + b
            H = self.H
            i = _sigmoid(g[:H])
            f = _sigmoid(g[H:2 * H])
            gg = np.tanh(g[2 * H:3 * H])
            o = _sigmoid(g[3 * H:4 * H])
            c = f * c_prev + i * gg
            h = o * np.tanh(c)
            u = self.units
            det.append({
                "mean": [round(float(i.mean()), 3), round(float(f.mean()), 3),
                         round(float(gg.mean()), 3), round(float(o.mean()), 3)],
                "u": [[round(float(v), 2) for v in arr[u]] for arr in (i, f, gg, o)],
                "h": round(float(np.linalg.norm(h)), 2),
                "c": round(float(np.linalg.norm(c)), 2),
            })
            new_state.append((h, c))
            x = h
        return new_state, det

    def stream(self, prompt, max_new=120, temp=0.55, top_k=42, lang="zh",
               blocked=None, k_show=10):
        """Yield one dict per character, so the UI can watch the network work."""
        ids = [self.stoi.get(c, self.unk) for c in prompt]
        st = self.zero_state()
        for k, i in enumerate(ids):
            st, det = self.step_detailed(i, st)
            yield {"t": "enc", "i": k, "ch": self.itos[i], "layers": det}
        stops = STOP_ZH if lang == "zh" else STOP_EN
        if blocked is None and lang == "en":
            blocked = [i for i, c in enumerate(self.itos) if ord(c[0]) > 127]
        produced = []
        for step in range(max_new):
            h = st[-1][0]
            lg = self.logits(h)
            pre = ids[-1] if ids else self.unk
            idx, probs, full, z0 = self._sample(lg, temp, top_k, ids, blocked, with_full=True)
            ch = self.itos[idx]
            topn = np.argsort(-full)[:k_show]
            ent = float(-(full * np.log(full + 1e-12)).sum())
            ev = {
                "t": "gen", "i": step, "ch": ch, "pin": self.itos[pre],
                "p": round(float(full[idx]), 6), "ent": round(ent, 3),
                "top": [[self.itos[j], round(float(full[j]), 6), round(float(z0[j]), 2)] for j in topn],
                "hn": round(float(np.linalg.norm(h)), 2),
            }
            produced.append(ch)
            ids.append(idx)
            st, det = self.step_detailed(idx, st)
            ev["layers"] = det
            yield ev
            if "".join(produced[-len(stops):]) == stops:
                produced = produced[:-len(stops)]
                break
            joined = "".join(produced)
            if len(joined) >= 26 and sum(1 for c in joined if c in "。！？") >= 2:
                break
            if lang == "en":
                if len(joined) >= 60 and sum(joined.count(c) for c in ".!?") >= 2:
                    break
            if any(k in "".join(produced[-8:]) for k in ("\n用户", "\nUser", "【中文】", "【English】")):
                break
        text = "".join(produced)
        for s in (STOP_ZH, STOP_EN):
            text = text.replace(s, "")
        yield {"t": "done", "text": text.strip(), "steps": len(produced)}

    # ------------------------------------------------------------------ core
    def zero_state(self):
        h = np.zeros(self.H, dtype=np.float32)
        c = np.zeros(self.H, dtype=np.float32)
        return [(h, c) for _ in self.layers]

    def step(self, idx, state, keep=False):
        """Run one character through the stack. Returns (state, hidden_top, gates_top)."""
        x = self.emb[idx]
        gates_top = None
        new_state = []
        for li, (W, U, b) in enumerate(self.layers):
            h_prev, c_prev = state[li]
            g = W @ x + U @ h_prev + b
            H = self.H
            i = _sigmoid(g[:H])
            f = _sigmoid(g[H:2 * H])
            gg = np.tanh(g[2 * H:3 * H])
            o = _sigmoid(g[3 * H:4 * H])
            c = f * c_prev + i * gg
            h = o * np.tanh(c)
            if li == len(self.layers) - 1:
                gates_top = (float(i.mean()), float(f.mean()), float(o.mean()))
            new_state.append((h, c))
            x = h
        return new_state, new_state[-1][0], gates_top

    def encode(self, ids):
        st = self.zero_state()
        for i in ids:
            st, _, _ = self.step(i, st)
        return st

    def logits(self, h):
        return self.out_W @ h

    # --------------------------------------------------------------- sampling
    def _sample(self, logits, temp, top_k, recent, blocked=None, with_full=False):
        z0 = logits.astype(np.float64)
        if blocked is not None and len(blocked):
            z0[blocked] = -1e9
        # only the last few generated chars get a light penalty — penalising the
        # whole prompt poisons common characters and produces gibberish.
        for ch in set(recent[-3:]):
            if 0 <= ch < self.V:
                z0[ch] -= 0.65
        # display distribution at T=1 (the model's own confidence); sampling
        # below uses the requested temperature, which sharpens it further.
        full = _softmax(z0)
        z = z0 / max(temp, 0.05)
        if top_k:
            keep = np.argpartition(-z, min(top_k, self.V - 1))[:top_k]
            mask = np.full_like(z, -1e9)
            mask[keep] = z[keep]
            z = mask
        probs = _softmax(z)
        idx = int(np.random.choice(self.V, p=probs))
        return (idx, probs, full, z0) if with_full else (idx, probs)

    def generate(self, prompt, max_new=180, temp=0.78, top_k=42, blocked=None,
                 repeat_penalty=True, trace=True, lang="zh"):
        ids = [self.stoi.get(c, self.unk) for c in prompt]
        st = self.encode(ids)
        produced = []
        trace_rows = []
        stops = STOP_ZH if lang == "zh" else STOP_EN
        if blocked is None and lang == "en":
            blocked = [i for i, c in enumerate(self.itos) if ord(c[0]) > 127]
        t0 = time.time()
        stop_chars = set(stops)
        for step in range(max_new):
            h = st[-1][0]
            lg = self.logits(h)
            idx, probs = self._sample(lg, temp, top_k, ids, blocked)
            ch = self.itos[idx]
            if trace:
                topn = np.argsort(-probs)[:5]
                p = float(probs[idx])
                ent = float(-(probs * np.log(probs + 1e-12)).sum())
                trace_rows.append({
                    "i": step,
                    "ch": ch,
                    "p": round(p, 4),
                    "ent": round(ent, 3),
                    "h": round(float(np.linalg.norm(h)), 2),
                    "top": [[self.itos[j], round(float(probs[j]), 4)] for j in topn],
                })
            produced.append(ch)
            ids.append(idx)
            st, _, gates = self.step(idx, st)
            if trace and gates:
                trace_rows[-1]["gates"] = [round(g, 3) for g in gates]
            tail = "".join(produced[-(len(stops)):])
            if tail == stops:
                produced = produced[:-len(stops)]
                break
            joined = "".join(produced)
            ends = sum(1 for c in joined if c in ("。", "！", "？"))
            if len(joined) >= 26 and ends >= 2:
                break
            if lang == "en":
                ends = joined.count(".") + joined.count("!") + joined.count("?")
                if len(joined) >= 60 and ends >= 2:
                    break
            joined_tail = "".join(produced[-8:])
            if any(k in joined_tail for k in ("\n用户", "\nUser", "【中文】", "【English】")):
                lead = ""
                for ch in ("\n", "【"):
                    p = "".join(produced).rfind(ch)
                    if p > 0:
                        lead = "".join(produced)[p:]
                if lead:
                    produced = produced[: len(produced) - len(lead)]
                break
            if len(produced) > 60 and "\n" in "".join(produced[-12:]) and len(set(produced[-40:])) < 8:
                break
        text = "".join(produced)
        for s in (STOP_ZH, STOP_EN):
            text = text.replace(s, "")
        ms = round((time.time() - t0) * 1000, 1)
        self.fire_count += 1
        return text.strip(), trace_rows, ms

    # ------------------------------------------------------------- adaptation
    def adapt(self, context, target, lr=0.055, epochs=2):
        """One online gradient step family on the output projection.

        Uses frozen LSTM hidden states computed from context+target, then optimises
        out_W directly on the correct answer. This is real (if narrow) learning: the
        correction immediately changes what the model prefers after the same context.
        """
        ids = [self.stoi.get(c, self.unk) for c in context]
        tids = [self.stoi.get(c, self.unk) for c in target]
        if not tids:
            return {"before": None, "after": None, "chars": 0}

        st = self.encode(ids)
        hiddens = []
        for t in tids:
            hiddens.append(st[-1][0].copy())
            st, _, _ = self.step(t, st)
        Hm = np.stack(hiddens)                       # (T, H)
        T = Hm.shape[0]
        onehot = np.zeros((T, self.V), dtype=np.float32)
        onehot[np.arange(T), tids] = 1.0

        def eval_loss():
            logits = Hm @ self.out_W.T               # (T, V)
            logits -= logits.max(axis=1, keepdims=True)
            e = np.exp(logits)
            p = e / e.sum(axis=1, keepdims=True)
            loss = -np.log(np.maximum(p[np.arange(T), tids], 1e-9)).mean()
            return float(loss), p

        before, p = eval_loss()
        for ep in range(epochs):
            grad = (p - onehot).T @ Hm / T          # (V, H)
            self.out_W -= lr * grad.astype(np.float32)
            before_, p = eval_loss()
            if ep == epochs - 1:
                after = before_
        self.adapt_stats["updates"] += 1
        self.adapt_stats["last_loss_before"] = round(before, 4)
        self.adapt_stats["last_loss_after"] = round(after, 4)
        return {"before": round(before, 4), "after": round(after, 4),
                "chars": T, "ppl_before": round(math.exp(before), 2),
                "ppl_after": round(math.exp(after), 2)}
