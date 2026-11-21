#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train a bilingual char-level LSTM on data/train.txt and export numpy weights.

The exported .npz is what the Render service loads: pure-numpy inference keeps the
free 512MB instance comfortable (no torch at runtime).
"""
import json, math, os, random, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODEL = os.path.join(ROOT, "model")
os.makedirs(MODEL, exist_ok=True)

EMB, HID, LAYERS = 128, 256, 2
BATCH, SEQ = 48, 144
STEPS = 4200
LR = 2.8e-3
UNK = "\ue000"

torch.set_num_threads(2)
random.seed(11)
np.random.seed(11)
torch.manual_seed(11)

text = open(os.path.join(DATA, "train.txt"), encoding="utf-8").read()
chars = sorted(set(text))
vocab = [UNK] + chars
stoi = {c: i for i, c in enumerate(vocab)}
V = len(vocab)
print(f"corpus {len(text):,} chars | vocab {V}")

arr = np.array([stoi.get(c, 0) for c in text], dtype=np.int32)
val_n = 200_000
train_arr, val_arr = arr[:-val_n], arr[-val_n:]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, EMB)
        self.lstm = nn.LSTM(EMB, HID, LAYERS, batch_first=True, dropout=0.12)
        self.out = nn.Linear(HID, V, bias=False)
        nn.init.normal_(self.emb.weight, 0, 0.02)

    def forward(self, x):
        h = self.emb(x)
        h, _ = self.lstm(h)
        return self.out(h)


net = Net()
print("params:", sum(p.numel() for p in net.parameters()) / 1e6, "M")
opt = torch.optim.AdamW(net.parameters(), lr=LR, betas=(0.9, 0.98), weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.08)
lossf = nn.CrossEntropyLoss()

def get_batch(a, b=BATCH, s=SEQ):
    ix = np.random.randint(0, len(a) - s - 1, size=b)
    x = np.stack([a[i:i + s] for i in ix])
    y = np.stack([a[i + 1:i + s + 1] for i in ix])
    return torch.from_numpy(x).long(), torch.from_numpy(y).long()

def evaluate():
    net.eval()
    with torch.no_grad():
        losses = []
        for _ in range(12):
            x, y = get_batch(val_arr)
            logits = net(x)
            losses.append(lossf(logits.reshape(-1, V), y.reshape(-1)).item())
    net.train()
    return float(np.mean(losses))

t0 = time.time()
curve, best = [], 9e9
for step in range(1, STEPS + 1):
    x, y = get_batch(train_arr)
    logits = net(x)
    loss = lossf(logits.reshape(-1, V), y.reshape(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 100 == 0:
        v = evaluate()
        curve.append({"step": step, "train_loss": round(loss.item(), 4),
                      "val_loss": round(v, 4), "ppl": round(math.exp(v), 2),
                      "lr": round(sched.get_last_lr()[0], 5),
                      "elapsed_s": round(time.time() - t0, 1)})
        print(curve[-1], flush=True)
        if v < best:
            best = v
            torch.save(net.state_dict(), os.path.join(MODEL, "_torch_best.pt"))

print("final val:", evaluate(), "best:", best, "time:", round(time.time() - t0))

# ---------------------------------------------------------------- export
net.load_state_dict(torch.load(os.path.join(MODEL, "_torch_best.pt")))
net.eval()
sd = net.state_dict()
npz = {
    "emb": sd["emb.weight"].numpy().astype(np.float32),
    "l0_W": sd["lstm.weight_ih_l0"].numpy().astype(np.float32),
    "l0_U": sd["lstm.weight_hh_l0"].numpy().astype(np.float32),
    "l0_b": (sd["lstm.bias_ih_l0"] + sd["lstm.bias_hh_l0"]).numpy().astype(np.float32),
    "l1_W": sd["lstm.weight_ih_l1"].numpy().astype(np.float32),
    "l1_U": sd["lstm.weight_hh_l1"].numpy().astype(np.float32),
    "l1_b": (sd["lstm.bias_ih_l1"] + sd["lstm.bias_hh_l1"]).numpy().astype(np.float32),
    "out_W": sd["out.weight"].numpy().astype(np.float32),
}
np.savez_compressed(os.path.join(MODEL, "lstm_weights.npz"), **npz)
json.dump(vocab, open(os.path.join(MODEL, "vocab.json"), "w", encoding="utf-8"), ensure_ascii=False)

meta = {
    "vocab_size": V, "emb": EMB, "hidden": HID, "layers": LAYERS,
    "params": int(sum(p.numel() for p in net.parameters())),
    "corpus_chars": len(text), "train_steps": STEPS, "best_val_loss": round(best, 4),
    "best_val_ppl": round(math.exp(best), 2), "curve": curve,
    "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "arch": f"Embedding({V},{EMB}) -> LSTM({EMB},{HID},layers={LAYERS}) -> tied Linear({HID},{V})",
}
json.dump(meta, open(os.path.join(MODEL, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("exported:", os.path.getsize(os.path.join(MODEL, "lstm_weights.npz")) / 1e6, "MB")
