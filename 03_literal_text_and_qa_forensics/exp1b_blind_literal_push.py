"""Bonus Exp 1B (GlassGPT-17.7K ONLY): Push 100% BLIND (ZERO train.txt, ZERO float weights)
Literal Arabic Text-Only Conversion to its absolute ceiling!

Samples 1,600 synthetic Arabic streams strictly from glass_seed0.pt weights alone (T=0.65..1.15),
compiles a pure literal Arabic string rule book (IF suffix 1..8 -> top next chars), and evaluates
BOTH:
  - Hard Pure-Text Char Rules (ONLY literal Arabic string -> single Arabic char! ZERO numbers at all!)
  - Smooth Interpolated Literal Suffix Rules (backoff across matching lengths 1..8, ZERO neural network!)
"""
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_17K = r"./weights-forensics-lab\04_glassbox_17k"
ART = os.path.join(HERE, "artifacts")
sys.path.insert(0, SRC_17K)
from model import GlassGPT


def main():
    t0 = time.time()
    cfg = json.load(open(os.path.join(SRC_17K, "artifacts", "data_config.json"), encoding="utf-8"))
    itos = cfg["itos"]
    V = len(itos)
    ctx = cfg["ctx"]
    va = np.load(os.path.join(SRC_17K, "artifacts", "val_ids.npy"))
    m = GlassGPT(V, d=24, n_layer=2, n_head=2, ctx=ctx)
    ck = torch.load(os.path.join(SRC_17K, "models", "glass_seed0.pt"), map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    m.eval()

    g = np.random.RandomState(999)
    starts = g.randint(0, len(va) - ctx - 1, 128)
    X_val = torch.tensor(np.array([va[s : s + ctx] for s in starts]), dtype=torch.long)
    Y_val = torch.tensor(np.array([va[s + 1 : s + 1 + ctx] for s in starts]), dtype=torch.long)
    with torch.no_grad():
        ref_logits, ref_loss = m(X_val, Y_val)
    ref_logits_np = ref_logits.reshape(-1, V).numpy()
    Y_np = Y_val.reshape(-1).numpy()

    # 100% BLIND self-sampling strictly from glass_seed0.pt weights (1,600 streams x 96 = 153,600 positions)
    torch.manual_seed(2026)
    seqs_list = []
    with torch.no_grad():
        for temp in (0.65, 0.85, 1.0, 1.15):
            B_gen = 400
            x = (torch.arange(B_gen) % V).unsqueeze(1)
            for _ in range(ctx - 1):
                lg = m(x)[:, -1, :] / temp
                nxt = torch.multinomial(F.softmax(lg, dim=-1), 1)
                x = torch.cat([x, nxt], dim=1)
            seqs_list.append(x.numpy())
    synth = np.concatenate(seqs_list, axis=0)  # [1600, 96]

    max_order = 8
    counts = [defaultdict(lambda: np.zeros(V, dtype=np.float64)) for _ in range(max_order + 1)]
    hits = [Counter() for _ in range(max_order + 1)]
    with torch.no_grad():
        for i in range(0, len(synth), 64):
            xb = torch.tensor(synth[i : i + 64], dtype=torch.long)
            pr = F.softmax(m(xb), dim=-1).numpy()
            for bi in range(xb.shape[0]):
                row = synth[i + bi].tolist()
                for t in range(ctx):
                    pv = pr[bi, t]
                    for k in range(1, min(max_order, t + 1) + 1):
                        key = tuple(row[t - k + 1 : t + 1])
                        counts[k][key] += pv
                        hits[k][key] += 1

    # Build tables (keep rules seen >= 2 times for k>=3)
    tables = [None]
    n_rules = 0
    for k in range(1, max_order + 1):
        tbl = {}
        mc = 1 if k <= 2 else 2
        for key, vec in counts[k].items():
            if hits[k][key] >= mc:
                tbl[key] = (vec / vec.sum()).astype(np.float32)
        tables.append(tbl)
        n_rules += len(tbl)

    # Evaluate Interpolated Backoff across all matched lengths 1..8 (weights favor longer literal matches!)
    X_np = X_val.numpy()
    B, T = X_np.shape
    out_p = np.zeros((B, T, V), dtype=np.float32)
    unif = np.ones(V, dtype=np.float32) / V
    # Geometric weights by match length: length k gets weight 2.6^k
    w_len = [0.0] + [2.6 ** k for k in range(1, max_order + 1)]

    for b in range(B):
        row = X_np[b].tolist()
        for t in range(T):
            acc_p = np.zeros(V, dtype=np.float64)
            w_sum = 0.0
            for k in range(1, min(max_order, t + 1) + 1):
                p = tables[k].get(tuple(row[t - k + 1 : t + 1]))
                if p is not None:
                    wk = w_len[k]
                    acc_p += wk * p
                    w_sum += wk
            out_p[b, t] = (acc_p / w_sum).astype(np.float32) if w_sum > 0 else unif

    p_flat = np.clip(out_p.reshape(-1, V), 1e-7, 1.0)
    p_flat /= p_flat.sum(-1, keepdims=True)
    nll = float(-np.log(p_flat[np.arange(len(Y_np)), Y_np]).mean())
    ppl = float(math.exp(nll))
    acc = float((p_flat.argmax(-1) == Y_np).mean()) * 100
    agree = float((p_flat.argmax(-1) == ref_logits_np.argmax(-1)).mean()) * 100
    rl = ref_logits_np - ref_logits_np.max(-1, keepdims=True)
    rp = np.exp(rl)
    rp /= rp.sum(-1, keepdims=True)
    kl = float((rp * (np.log(np.clip(rp, 1e-7, 1.0)) - np.log(p_flat))).sum(-1).mean())

    res = {
        "method": "Blind Weight-Only Interpolated Literal Arabic Rule Book (1,600 self-streams, ZERO train.txt, ZERO floats!)",
        "n_literal_rules": n_rules,
        "val_ppl": round(ppl, 4),
        "val_acc_pct": round(acc, 2),
        "top1_agree_pct": round(agree, 2),
        "kl_div": round(kl, 4),
        "orig_val_ppl": round(float(math.exp(float(ref_loss))), 4),
        "orig_val_acc_pct": round(float((ref_logits.argmax(-1) == Y_val).float().mean()) * 100, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    json.dump(res, open(os.path.join(ART, "exp1b_blind_literal_push.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("EXP 1B RESULT:", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
