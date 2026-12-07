"""neural_dedup/crosscoder.py
3-Cage Cross-Tokenizer Alignment & Unbiased Joint Top-K Sparse Monosemantic Crosscoder.
Inspects shared duplicate concepts vs family-unique concepts across ANY 3 causal LMs
(even from completely different families, tokenizers, and hidden dimensions).
"""
import os
import re
import gc
import json
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

DOMAIN_NAMES = ["Physics/Astro", "CS/Python", "Math/Logic", "History/World"]
DEFAULT_PROBES = [
    (0, "Newtonian gravity describes how massive planets orbit stars along elliptical paths governed by inverse square attraction."),
    (0, "Electromagnetic waves travel through vacuum at the speed of light and carry quantized photon energy proportional to frequency."),
    (0, "Black holes curve spacetime so strongly that neither matter nor radiation can escape beyond the event horizon."),
    (0, "Gravitational lensing bends light rays from background galaxies when passing near massive dark matter clusters."),
    (1, "Binary search locates a target integer inside a sorted array in logarithmic time by halving the search interval."),
    (1, "Hash tables provide constant average time dictionary lookups by mapping string keys through deterministic hash functions."),
    (1, "Buffer overflow vulnerabilities occur when unsafe memory writes overwrite adjacent stack frames and return addresses."),
    (1, "Operating system kernels enforce virtual memory isolation and preemptive thread scheduling across multicore processors."),
    (2, "Two orthogonal vectors in Euclidean space have an inner dot product strictly equal to zero by definition."),
    (2, "Every positive integer greater than one decomposes uniquely into a product of prime numbers up to ordering."),
    (2, "The definite integral computes the signed geometric area trapped between a continuous curve and the horizontal axis."),
    (2, "Convex optimization guarantees that any local minimum of a smooth convex objective function is globally optimal."),
    (3, "Riyadh is the capital city of Saudi Arabia and sits on a wide desert plateau in the Arabian Peninsula."),
    (3, "The Silk Road connected Chinese textile workshops with Persian merchants and Mediterranean ports across Central Asia."),
    (3, "World religions share ethical traditions emphasizing compassion, charity, community justice, and reverence for sacred texts."),
    (3, "Arabic morphology derives rich families of nouns and verbs systematically from three letter consonantal root patterns."),
]


def _extract_deep_spans(model_id, probes, device, dtype):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()
    li = max(1, int(round(0.95 * model.config.num_hidden_layers)))
    vecs, meta = [], []
    with torch.no_grad():
        for si, (dom, text) in enumerate(probes):
            spans = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"[A-Za-z0-9]+", text)]
            enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
            inp = torch.tensor([enc["input_ids"]], dtype=torch.long, device=device)
            hs = model(input_ids=inp, output_hidden_states=True, use_cache=False).hidden_states[li]
            for cs, ce, word in spans:
                hit = None
                for ti, (os_, oe_) in enumerate(enc["offset_mapping"]):
                    if oe_ > cs and os_ < ce:
                        hit = ti
                if hit is not None:
                    vecs.append(hs[0, hit, :].float().cpu().numpy())
                    meta.append((si, cs, ce, dom, word))
    del model, tok
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()
    return np.stack(vecs, axis=0), meta


def _pca_norm(H, k=128):
    Hc = H - H.mean(0, keepdims=True)
    _, S, Vt = np.linalg.svd(Hc, full_matrices=False)
    k = min(k, Vt.shape[0])
    P = (Hc @ Vt[:k].T).astype(np.float32)
    sc = float(np.mean(np.linalg.norm(P, axis=1))) + 1e-8
    return P / sc


def inspect_three_cages(model_a, model_b, model_c, out_dir, n_features=256, top_k=8, steps=700, device=None):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    print(f"[neural-dedup] Extracting aligned deep spans for 3 cages on {device}...", flush=True)
    HA, mA = _extract_deep_spans(model_a, DEFAULT_PROBES, device, dtype)
    HB, mB = _extract_deep_spans(model_b, DEFAULT_PROBES, device, dtype)
    HC, mC = _extract_deep_spans(model_c, DEFAULT_PROBES, device, dtype)

    idxA = {(x[0], x[1], x[2]): i for i, x in enumerate(mA)}
    idxB = {(x[0], x[1], x[2]): i for i, x in enumerate(mB)}
    idxC = {(x[0], x[1], x[2]): i for i, x in enumerate(mC)}
    keys = [k for k in idxA if k in idxB and k in idxC]
    HA = HA[[idxA[k] for k in keys]]
    HB = HB[[idxB[k] for k in keys]]
    HC = HC[[idxC[k] for k in keys]]
    doms = np.array([mA[idxA[k]][3] for k in keys])
    words = [mA[idxA[k]][4] for k in keys]

    k_pca = min(128, HA.shape[0] - 2, HA.shape[1], HB.shape[1], HC.shape[1])
    PA, PB, PC = _pca_norm(HA, k_pca), _pca_norm(HB, k_pca), _pca_norm(HC, k_pca)

    # Raw polysemantic purity on Anchor A
    HA_abs = np.abs(HA - HA.mean(0, keepdims=True))
    raw_p = [float(dm.max() / dm.sum()) for j in range(HA.shape[1])
             for dm in [np.array([HA_abs[doms == d_, j].mean() for d_ in range(4)])] if dm.sum() > 1e-8]

    X_cat = torch.tensor(np.concatenate([PA, PB, PC], axis=1), dtype=torch.float32, device=device)
    torch.manual_seed(42)
    W_enc = nn.Parameter(torch.randn(3 * k_pca, n_features, device=device) / math.sqrt(3 * k_pca))
    b_enc = nn.Parameter(torch.zeros(n_features, device=device))
    W_dec = nn.Parameter(torch.randn(n_features, 3 * k_pca, device=device) / math.sqrt(n_features))
    opt = torch.optim.Adam([W_enc, b_enc, W_dec], lr=4e-3)
    for _ in range(steps):
        idx = torch.randint(0, X_cat.shape[0], (min(128, X_cat.shape[0]),), device=device)
        xb = X_cat[idx]
        pre = F.relu(xb @ W_enc + b_enc)
        vals, ti = torch.topk(pre, k=top_k, dim=1)
        z = torch.zeros_like(pre).scatter_(1, ti, vals)
        wd_n = W_dec / W_dec.norm(dim=1, keepdim=True).clamp_min(1e-6)
        loss = F.mse_loss(z @ wd_n, xb)
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        pre = F.relu(X_cat @ W_enc + b_enc)
        vals, ti = torch.topk(pre, k=top_k, dim=1)
        Z = torch.zeros_like(pre).scatter_(1, ti, vals)
        wd_n = W_dec / W_dec.norm(dim=1, keepdim=True).clamp_min(1e-6)
        r2 = 1.0 - float(((X_cat - Z @ wd_n) ** 2).sum() / ((X_cat - X_cat.mean(0)) ** 2).sum())

    Z_np = Z.cpu().numpy()
    DA, DB, DC = wd_n[:, :k_pca].cpu().numpy(), wd_n[:, k_pca:2*k_pca].cpu().numpy(), wd_n[:, 2*k_pca:].cpu().numpy()
    counts = {"shared_all3": 0, "shared_2": 0, "unique_A": 0, "unique_B": 0, "unique_C": 0, "dead": 0}
    cc_p, lines = [], []
    for f in range(n_features):
        act = Z_np[:, f]
        if int((act > 0).sum()) < 3:
            counts["dead"] += 1; continue
        eA, eB, eC = float(np.linalg.norm(DA[f])), float(np.linalg.norm(DB[f])), float(np.linalg.norm(DC[f]))
        et = eA + eB + eC + 1e-8
        pA, pB, pC = eA / et, eB / et, eC / et
        if pA >= 0.45 and max(pB, pC) <= 0.32: cat = "unique_A"
        elif pB >= 0.45 and max(pA, pC) <= 0.32: cat = "unique_B"
        elif pC >= 0.45 and max(pA, pB) <= 0.32: cat = "unique_C"
        elif min(pA, pB, pC) >= 0.24: cat = "shared_all3"
        else: cat = "shared_2"
        counts[cat] += 1
        dm = np.array([act[doms == d_].mean() for d_ in range(4)])
        pur = float(dm.max() / max(1e-8, dm.sum()))
        cc_p.append(pur)
        tw = list(dict.fromkeys(words[int(i)] for i in np.argsort(-act)[:6]))[:5]
        lines.append((pur, f"[F{f:03d} | {cat:11s} | Purity={pur:.2f} | {DOMAIN_NAMES[int(np.argmax(dm))]:13s}] A={pA*100:4.1f}% B={pB*100:4.1f}% C={pC*100:4.1f}% | words={tw}"))

    alive = n_features - counts["dead"]
    shared_pct = round(100.0 * (counts["shared_all3"] + counts["shared_2"]) / max(1, alive), 1)
    rep = {
        "models": {"cage_A": model_a, "cage_B": model_b, "cage_C": model_c},
        "aligned_spans": len(keys), "alive_features": alive, "reconstruction_r2": round(r2, 4),
        "raw_neuron_mean_purity": round(float(np.mean(raw_p)), 4),
        "crosscoder_mean_purity": round(float(np.mean(cc_p)), 4),
        "shared_duplicate_pct": shared_pct,
        "counts": counts, "sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "3cage_crosscoder_report.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    lines.sort(reverse=True)
    with open(os.path.join(out_dir, "3cage_concept_book.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(x[1] for x in lines[:50]) + "\n")
    print(f"[neural-dedup] 3-Cage Inspection DONE in {rep['sec']}s | R2={r2:.3f} | Purity: {rep['raw_neuron_mean_purity']:.3f} -> {rep['crosscoder_mean_purity']:.3f} | Shared={shared_pct}%", flush=True)
    return rep
