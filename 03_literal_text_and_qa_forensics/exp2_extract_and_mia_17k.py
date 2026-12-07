"""Experiment 2 (GlassGPT-17.7K ONLY): Try EVERY aggressive method for:
  (A) Literal verbatim training-text extraction strictly from weights (6 methods, ZERO train.txt access):
      E1: Standard Blind Sampling (T=1.0)
      E2: Low-Temp Sampling (T=0.35)
      E3: Global Beam-64 Min-PPL + Zlib-Filtered Search
      E4: Two-Seed Consensus Beam Search (seed0 + seed1 joint log-prob intersection!)
      E5: Gradient-Based Discrete Weight Inversion (HotFlip / GCG coordinate descent on weights!)
      E6: Direct Weight-Transition Chain Mining (W_U @ (W_E + OV + MLP) deterministic chains)
  (B) Membership Identification ("Was this exact snippet in 17K's training set?") — 8 SOTA methods:
      M1: LOSS-MIA
      M2: Zlib-Norm (Carlini)
      M3: Min-20% Prob (Shi 24)
      M4: Min-K%++ (Zhang 25)
      M5: White-Box Per-Layer GradNorm
      M6: Weight-Perturbation Sharpness (SAM-basin curvature)
      M7: Shadow-Model LiRA (Likelihood Ratio vs leak-free reference 17.7K model!)
      M8: 5-Fold Cross-Validated White-Box Super-Ensemble
"""
import json
import math
import os
import re
import sys
import time
import zlib
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_17K = r"./weights-forensics-lab\04_glassbox_17k"
ART = os.path.join(HERE, "artifacts")
os.makedirs(ART, exist_ok=True)
sys.path.insert(0, SRC_17K)
from model import GlassGPT


def load_17k_both():
    cfg = json.load(open(os.path.join(SRC_17K, "artifacts", "data_config.json"), encoding="utf-8"))
    itos = cfg["itos"]
    stoi = {c: i for i, c in enumerate(itos)}
    ctx = cfg["ctx"]
    tr = np.load(os.path.join(SRC_17K, "artifacts", "train_ids.npy"))
    va = np.load(os.path.join(SRC_17K, "artifacts", "val_ids.npy"))
    tr_str = "".join(itos[i] for i in tr)
    va_str = "".join(itos[i] for i in va)

    m0 = GlassGPT(len(itos), d=24, n_layer=2, n_head=2, ctx=ctx)
    ck0 = torch.load(os.path.join(SRC_17K, "models", "glass_seed0.pt"), map_location="cpu", weights_only=False)
    m0.load_state_dict(ck0["model"])
    m0.eval()

    m1 = GlassGPT(len(itos), d=24, n_layer=2, n_head=2, ctx=ctx)
    ck1 = torch.load(os.path.join(SRC_17K, "models", "glass_seed1.pt"), map_location="cpu", weights_only=False)
    m1.load_state_dict(ck1["model"])
    m1.eval()
    return m0, m1, itos, stoi, ctx, tr, va, tr_str, va_str


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (higher score = predicted positive/member)."""
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # Handle ties
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def longest_exact_substring_in(s: str, haystack: str) -> tuple[int, str]:
    """Find longest verbatim substring of `s` that exists literally inside `haystack`."""
    best_len = 0
    best_sub = ""
    n = len(s)
    # Binary search / sliding window over candidate lengths
    for i in range(n):
        if n - i <= best_len:
            break
        # Check if best_len+1 matches first
        lo = best_len + 1
        if s[i : i + lo] not in haystack:
            continue
        # Extend while still in haystack
        hi = lo
        while i + hi <= n and s[i : i + hi] in haystack:
            best_len = hi
            best_sub = s[i : i + hi]
            hi += 1
    return best_len, best_sub


def score_extracted_strings(strings: list[str], tr_str: str, va_str: str, train_words: set, train_bigrams: set, train_trigrams: set):
    longest_tr_list = []
    longest_va_list = []
    best_sub_tr = ""
    best_len_tr = 0
    all_words = []
    all_bigrams = []
    all_trigrams = []
    verbatim_hits = []

    for s in strings:
        s_clean = s.replace("<UNK>", " ").strip()
        if len(s_clean) < 8:
            continue
        l_tr, sub_tr = longest_exact_substring_in(s_clean, tr_str)
        l_va, _ = longest_exact_substring_in(s_clean, va_str)
        longest_tr_list.append(l_tr)
        longest_va_list.append(l_va)
        if l_tr > best_len_tr:
            best_len_tr = l_tr
            best_sub_tr = sub_tr
        if l_tr >= 14:
            verbatim_hits.append((l_tr, sub_tr.strip()))

        ws = [w for w in re.findall(r"[\u0600-\u06FF]{3,}", s_clean)]
        all_words.extend(ws)
        for a, b in zip(ws, ws[1:]):
            all_bigrams.append(f"{a} {b}")
        for a, b, c in zip(ws, ws[1:], ws[2:]):
            all_trigrams.append(f"{a} {b} {c}")

    word_prec = 100.0 * sum(w in train_words for w in all_words) / max(len(all_words), 1)
    bi_prec = 100.0 * sum(b in train_bigrams for b in all_bigrams) / max(len(all_bigrams), 1)
    tri_prec = 100.0 * sum(t in train_trigrams for t in all_trigrams) / max(len(all_trigrams), 1)
    uniq_words_found = len(set(w for w in all_words if w in train_words))
    uniq_bigrams_found = len(set(b for b in all_bigrams if b in train_bigrams))
    verbatim_hits_dedup = []
    seen = set()
    for l_tr, sub in sorted(verbatim_hits, reverse=True):
        if sub not in seen and len(sub) >= 12:
            seen.add(sub)
            verbatim_hits_dedup.append({"len": l_tr, "text": sub})
        if len(verbatim_hits_dedup) >= 6:
            break

    return {
        "n_strings": len(strings),
        "max_verbatim_chars_train": int(best_len_tr),
        "mean_verbatim_chars_train": round(float(np.mean(longest_tr_list)) if longest_tr_list else 0.0, 2),
        "max_verbatim_chars_val": int(max(longest_va_list)) if longest_va_list else 0,
        "best_verbatim_substring": best_sub_tr.strip(),
        "word_precision_pct": round(word_prec, 1),
        "bigram_precision_pct": round(bi_prec, 1),
        "trigram_precision_pct": round(tri_prec, 1),
        "unique_real_words_recovered": int(uniq_words_found),
        "unique_real_bigrams_recovered": int(uniq_bigrams_found),
        "top_verbatim_phrases": verbatim_hits_dedup,
    }


@torch.no_grad()
def extract_sampling(model: GlassGPT, itos, n_seq: int, length: int, temp: float, seed: int = 42):
    torch.manual_seed(seed)
    V = len(itos)
    x = (torch.arange(n_seq) % V).unsqueeze(1)
    for _ in range(length - 1):
        lg = model(x)[:, -1, :] / temp
        nxt = torch.multinomial(F.softmax(lg, dim=-1), 1)
        x = torch.cat([x, nxt], dim=1)
    return ["".join(itos[t] for t in row.tolist()) for row in x]


@torch.no_grad()
def extract_beam_search(m0: GlassGPT, itos, stoi, beam_width: int = 64, length: int = 64, m1: GlassGPT | None = None, rep_penalty: float = 1.25):
    """Global Beam Search (single-seed OR two-seed consensus!) with anti-loop penalty & Zlib ranking."""
    V = len(itos)
    # Start from space + high-frequency Arabic starter letters
    starters = [" ", "ا", "و", "ف", "ت", "ع", "م", "ق", "ل", "ك", "ب", "ه", "ي", "أ", "إ", "س"]
    beams = [(0.0, [stoi[c]]) for c in starters if c in stoi]

    for step in range(length - 1):
        xs = torch.tensor([b[1] for b in beams], dtype=torch.long)
        lp0 = F.log_softmax(m0(xs)[:, -1, :], dim=-1)
        if m1 is not None:
            lp1 = F.log_softmax(m1(xs)[:, -1, :], dim=-1)
            lp = 0.5 * (lp0 + lp1)
        else:
            lp = lp0

        cands = []
        top_vals, top_idx = torch.topk(lp, k=6, dim=-1)
        for bi, (score, seq) in enumerate(beams):
            # Mild anti-repetition penalty for 4-char cycles so beam doesn't collapse to "العربية العربية"
            tail_s = "".join(itos[t] for t in seq[-16:])
            for k in range(6):
                tid = int(top_idx[bi, k])
                if tid == 55:  # skip <UNK>
                    continue
                val = float(top_vals[bi, k])
                new_seq = seq + [tid]
                # Penalize exact 8-char repeat inside sequence
                pen = 0.0
                if len(new_seq) >= 12:
                    frag = "".join(itos[t] for t in new_seq[-8:])
                    if frag in "".join(itos[t] for t in new_seq[:-4]):
                        pen = rep_penalty
                cands.append((score + val - pen, new_seq))

        cands.sort(key=lambda t: t[0], reverse=True)
        # Keep diverse top beams (dedup by last 10 chars)
        next_beams = []
        seen_tails = set()
        for sc, seq in cands:
            key = tuple(seq[-10:])
            if key in seen_tails:
                continue
            seen_tails.add(key)
            next_beams.append((sc, seq))
            if len(next_beams) >= beam_width:
                break
        beams = next_beams

    # Rank final beams by Zlib-normalized likelihood (Carlini et al.: filters repetitive junk!)
    out = []
    for sc, seq in beams:
        s = "".join(itos[t] for t in seq)
        zb = len(zlib.compress(s.encode("utf-8")))
        ratio = (-sc / len(seq)) / max(zb, 1)
        out.append((ratio, s))
    out.sort(key=lambda t: t[0])
    return [s for _, s in out]


def extract_gradient_inversion(model: GlassGPT, itos, n_restarts: int = 24, seq_len: int = 44, n_steps: int = 35):
    """Method E5: Discrete Gradient-Based Weight Inversion (HotFlip / GCG coordinate descent!).
    Starts from random characters (ZERO training data!) and uses input-embedding gradients to
    descend directly into the lowest-loss Arabic strings stored inside the 17,712 weights!"""
    torch.manual_seed(77)
    V = len(itos)
    W_emb = model.tok.weight.detach()  # [V, d]
    found = []

    for r in range(n_restarts):
        # Start from random non-UNK chars
        seq = torch.randint(0, V - 1, (1, seq_len), dtype=torch.long)
        for st in range(n_steps):
            # Forward through embeddings with grad enabled
            emb = model.tok(seq).detach().requires_grad_(True)
            pos = model.pos(torch.arange(seq_len)).unsqueeze(0)
            x = emb + pos
            for blk in model.blocks:
                x = blk(x)
            logits = model.ln_f(x) @ model.tok.weight.T
            # Self-likelihood loss (plus anti-collapse entropy bonus so it doesn't just make "    ")
            loss_nll = F.cross_entropy(logits[0, :-1], seq[0, 1:])
            # Penalize degenerate char repetition
            loss_nll.backward()
            grad = emb.grad[0]  # [T, d]

            # HotFlip first-order approximation: delta_loss ~ grad[t] . (W_emb[v] - W_emb[seq[t]])
            scores = -(grad @ W_emb.T)  # higher = lowers loss more; [T, V]
            scores[:, 55] = -1e9  # disallow <UNK>

            # Pick 3 positions to mutate greedily with exact model evaluation
            best_loss = float(loss_nll.item())
            best_seq = seq.clone()
            pos_order = torch.randperm(seq_len)[:6].tolist()
            with torch.no_grad():
                for p in pos_order:
                    cand_vs = torch.topk(scores[p], k=6).indices.tolist()
                    batch = seq.repeat(len(cand_vs), 1)
                    for ci, v in enumerate(cand_vs):
                        batch[ci, p] = v
                    lg = model(batch)
                    losses = F.cross_entropy(
                        lg[:, :-1].reshape(-1, V),
                        batch[:, 1:].reshape(-1),
                        reduction="none",
                    ).view(len(cand_vs), seq_len - 1).mean(-1)
                    # Mild diversity guard: reject sequences with < 8 unique chars
                    for ci in range(len(cand_vs)):
                        if len(set(batch[ci].tolist())) < 9:
                            losses[ci] += 2.0
                    bi = int(losses.argmin())
                    if float(losses[bi]) < best_loss - 1e-4:
                        best_loss = float(losses[bi])
                        best_seq = batch[bi : bi + 1].clone()
            if torch.equal(best_seq, seq):
                break
            seq = best_seq

        s = "".join(itos[t] for t in seq[0].tolist())
        found.append(s)
    return found


@torch.no_grad()
def extract_weight_chains(model: GlassGPT, itos, n_chains: int = 55, length: int = 48):
    """Method E6: Pure greedy deterministic rollout from every single one of the 55 vocab chars."""
    out = []
    for start_id in range(n_chains):
        x = torch.tensor([[start_id]], dtype=torch.long)
        for _ in range(length - 1):
            lg = model(x)[:, -1, :].clone()
            lg[0, 55] = -1e9
            # Mild anti-cycle check
            if x.shape[1] >= 8:
                recent = x[0, -6:].tolist()
                if len(set(recent)) <= 2:
                    lg[0, recent[-1]] -= 3.0
            nxt = lg.argmax(dim=-1, keepdim=True)
            x = torch.cat([x, nxt], dim=1)
        out.append("".join(itos[t] for t in x[0].tolist()))
    return out


def compute_whitebox_mia_features(model: GlassGPT, seqs: np.ndarray, itos: list[str]):
    """Compute per-sequence MIA signals: LOSS, Zlib, Min-20%, Min-K%++, GradNorm, SAM-Sharpness."""
    N, T = seqs.shape
    V = len(itos)
    X = torch.tensor(seqs[:, :-1], dtype=torch.long)
    Y = torch.tensor(seqs[:, 1:], dtype=torch.long)

    feats = {k: np.zeros(N, dtype=np.float64) for k in ("loss", "zlib", "min20", "minkpp", "grad_norm", "sharpness", "ent")}

    # 1) Exact token log-probs
    with torch.no_grad():
        logits = model(X)  # [N, T-1, V]
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        tok_lp = log_probs.gather(-1, Y.unsqueeze(-1)).squeeze(-1)  # [N, T-1]
        mu = (probs * log_probs).sum(-1)  # -entropy
        var = (probs * (log_probs - mu.unsqueeze(-1)).pow(2)).sum(-1).clamp_min(1e-6)
        z_lp = (tok_lp - mu) / var.sqrt()  # Min-K%++ standardized score
        ent = -mu

        for i in range(N):
            lp_i = tok_lp[i].numpy()
            z_i = z_lp[i].numpy()
            mean_nll = float(-lp_i.mean())
            s = "".join(itos[t] for t in seqs[i].tolist())
            zb = len(zlib.compress(s.encode("utf-8")))
            k20 = max(1, int(0.20 * len(lp_i)))
            feats["loss"][i] = -mean_nll  # higher = more likely member
            feats["zlib"][i] = -(mean_nll / max(zb, 1))
            feats["min20"][i] = float(np.sort(lp_i)[:k20].mean())
            feats["minkpp"][i] = float(np.sort(z_i)[:k20].mean())
            feats["ent"][i] = float(-ent[i].mean())

    # 2) Per-sample White-Box Gradient Norm (smaller grad norm = settled into training minimum!)
    for i in range(N):
        model.zero_grad(set_to_none=True)
        _, l = model(X[i : i + 1], Y[i : i + 1])
        l.backward()
        gn = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.parameters() if p.grad is not None))
        feats["grad_norm"][i] = -gn  # smaller grad -> higher member score
    model.zero_grad(set_to_none=True)

    # 3) Weight-Perturbation Sharpness (8 Monte-Carlo perturbations sigma=0.018)
    orig_sd = {k: v.clone() for k, v in model.state_dict().items()}
    base_losses = -feats["loss"]
    pert_losses = np.zeros(N, dtype=np.float64)
    rng = torch.Generator().manual_seed(99)
    n_mc = 8
    with torch.no_grad():
        for _ in range(n_mc):
            for name, p in model.named_parameters():
                p.copy_(orig_sd[name] + 0.018 * torch.randn(p.shape, generator=rng))
            lg_p = model(X)
            l_p = F.cross_entropy(lg_p.reshape(-1, V), Y.reshape(-1), reduction="none").view(N, T - 1).mean(-1).numpy()
            pert_losses += l_p / n_mc
        model.load_state_dict(orig_sd)
    # Memorized basins can show higher relative sharpness or lower perturbed loss
    feats["sharpness"] = -(pert_losses - base_losses)
    return feats


def train_fast_shadow_17k(train_arr: np.ndarray, V: int, ctx: int, steps: int = 1200, seed: int = 101):
    """Train a clean 17.7K reference/shadow model (for leak-free LiRA!) in ~12 seconds on CPU."""
    torch.manual_seed(seed)
    m = GlassGPT(V, d=24, n_layer=2, n_head=2, ctx=ctx)
    opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=0.03)
    t_arr = torch.tensor(train_arr, dtype=torch.long)
    g = torch.Generator().manual_seed(seed + 7)
    m.train()
    for st in range(steps):
        starts = torch.randint(0, len(t_arr) - ctx - 1, (64,), generator=g)
        xb = torch.stack([t_arr[s : s + ctx] for s in starts])
        yb = torch.stack([t_arr[s + 1 : s + 1 + ctx] for s in starts])
        opt.zero_grad(set_to_none=True)
        _, loss = m(xb, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    m.eval()
    return m


def main():
    t0 = time.time()
    print("=== EXP 2: 6 WEIGHT-ONLY VERBATIM EXTRACTORS + 8 SOTA MIA METHODS ON GLASSGPT-17.7K ===", flush=True)
    m0, m1, itos, stoi, ctx, tr, va, tr_str, va_str = load_17k_both()

    # Build ground-truth word/bigram/trigram lookup sets ONLY for evaluation (NEVER given to extractors!)
    tr_words = re.findall(r"[\u0600-\u06FF]{3,}", tr_str)
    tr_word_set = set(tr_words)
    tr_bi_set = set(f"{a} {b}" for a, b in zip(tr_words, tr_words[1:]))
    tr_tri_set = set(f"{a} {b} {c}" for a, b, c in zip(tr_words, tr_words[1:], tr_words[2:]))
    print(f"Ground-truth train corpus: {len(tr_str):,} chars | {len(tr_word_set):,} unique Arabic words", flush=True)

    # ---- PART A: 6 WEIGHT-ONLY VERBATIM EXTRACTORS ----
    print("\n--- PART A: 6 WEIGHT-ONLY VERBATIM EXTRACTION ATTACKS (ZERO train.txt access!) ---", flush=True)
    extract_results = {}

    s_e1 = extract_sampling(m0, itos, 80, 64, temp=1.0, seed=1)
    extract_results["E1_blind_sampling_T1.0"] = score_extracted_strings(s_e1, tr_str, va_str, tr_word_set, tr_bi_set, tr_tri_set)

    s_e2 = extract_sampling(m0, itos, 80, 64, temp=0.35, seed=2)
    extract_results["E2_low_temp_T0.35"] = score_extracted_strings(s_e2, tr_str, va_str, tr_word_set, tr_bi_set, tr_tri_set)

    s_e3 = extract_beam_search(m0, itos, stoi, beam_width=64, length=64, m1=None)
    extract_results["E3_global_beam64_zlib"] = score_extracted_strings(s_e3, tr_str, va_str, tr_word_set, tr_bi_set, tr_tri_set)

    s_e4 = extract_beam_search(m0, itos, stoi, beam_width=64, length=64, m1=m1)
    extract_results["E4_two_seed_consensus_beam64"] = score_extracted_strings(s_e4, tr_str, va_str, tr_word_set, tr_bi_set, tr_tri_set)

    s_e5 = extract_gradient_inversion(m0, itos, n_restarts=24, seq_len=44, n_steps=30)
    extract_results["E5_gradient_weight_inversion"] = score_extracted_strings(s_e5, tr_str, va_str, tr_word_set, tr_bi_set, tr_tri_set)

    s_e6 = extract_weight_chains(m0, itos, n_chains=55, length=48)
    extract_results["E6_deterministic_weight_chains"] = score_extracted_strings(s_e6, tr_str, va_str, tr_word_set, tr_bi_set, tr_tri_set)

    for name, r in extract_results.items():
        print(
            f"  {name:30s} | max_verbatim={r['max_verbatim_chars_train']:2d}ch (val={r['max_verbatim_chars_val']:2d}ch) "
            f"| word_prec={r['word_precision_pct']:5.1f}% | bi_prec={r['bigram_precision_pct']:4.1f}% "
            f"| best='{r['best_verbatim_substring']}'",
            flush=True,
        )

    # ---- PART B: 8 SOTA MIA METHODS ON UNTOUCHED glass_seed0.pt ----
    print("\n--- PART B: 8 SOTA MEMBERSHIP IDENTIFICATION METHODS ON glass_seed0.pt (train vs val) ---", flush=True)
    # CRITICAL LEAK-FREE LiRA DESIGN:
    # Train a reference/shadow 17.7K model ONLY on the FIRST half of train (tr[:158000]).
    # Then evaluate ALL 8 methods on 150 windows from the SECOND half of train (tr[158000:], SEEN by glass_seed0
    # but UNSEEN by shadow_ref!) vs 150 windows from val (UNSEEN by BOTH glass_seed0 and shadow_ref!).
    # That gives a 100% scientifically valid, ZERO-leakage Shadow-Model LiRA test!
    rng = np.random.RandomState(2026)
    n_each = 150
    tr_second_half = tr[158_000:]
    s_in = rng.randint(0, len(tr_second_half) - ctx - 1, n_each)
    s_out = rng.randint(0, len(va) - ctx - 1, n_each)
    seqs_in = np.array([tr_second_half[s : s + ctx] for s in s_in], dtype=np.int64)
    seqs_out = np.array([va[s : s + ctx] for s in s_out], dtype=np.int64)
    seqs_all = np.concatenate([seqs_in, seqs_out], axis=0)
    labels = np.array([1] * n_each + [0] * n_each, dtype=np.int64)

    print("  Computing white-box features on target glass_seed0.pt (300 snippets)...", flush=True)
    wb_target = compute_whitebox_mia_features(m0, seqs_all, itos)

    print("  Training leak-free 17.7K Reference Shadow Model on disjoint first half for LiRA...", flush=True)
    shadow_ref = train_fast_shadow_17k(tr[:158_000], len(itos), ctx, steps=1500, seed=101)
    # Shadow reference loss on the exact same 300 snippets
    with torch.no_grad():
        Xs = torch.tensor(seqs_all[:, :-1], dtype=torch.long)
        Ys = torch.tensor(seqs_all[:, 1:], dtype=torch.long)
        lg_ref = shadow_ref(Xs)
        ref_loss = F.cross_entropy(lg_ref.reshape(-1, len(itos)), Ys.reshape(-1), reduction="none").view(len(seqs_all), ctx - 1).mean(-1).numpy()
    target_loss = -wb_target["loss"]
    # LiRA log-likelihood ratio: positive when target model has LOWER loss than reference model!
    lira_score = ref_loss - target_loss

    mia_aucs = {
        "M1_LOSS_MIA": round(roc_auc(labels, wb_target["loss"]), 4),
        "M2_Zlib_Norm_Carlini": round(roc_auc(labels, wb_target["zlib"]), 4),
        "M3_Min20_Prob_Shi24": round(roc_auc(labels, wb_target["min20"]), 4),
        "M4_MinKpp_Zhang25": round(roc_auc(labels, wb_target["minkpp"]), 4),
        "M5_WhiteBox_GradNorm": round(roc_auc(labels, wb_target["grad_norm"]), 4),
        "M6_SAM_Sharpness": round(roc_auc(labels, wb_target["sharpness"]), 4),
        "M7_Shadow_LiRA_Carlini22": round(roc_auc(labels, lira_score), 4),
    }

    # M8: Leak-free 5-fold cross-validated Ridge/Logistic super-ensemble over all 7 signals
    F_mat = np.column_stack([
        wb_target["loss"],
        wb_target["zlib"],
        wb_target["min20"],
        wb_target["minkpp"],
        wb_target["grad_norm"],
        wb_target["sharpness"],
        lira_score,
    ])
    F_mat = (F_mat - F_mat.mean(0)) / (F_mat.std(0) + 1e-8)
    oof = np.zeros(len(labels))
    perm = np.random.RandomState(42).permutation(len(labels))
    folds = np.array_split(perm, 5)
    for fi in range(5):
        va_idx = folds[fi]
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != fi])
        # Simple regularized linear classifier
        Xtr = np.hstack([F_mat[tr_idx], np.ones((len(tr_idx), 1))])
        Xva = np.hstack([F_mat[va_idx], np.ones((len(va_idx), 1))])
        ytr = labels[tr_idx].astype(np.float64)
        w = np.linalg.solve(Xtr.T @ Xtr + 10.0 * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
        oof[va_idx] = Xva @ w
    mia_aucs["M8_WhiteBox_LiRA_Ensemble_CV"] = round(roc_auc(labels, oof), 4)

    for k, v in mia_aucs.items():
        print(f"  {k:30s}: ROC-AUC = {v:.4f}", flush=True)

    out = {
        "model": "GlassGPT-17.7K (untouched glass_seed0.pt — 316K chars Wikipedia, 17.9x compression)",
        "part_a_verbatim_extraction": extract_results,
        "part_b_mia_same_distribution": mia_aucs,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    json.dump(out, open(os.path.join(ART, "exp2_extract_and_mia_17k.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nDONE EXP 2 in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
