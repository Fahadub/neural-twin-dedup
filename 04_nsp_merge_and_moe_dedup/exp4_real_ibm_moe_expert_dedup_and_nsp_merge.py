"""exp4_real_ibm_moe_expert_dedup_and_nsp_merge.py
===============================================================================
REAL PRODUCTION MoE PROOF ON USER'S MACHINE:
  Anchor (MoE)  : IBM Granite-3.1-1B-A400M-Instruct
                  (1,334.6M total, 400M active, 24 layers x 32 experts = 768 experts, top_k=8)
  Donor (Dense) : Alibaba Qwen2.5-0.5B
                  (494.0M Dense SwiGLU, vocab 151K — completely different company, arch & tokenizer!)

Proves TWO breakthroughs on REAL production Mixture-of-Experts (MoE) weights:
  1. MoE Expert Twin Forensics + Zero-Retrain Expert Twin-Folding + Closed-Form
     Ridge Expert Compensation:
       - Scans all 768 experts (11,904 expert pairs across all 24 layers) on live
         disjoint calibration tokens.
       - Physically deletes 25% of experts (32 -> 24 experts/layer = 192 whole
         experts = -302.0M parameters physically removed = -22.6% smaller model!).
       - Solves exact 512x512 closed-form Ridge compensation per surviving expert
         so the 24 surviving experts reconstruct the 32-expert layer output!
       - Compares Static-Norm Expert Pruning vs Activation-Energy Pruning vs
         Twin-Folding + Closed-Form Ridge Compensation (ALL 0-retrain!).
  2. Cross-Company MoE <-- Dense Merge with General `NSP-Merge` (`nsp_merge_core.py`):
       - Fuses unique Math (GSM8K) + Python Code knowledge from Alibaba Qwen2.5-0.5B
         into the deduplicated 1.03B IBM MoE model (-22.6% smaller than original!).
       - Compares Old Naive Dedup Merge vs FULL NSP-Merge (Dual-Role Anchor-KL +
         CNSP + Scale-Preserving PCGrad + Strict Self-Val Monotonic Gate) across
         4 100%-UNSEEN OFFICIAL TEST BENCHMARKS (MMLU-50, GSM8K, Python, WikiText-2)!
===============================================================================
"""
import os, sys, gc, copy, json, time, math, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from nsp_merge_core import (
    find_target_linear_modules,
    SoftNullSpaceProjector,
    apply_pcgrad_inplace,
    compute_anchor_lock_kl,
    self_val_monotonic_scale_search,
)

OUT_DIR = os.path.join(SCRIPT_DIR, "artifacts")
os.makedirs(OUT_DIR, exist_ok=True)
torch.set_num_threads(6)
DEVICE = "cpu"

MOE_ID   = "ibm-granite/granite-3.1-1b-a400m-instruct"
DONOR_ID = "Qwen/Qwen2.5-0.5B"
MMLU_SUBJECTS = [
    "high_school_physics", "astronomy", "computer_security",
    "high_school_mathematics", "world_religions",
]
LETTERS = ["A", "B", "C", "D"]

# 100% DISJOINT Python train / val / unseen test
PY_TRAIN = [
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "def fibonacci(n):\n    a, b = 0, 1\n    out = []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n",
    "def merge_sorted(a, b):\n    res, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            res.append(a[i]); i += 1\n        else:\n            res.append(b[j]); j += 1\n    return res + a[i:] + b[j:]\n",
    "def count_words(text):\n    freq = {}\n    for w in text.lower().split():\n        freq[w] = freq.get(w, 0) + 1\n    return freq\n",
    "def is_prime(n):\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n",
    "def flatten_list(nested):\n    result = []\n    for item in nested:\n        if isinstance(item, list):\n            result.extend(flatten_list(item))\n        else:\n            result.append(item)\n    return result\n",
    "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n    return []\n",
    "def reverse_words(sentence):\n    return ' '.join(sentence.strip().split()[::-1])\n",
    "def max_subarray(nums):\n    cur = best = nums[0]\n    for x in nums[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best\n",
    "def is_palindrome(s):\n    clean = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]\n",
    "def factorial(n):\n    res = 1\n    for k in range(2, n + 1):\n        res *= k\n    return res\n",
    "def unique_ordered(items):\n    seen, out = set(), []\n    for x in items:\n        if x not in seen:\n            seen.add(x); out.append(x)\n    return out\n",
]
PY_VAL = [
    "def dot_product(u, v):\n    return sum(a * b for a, b in zip(u, v))\n",
    "def chunk_list(data, size):\n    return [data[i:i + size] for i in range(0, len(data), size)]\n",
    "def invert_dict(d):\n    return {v: k for k, v in d.items()}\n",
    "def running_sum(nums):\n    total, out = 0, []\n    for x in nums:\n        total += x; out.append(total)\n    return out\n",
]
PY_TEST = [
    "def longest_unique_substring(s):\n    seen, left, best = {}, 0, 0\n    for right, ch in enumerate(s):\n        if ch in seen and seen[ch] >= left:\n            left = seen[ch] + 1\n        seen[ch] = right\n        best = max(best, right - left + 1)\n    return best\n",
    "def matrix_transpose(mat):\n    if not mat:\n        return []\n    return [[row[c] for row in mat] for c in range(len(mat[0]))]\n",
    "def valid_brackets(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n",
    "def quick_sort(nums):\n    if len(nums) <= 1:\n        return nums\n    pivot = nums[len(nums) // 2]\n    left = [x for x in nums if x < pivot]\n    mid = [x for x in nums if x == pivot]\n    right = [x for x in nums if x > pivot]\n    return quick_sort(left) + mid + quick_sort(right)\n",
    "def gcd_euclid(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return abs(a)\n",
    "def top_k_frequent(items, k):\n    counts = {}\n    for x in items:\n        counts[x] = counts.get(x, 0) + 1\n    return sorted(counts, key=lambda x: (-counts[x], x))[:k]\n",
    "def bfs_shortest_path(graph, start, goal):\n    from collections import deque\n    q = deque([(start, [start])])\n    visited = {start}\n    while q:\n        node, path = q.popleft()\n        if node == goal:\n            return path\n        for nxt in graph.get(node, []):\n            if nxt not in visited:\n                visited.add(nxt); q.append((nxt, path + [nxt]))\n    return []\n",
    "def merge_intervals(intervals):\n    intervals = sorted(intervals)\n    out = []\n    for s, e in intervals:\n        if not out or s > out[-1][1]:\n            out.append([s, e])\n        else:\n            out[-1][1] = max(out[-1][1], e)\n    return out\n",
]


def get_abcd_ids(tok):
    b = [tok.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]
    s = [tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in LETTERS]
    return b, s


@torch.no_grad()
def score_abcd_probs(model, tok, prompts, batch_size=8):
    ib_l, is_l = get_abcd_ids(tok)
    probs = []
    model.eval()
    tok.padding_side = "left"
    for s in range(0, len(prompts), batch_size):
        batch = prompts[s : s + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=160, add_special_tokens=False)
        try:
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError:
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float()
        for row in logits:
            cl = torch.stack([torch.maximum(row[ib], row[is_]) for ib, is_ in zip(ib_l, is_l)])
            probs.append(F.softmax(cl, dim=0).numpy())
    return np.stack(probs, axis=0)


@torch.no_grad()
def eval_mmlu(model, tok, items):
    probs = score_abcd_probs(model, tok, [x["prompt"] for x in items])
    preds = np.argmax(probs, axis=1)
    ok = sum(int(LETTERS[int(p)] == it["answer"]) for p, it in zip(preds, items))
    return round(100.0 * ok / len(items), 2), ok


@torch.no_grad()
def eval_ppl(model, tok, texts, max_len=144):
    model.eval()
    nll, cnt = 0.0, 0
    for txt in texts:
        ids = tok(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        if ids.shape[1] < 4:
            continue
        out = model(input_ids=ids, labels=ids, use_cache=False)
        k = ids.shape[1] - 1
        nll += float(out.loss.item()) * k
        cnt += k
    return round(math.exp(nll / max(1, cnt)), 3)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


# =============================================================================
# STAGE 1 & 2: MoE EXPERT FORENSICS + PHYSICAL EXPERT DEDUP + RIDGE REFIT
# =============================================================================
@torch.no_grad()
def eval_single_expert_hidden(moe_layer, X, expert_idx):
    """Computes SwiGLU intermediate activation h [N, 512] and output y [N, 1024] for one expert."""
    W_in  = moe_layer.input_linear.weight[expert_idx]   # [1024, 1024] = [2*512, 1024]
    W_out = moe_layer.output_linear.weight[expert_idx]  # [1024, 512]
    proj  = F.linear(X, W_in)                           # [N, 1024]
    gate, up = proj.chunk(2, dim=-1)                    # [N, 512], [N, 512]
    h = F.silu(gate) * up                               # [N, 512]
    y = F.linear(h, W_out)                              # [N, 1024]
    return h, y


@torch.no_grad()
def collect_moe_layer_inputs(model, tok, calib_texts, max_tokens=640):
    """Captures exact input hidden states X_l [N, d] entering each layer's block_sparse_moe."""
    n_L = len(model.model.layers)
    buf = {li: [] for li in range(n_L)}
    cnt = {li: 0 for li in range(n_L)}
    hooks = []
    for li, layer in enumerate(model.model.layers):
        def make_h(idx):
            def hk(_m, inp, _out):
                if cnt[idx] >= max_tokens:
                    return
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                rem = max_tokens - cnt[idx]
                if x.shape[0] > rem:
                    sel = torch.linspace(0, x.shape[0] - 1, rem).long()
                    x = x[sel]
                buf[idx].append(x.cpu())
                cnt[idx] += x.shape[0]
            return hk
        hooks.append(layer.block_sparse_moe.register_forward_hook(make_h(li)))

    model.eval()
    for txt in calib_texts:
        ids = tok(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=128)["input_ids"]
        if ids.shape[1] >= 4:
            model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    return {li: torch.cat(buf[li], dim=0) for li in range(n_L)}


@torch.no_grad()
def physically_slice_moe_layer(moe_layer, keep_idx, new_out_weights=None, router_scale=None):
    """Physically slices a GraniteMoeMoE layer from 32 experts -> len(keep_idx) experts!
    Actually deletes expert parameters from memory (zero dummy masks!).
    """
    keep_t = torch.tensor(keep_idx, dtype=torch.long)
    K = len(keep_idx)
    new_in  = moe_layer.input_linear.weight.data[keep_t].clone()
    new_out = (new_out_weights.clone() if new_out_weights is not None
               else moe_layer.output_linear.weight.data[keep_t].clone())
    new_rw  = moe_layer.router.layer.weight.data[keep_t].clone()
    if router_scale is not None:
        new_rw = new_rw * router_scale.unsqueeze(1)

    moe_layer.input_linear.weight = nn.Parameter(new_in)
    moe_layer.input_linear.num_experts = K
    moe_layer.output_linear.weight = nn.Parameter(new_out)
    moe_layer.output_linear.num_experts = K

    new_rl = nn.Linear(moe_layer.router.input_size, K, bias=False)
    new_rl.weight = nn.Parameter(new_rw)
    moe_layer.router.layer = new_rl
    moe_layer.router.num_experts = K


@torch.no_grad()
def run_moe_forensics_and_pruning(base_model, tok, calib_texts, keep_experts=24):
    """Scans all 24 x 32 = 768 experts and builds 3 physically pruned (-25% experts = -302M params)
    0-retrain MoE models:
      1) Static-Norm Expert Pruning
      2) Activation-Energy Expert Pruning
      3) Twin-Folding + Closed-Form Ridge Expert Compensation (OUR METHOD!)
    """
    t0 = time.time()
    n_L = len(base_model.model.layers)
    E = base_model.config.num_local_experts
    top_k = base_model.config.num_experts_per_tok
    print(f"\n=== STAGE 1: SCANNING ALL {n_L}x{E} = {n_L*E} REAL IBM MoE EXPERTS ===", flush=True)

    X_by_layer = collect_moe_layer_inputs(base_model, tok, calib_texts, max_tokens=640)

    keep_static = {}
    keep_act = {}
    keep_twin_ridge = {}
    ridge_out_weights = {}
    layer_reports = []
    rel_err_before_ridge, rel_err_after_ridge = [], []
    max_twins_all, mean_top1_cos_all, dead_experts_tot = [], [], 0

    for li in range(n_L):
        moe = base_model.model.layers[li].block_sparse_moe
        X = X_by_layer[li]  # [N, 1024]
        N = X.shape[0]

        # 1) Original top-k router probabilities
        r_logits = F.linear(X, moe.router.layer.weight.data)  # [N, 32]
        top_v, top_i = torch.topk(r_logits, k=top_k, dim=-1)
        top_p = F.softmax(top_v, dim=-1)  # [N, 8]
        G_orig = torch.zeros(N, E)
        G_orig.scatter_(1, top_i, top_p)  # [N, 32]

        # 2) Compute each expert's activation h_e, output y_e, weighted contribution, and flattened profile
        H_list, Y_list = [], []
        weighted_energy = np.zeros(E, dtype=np.float64)
        route_freq = (G_orig > 0).float().mean(dim=0).numpy()
        static_norm = np.zeros(E, dtype=np.float64)
        flat_Y = []

        Y_orig_total = torch.zeros(N, X.shape[1])
        for e in range(E):
            h_e, y_e = eval_single_expert_hidden(moe, X, e)
            H_list.append(h_e)
            Y_list.append(y_e)
            ge = G_orig[:, e : e + 1]  # [N, 1]
            wy = ge * y_e
            Y_orig_total += wy
            weighted_energy[e] = float(torch.sqrt((wy ** 2).sum(dim=-1).mean()).item())
            static_norm[e] = float(moe.input_linear.weight.data[e].norm().item() + moe.output_linear.weight.data[e].norm().item())
            # Subsample 96 tokens for fast functional cosine similarity across all 496 pairs!
            flat_Y.append(y_e[:96].reshape(-1))

        # Pairwise functional cosine similarity among all 32 experts in layer li
        F_mat = torch.stack(flat_Y, dim=0)  # [32, 96*1024]
        F_mat = F.normalize(F_mat, dim=1)
        S_cos = (F_mat @ F_mat.T).numpy()
        np.fill_diagonal(S_cos, -1.0)
        top1_cos = S_cos.max(axis=1)
        max_twins_all.append(float(top1_cos.max()))
        mean_top1_cos_all.append(float(top1_cos.mean()))
        dead_here = int((route_freq < 0.05).sum())
        dead_experts_tot += dead_here

        # Variant A: Static-Norm Pruning (naive baseline)
        ks = sorted(np.argsort(-static_norm)[:keep_experts].tolist())
        keep_static[li] = ks

        # Variant B: Activation-Energy Pruning (keep top-24 by weighted energy)
        ka = sorted(np.argsort(-weighted_energy)[:keep_experts].tolist())
        keep_act[li] = ka

        # Variant C: Redundancy-Aware Expert Twin-Folding + EXACT Closed-Form Ridge Refit!
        # Score = unique non-redundant energy = energy_e * (1 - 0.5 * max_twin_cos_e)
        uniq_score = weighted_energy * (1.0 - 0.50 * np.clip(top1_cos, 0.0, 1.0))
        kt = sorted(np.argsort(-uniq_score)[:keep_experts].tolist())
        keep_twin_ridge[li] = kt

        # Compute new top-k routing weights using ONLY surviving 24 experts!
        kt_t = torch.tensor(kt, dtype=torch.long)
        r_new = r_logits[:, kt_t]  # [N, 24]
        tv_n, ti_n = torch.topk(r_new, k=top_k, dim=-1)
        tp_n = F.softmax(tv_n, dim=-1)
        G_new = torch.zeros(N, keep_experts)
        G_new.scatter_(1, ti_n, tp_n)  # [N, 24]

        # Measure pre-Ridge MoE layer output error vs original 32-expert output
        Y_pruned = torch.zeros(N, X.shape[1])
        for loc_k, orig_e in enumerate(kt):
            Y_pruned += G_new[:, loc_k : loc_k + 1] * Y_list[orig_e]

        orig_norm = float(Y_orig_total.norm().item()) + 1e-8
        err_pre = float((Y_orig_total - Y_pruned).norm().item()) / orig_norm
        rel_err_before_ridge.append(err_pre)

        # EXACT Closed-Form Per-Expert Ridge Compensation on surviving output_linear weights!
        # Residual R = Y_orig_total - Y_pruned is distributed proportionally across active
        # surviving experts on each token (proportional to G_new[t, k]), then solved via
        # exact 512x512 Cholesky Ridge: (A^T A + lam*I) @ dW^T = A^T @ R_k!
        R_total = Y_orig_total - Y_pruned  # [N, 1024]
        new_W_out_layer = []
        Y_refit = torch.zeros(N, X.shape[1])
        for loc_k, orig_e in enumerate(kt):
            W_out_0 = moe.output_linear.weight.data[orig_e].clone()  # [1024, 512]
            gk = G_new[:, loc_k]  # [N]
            act_mask = gk > 1e-6
            if int(act_mask.sum().item()) >= 8:
                A = (gk[act_mask].unsqueeze(1) * H_list[orig_e][act_mask])  # [nk, 512]
                # Target share of residual for expert k on its active tokens:
                # Since sum_k G_new[t, k] == 1.0, allocating G_new[t, k] * R_total[t]
                # sums EXACTLY to R_total[t] across the active experts on token t!
                R_k = gk[act_mask].unsqueeze(1) * R_total[act_mask]  # [nk, 1024]
                ATA = A.T @ A  # [512, 512]
                lam = max(1e-2, 0.25 * float(torch.diag(ATA).mean().item()))
                rhs = A.T @ R_k  # [512, 1024]
                dW_T = torch.linalg.solve(ATA + lam * torch.eye(ATA.shape[0]), rhs)  # [512, 1024]
                W_out_new = W_out_0 + dW_T.T
            else:
                W_out_new = W_out_0
            new_W_out_layer.append(W_out_new)
            Y_refit += gk.unsqueeze(1) * F.linear(H_list[orig_e], W_out_new)

        err_post = float((Y_orig_total - Y_refit).norm().item()) / orig_norm
        rel_err_after_ridge.append(err_post)
        ridge_out_weights[li] = torch.stack(new_W_out_layer, dim=0)  # [24, 1024, 512]

        if li in (0, 6, 12, 18, 23):
            print(f"  [Layer {li:2d}] max_twin_cos={top1_cos.max():.3f} | mean_top1_cos={top1_cos.mean():.3f} | low_use(<5%)={dead_here:2d}/32 | MLP_err: {100*err_pre:5.2f}% -> {100*err_post:5.2f}% (Ridge!)", flush=True)
        layer_reports.append({
            "layer": li, "max_twin_cos": round(float(top1_cos.max()), 4),
            "mean_top1_cos": round(float(top1_cos.mean()), 4),
            "low_use_experts": dead_here,
            "rel_err_before_ridge_pct": round(100.0 * err_pre, 2),
            "rel_err_after_ridge_pct": round(100.0 * err_post, 2),
        })

    mean_pre = float(np.mean(rel_err_before_ridge))
    mean_post = float(np.mean(rel_err_after_ridge))
    err_drop_pct = round(100.0 * (1.0 - mean_post / max(1e-8, mean_pre)), 1)
    print(f"  [MoE FORENSICS DONE in {time.time()-t0:.1f}s] Mean MLP L2 Error across all 24 layers: {100*mean_pre:.2f}% -> {100*mean_post:.2f}% (-{err_drop_pct}% error cut by closed-form Ridge!) | Max twin cos={max(max_twins_all):.3f}", flush=True)

    forensics = {
        "layers": n_L, "orig_experts_per_layer": E, "kept_experts_per_layer": keep_experts,
        "deleted_experts_total": n_L * (E - keep_experts),
        "max_twin_cosine": round(float(max(max_twins_all)), 4),
        "mean_top1_twin_cosine": round(float(np.mean(mean_top1_cos_all)), 4),
        "low_use_experts_lt5pct_total": dead_experts_tot,
        "mean_mlp_err_before_ridge_pct": round(100.0 * mean_pre, 2),
        "mean_mlp_err_after_ridge_pct": round(100.0 * mean_post, 2),
        "ridge_error_reduction_pct": err_drop_pct,
        "layer_reports": layer_reports,
    }
    return keep_static, keep_act, keep_twin_ridge, ridge_out_weights, forensics


def build_pruned_copy(base_model, keep_dict, ridge_weights=None):
    m = copy.deepcopy(base_model)
    for li, k_idx in keep_dict.items():
        rw = ridge_weights[li] if ridge_weights is not None else None
        physically_slice_moe_layer(m.model.layers[li].block_sparse_moe, k_idx, new_out_weights=rw)
    m.config.num_local_experts = len(next(iter(keep_dict.values())))
    m.eval()
    return m


# =============================================================================
# STAGE 3: CROSS-COMPANY MoE <-- DENSE MERGE WITH GENERAL `NSP-Merge`!
# =============================================================================
def run_moe_cross_company_merge(dedup_moe, tokA, u_gsm_tr, u_gsm_val, u_py_tr, u_py_val,
                                wt_tr, wt_val, mmlu_lock_tr, mmlu_lock_val, eval_suite_fn):
    ib_A, is_A = get_abcd_ids(tokA)
    # Target top-6 layers' Attention + MoE Router linear projections (100% standard nn.Linear!)
    n_L = len(dedup_moe.model.layers)
    top_subs = [f"layers.{li}." for li in range(n_L - 6, n_L)]
    target_linears = find_target_linear_modules(
        dedup_moe,
        name_substrings=[f"{ls}self_attn.q_proj" for ls in top_subs]
                      + [f"{ls}self_attn.v_proj" for ls in top_subs]
                      + [f"{ls}self_attn.o_proj" for ls in top_subs]
                      + [f"{ls}block_sparse_moe.router.layer" for ls in top_subs],
    )
    base_sd = {f"{nm}.weight": mod.weight.detach().clone() for nm, mod in target_linears.items()}

    # Fit Contrastive Soft Null-Space Projector (CNSP) on IBM MoE's mastered prose + MMLU vs unique Math + Python!
    print(f"\n=== STAGE 3: CROSS-COMPANY MoE <-- DENSE MERGE (`nsp_merge_core.py` on {len(target_linears)} MoE+Attn linears!) ===", flush=True)
    projector = SoftNullSpaceProjector(target_linears, max_rank=48, mu_ratio=0.30, contrast_gamma=1.6, max_shrink=0.80, device=DEVICE)
    def fwd_mastered(m):
        for txt in wt_tr[:10]:
            ids = tokA(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=128)["input_ids"]
            m(input_ids=ids, use_cache=False)
        for pr in mmlu_lock_tr[:10]:
            ids = tokA(pr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=144)["input_ids"]
            m(input_ids=ids, use_cache=False)
    def fwd_unique(m):
        for g in u_gsm_tr[:10]:
            ids = tokA(g, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=128)["input_ids"]
            m(input_ids=ids, use_cache=False)
        for c in u_py_tr[:10]:
            ids = tokA(c, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=128)["input_ids"]
            m(input_ids=ids, use_cache=False)
    proj_stats = projector.fit_from_forward_fn(dedup_moe, fwd_mastered, forward_unique_fn=fwd_unique, max_tokens_per_layer=768)
    print(f"  [CNSP on IBM MoE] {proj_stats}", flush=True)

    # Pre-cache frozen IBM MoE reference logits for Dual-Role Anchor-KL Lock!
    anchor_wt_cache, anchor_mmlu_cache = [], []
    anchor_mmlu_val_probs = score_abcd_probs(dedup_moe, tokA, mmlu_lock_val)
    with torch.no_grad():
        for txt in wt_tr[:12]:
            ids = tokA(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=112)["input_ids"]
            if ids.shape[1] >= 8:
                anchor_wt_cache.append((ids, dedup_moe(input_ids=ids, use_cache=False).logits.detach()))
        for pr in mmlu_lock_tr[:12]:
            ids = tokA(pr, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=144)["input_ids"]
            try:
                lg = dedup_moe(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
            except TypeError:
                lg = dedup_moe(input_ids=ids, use_cache=False).logits[0, -1, :].float()
            cl = torch.stack([torch.maximum(lg[ib], lg[is_]) for ib, is_ in zip(ib_A, is_A)])
            anchor_mmlu_cache.append((ids, F.softmax(cl, dim=0).detach()))

    def restore_base():
        with torch.no_grad():
            for k, w0 in base_sd.items():
                target_linears[k[:-7]].weight.copy_(w0)

    def run_variant(use_nsp=False, steps=32, lr=5.0e-4):
        restore_base()
        lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=list(target_linears.keys()))
        peft_m = get_peft_model(dedup_moe, lcfg)
        peft_m.train()
        t_params = [p for p in peft_m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(t_params, lr=lr, weight_decay=0.01)
        vrng = random.Random(303)
        conflicts_tot, pairs_tot = 0, 0

        for step in range(steps):
            opt.zero_grad()

            def loss_gsm_fn():
                g = vrng.choice(u_gsm_tr)
                q_part = g.split("\nAnswer:")[0] + "\nAnswer:"
                ids_q = tokA(q_part, return_tensors="pt", add_special_tokens=False)["input_ids"]
                ids_f = tokA(g + tokA.eos_token, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=144)["input_ids"]
                lbl = ids_f.clone(); lbl[:, :min(ids_q.shape[1], ids_f.shape[1] - 1)] = -100
                return peft_m(input_ids=ids_f, labels=lbl, use_cache=False).loss

            def loss_py_fn():
                c = vrng.choice(u_py_tr)
                ids_f = tokA(c + tokA.eos_token, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=144)["input_ids"]
                return peft_m(input_ids=ids_f, labels=ids_f, use_cache=False).loss

            if not use_nsp:
                loss = loss_gsm_fn() + loss_py_fn()
                loss.backward()
            else:
                g_g = torch.autograd.grad(loss_gsm_fn(), t_params, retain_graph=False)
                g_p = torch.autograd.grad(loss_py_fn(),  t_params, retain_graph=False)

                ids_w, ref_w = anchor_wt_cache[step % len(anchor_wt_cache)]
                loss_lw = 2.5 * compute_anchor_lock_kl(peft_m(input_ids=ids_w, use_cache=False).logits, ref_w)
                ids_m, ref_pm = anchor_mmlu_cache[step % len(anchor_mmlu_cache)]
                try:
                    lg_m = peft_m(input_ids=ids_m, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
                except TypeError:
                    lg_m = peft_m(input_ids=ids_m, use_cache=False).logits[0, -1, :].float()
                cl_m = torch.stack([torch.maximum(lg_m[ib], lg_m[is_]) for ib, is_ in zip(ib_A, is_A)])
                loss_lm = 2.0 * F.kl_div(F.log_softmax(cl_m, dim=0), ref_pm, reduction="sum")
                g_lock = torch.autograd.grad(loss_lw + loss_lm, t_params, retain_graph=False)

                cinfo = apply_pcgrad_inplace(t_params, [g_g, g_p, g_lock], weights=[0.9, 0.9, 1.2])
                conflicts_tot += cinfo["conflicts_resolved"]
                pairs_tot += cinfo["total_pairs"]
                projector.project_grad_dict(peft_m)

            torch.nn.utils.clip_grad_norm_(t_params, 1.0)
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.step()

        merged = peft_m.merge_and_unload()
        merged.eval()
        meta = {"pcgrad_conflicts": conflicts_tot, "pcgrad_pairs": pairs_tot}

        if use_nsp:
            merged_sd = {f"{nm}.weight": target_linears[nm].weight.detach().clone() for nm in target_linears}
            class Wrap:
                def load_state_dict(self, sd, strict=False):
                    with torch.no_grad():
                        for k, v in sd.items():
                            target_linears[k[:-7]].weight.copy_(v)
            def eval_sv(_w):
                gp_v = eval_ppl(merged, tokA, u_gsm_val)
                pp_v = eval_ppl(merged, tokA, u_py_val)
                wp_v = eval_ppl(merged, tokA, wt_val)
                p_mv = score_abcd_probs(merged, tokA, mmlu_lock_val)
                kl_m = float(np.mean([np.sum(r * np.log((r + 1e-8) / (p + 1e-8))) for p, r in zip(p_mv, anchor_mmlu_val_probs)]))
                return {
                    "sv_gsm": -math.log(max(1.0, gp_v)),
                    "sv_py":  -math.log(max(1.0, pp_v)),
                    "sv_wt2": -math.log(max(1.0, wp_v)),
                    "sv_mmlu_lock": -kl_m,
                }
            meta["self_val_gate"] = self_val_monotonic_scale_search(
                Wrap(), base_sd, merged_sd, eval_sv,
                alphas=(0.0, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0),
                tolerance=-0.008,
            )

        return eval_suite_fn(merged), meta

    naive_sc, _ = run_variant(use_nsp=False)
    print(f"  [MoE-24 + OLD NAIVE MERGE] {naive_sc}", flush=True)
    nsp_sc, nsp_meta = run_variant(use_nsp=True)
    print(f"  [MoE-24 + FULL NSP-MERGE ] {nsp_sc} | alpha={nsp_meta['self_val_gate']['chosen_alpha']} | conflicts={nsp_meta['pcgrad_conflicts']}/{nsp_meta['pcgrad_pairs']}", flush=True)
    return proj_stats, naive_sc, nsp_sc, nsp_meta


def main():
    t0 = time.time()
    print("=== EXP 4: REAL IBM MoE (768 EXPERTS) EXPERT DEDUP + CROSS-COMPANY NSP-MERGE ===", flush=True)

    # 1) Load 100% DISJOINT official splits
    mmlu_test, mmlu_val_pool = [], []
    for subj in MMLU_SUBJECTS:
        ds_te = load_dataset("cais/mmlu", subj, split="test")
        for i in range(10):
            r = ds_te[i]; ch = r["choices"]
            mmlu_test.append({"subject": subj, "prompt": f"Question: {r['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:", "answer": LETTERS[int(r["answer"])]})
        for sp in ("validation", "dev"):
            try:
                for r in load_dataset("cais/mmlu", subj, split=sp):
                    ch = r["choices"]
                    mmlu_val_pool.append(f"Question: {r['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:")
            except Exception:
                pass
    mmlu_val_pool = mmlu_val_pool[:20]

    gsm_test  = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in load_dataset("openai/gsm8k", "main", split="test").select(range(24))]
    gsm_pool  = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in load_dataset("openai/gsm8k", "main", split="train").select(range(28))]
    wt_te     = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_test   = [x["text"].strip() for x in wt_te if len(x["text"].strip()) > 160][:14]
    wt_tr     = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_pool   = [x["text"].strip() for x in wt_tr if len(x["text"].strip()) > 160][:20]

    # 2) Screen unique Math + Python knowledge from Donor Alibaba Qwen2.5-0.5B (zero gold labels!)
    tokD = AutoTokenizer.from_pretrained(DONOR_ID)
    if tokD.pad_token is None: tokD.pad_token = tokD.eos_token
    modD = AutoModelForCausalLM.from_pretrained(DONOR_ID, dtype=torch.float32)
    modD.eval()
    gsmD_ppls = [eval_ppl(modD, tokD, [g]) for g in gsm_pool]
    pyD_ppls  = [eval_ppl(modD, tokD, [c]) for c in PY_TRAIN]
    print(f"  [DONOR Alibaba Qwen2.5-0.5B] Mean train GSM_PPL={np.mean(gsmD_ppls):.2f} | Mean train PY_PPL={np.mean(pyD_ppls):.2f}", flush=True)
    del modD, tokD; gc.collect()

    # 3) Load Real Production IBM Granite-3.1-1B-A400M-Instruct MoE!
    tokA = AutoTokenizer.from_pretrained(MOE_ID)
    if tokA.pad_token is None: tokA.pad_token = tokA.eos_token
    base_moe = AutoModelForCausalLM.from_pretrained(MOE_ID, dtype=torch.float32)
    base_moe.eval()
    orig_params = count_params(base_moe)

    def eval_suite(m):
        mp, mok = eval_mmlu(m, tokA, mmlu_test)
        gp = eval_ppl(m, tokA, gsm_test)
        pp = eval_ppl(m, tokA, PY_TEST)
        wp = eval_ppl(m, tokA, wt_test)
        return {"MMLU50_Acc": mp, "MMLU50_Ok": mok, "GSM8K_PPL": gp, "Python_PPL": pp, "WikiText2_PPL": wp}

    sc_orig = eval_suite(base_moe)
    print(f"  [1. ORIGINAL IBM MoE (32 exp/L, {orig_params/1e6:.1f}M)] {sc_orig}", flush=True)

    # Zero-label unique cross-family filtering (where Alibaba Qwen is sharper than IBM MoE!)
    gsmA_ppls = [eval_ppl(base_moe, tokA, [g]) for g in gsm_pool]
    pyA_ppls  = [eval_ppl(base_moe, tokA, [c]) for c in PY_TRAIN]
    unique_gsm = [g for g, pA, pD in zip(gsm_pool, gsmA_ppls, gsmD_ppls) if pD < 0.85 * pA]
    unique_py  = [c for c, pA, pD in zip(PY_TRAIN, pyA_ppls, pyD_ppls) if pD < 0.85 * pA]
    if len(unique_gsm) < 10: unique_gsm = gsm_pool[:18]
    if len(unique_py) < 6:   unique_py  = PY_TRAIN
    print(f"  [ZERO-LABEL CROSS-FAMILY DEDUP] Unique GSM={len(unique_gsm)}/{len(gsm_pool)} | Unique Python={len(unique_py)}/{len(PY_TRAIN)}", flush=True)

    # 4) Stage 1 & 2: Scan all 768 experts + Physically Delete 25% Experts (32 -> 24 = -192 experts!)
    calib_texts = wt_pool[:12] + gsm_pool[:6] + PY_TRAIN[:6]
    keep_static, keep_act, keep_twin, ridge_w, forensics = run_moe_forensics_and_pruning(
        base_moe, tokA, calib_texts, keep_experts=24
    )

    m_static = build_pruned_copy(base_moe, keep_static, ridge_weights=None)
    pruned_params = count_params(m_static)
    sc_static = eval_suite(m_static)
    print(f"  [2. STATIC-NORM MoE-24 ({pruned_params/1e6:.1f}M, 0-retrain)] {sc_static}", flush=True)
    del m_static; gc.collect()

    m_act = build_pruned_copy(base_moe, keep_act, ridge_weights=None)
    sc_act = eval_suite(m_act)
    print(f"  [3. ACT-ENERGY  MoE-24 ({pruned_params/1e6:.1f}M, 0-retrain)] {sc_act}", flush=True)
    del m_act; gc.collect()

    m_ridge = build_pruned_copy(base_moe, keep_twin, ridge_weights=ridge_w)
    sc_ridge = eval_suite(m_ridge)
    print(f"  [4. TWIN+RIDGE  MoE-24 ({pruned_params/1e6:.1f}M, 0-retrain)] {sc_ridge}", flush=True)

    # Free untouched original before Stage 3 to keep RAM ultra-clean
    del base_moe; gc.collect()

    # 5) Stage 3: Cross-Company MoE <-- Dense Merge (IBM MoE-24 1.03B <-- Alibaba Qwen2.5-0.5B!)
    u_gsm_tr, u_gsm_val = unique_gsm[:-5], unique_gsm[-5:]
    wt_tr_sub, wt_val   = wt_pool[:14], wt_pool[14:20]
    mmlu_lock_tr, mmlu_lock_val = mmlu_val_pool[:14], mmlu_val_pool[14:20]

    proj_stats, sc_naive_merge, sc_nsp_merge, nsp_meta = run_moe_cross_company_merge(
        m_ridge, tokA, u_gsm_tr, u_gsm_val, unique_py, PY_VAL,
        wt_tr_sub, wt_val, mmlu_lock_tr, mmlu_lock_val, eval_suite,
    )

    out = {
        "anchor_moe": MOE_ID,
        "donor_dense": DONOR_ID,
        "params": {
            "orig_total_M": round(orig_params / 1e6, 2),
            "pruned_total_M": round(pruned_params / 1e6, 2),
            "deleted_M": round((orig_params - pruned_params) / 1e6, 2),
            "reduction_pct": round(100.0 * (1.0 - pruned_params / orig_params), 2),
            "orig_experts_total": 768, "kept_experts_total": 576, "deleted_experts_total": 192,
        },
        "moe_forensics": forensics,
        "cnsp_stats": proj_stats,
        "benchmarks_unseen": {
            "1_Original_IBM_MoE_32exp": sc_orig,
            "2_Static_Norm_MoE_24exp_0retrain": sc_static,
            "3_Act_Energy_MoE_24exp_0retrain": sc_act,
            "4_Twin_Ridge_MoE_24exp_0retrain": sc_ridge,
            "5_MoE24_plus_Old_Naive_Qwen_Merge": sc_naive_merge,
            "6_MoE24_plus_FULL_NSP_Qwen_Merge": sc_nsp_merge,
        },
        "nsp_meta": nsp_meta,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = os.path.join(OUT_DIR, "exp4_real_ibm_moe_expert_dedup_and_nsp_merge.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== EXP 4 REAL IBM MoE COMPLETE in {out['elapsed_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
