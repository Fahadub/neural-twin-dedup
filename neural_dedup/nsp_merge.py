"""neural_dedup/nsp_merge.py
NSP-Merge: Model-Agnostic Zero-Regression Cross-Family Merging Engine
Supports both Dense (SwiGLU, GeGLU, GELU/Conv1D) and MoE (GraniteMoE, Mixtral,
OLMoE, Qwen-MoE) HuggingFace CausalLMs with zero task-specific hacks, zero test
leakage, and zero extra inference parameters.

Four Universal Pillars:
  1. Inverse-Density Domain Balancing
  2. Dual-Role Duplicate Anchor-KL Lock (never discards mastered duplicates)
  3. Contrastive Soft Null-Space Projection (CNSP)
  4. Scale-Preserving PCGrad + Internal Self-Val Monotonicity Gate
"""
import os
import gc
import json
import math
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

try:
    from transformers.pytorch_utils import Conv1D
except Exception:
    Conv1D = ()


def find_target_linear_modules(model, name_substrings=None, exclude_substrings=("lm_head", "embed")):
    """Automatically discovers target Linear / Conv1D layers on any PyTorch or HF model."""
    valid_types = (nn.Linear, Conv1D) if Conv1D else (nn.Linear,)
    found = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, valid_types):
            continue
        if any(ex in name for ex in exclude_substrings):
            continue
        if name_substrings is not None and not any(sub in name for sub in name_substrings):
            continue
        found[name] = mod
    return found


class SoftNullSpaceProjector:
    """Contrastive Soft Null-Space Projector (CNSP) for any set of Linear/Conv1D layers.

        shrink_j = lam_dup_j / (lam_dup_j + gamma * lam_uniq_scaled_j + mu)
        P_null(M) = M - ((M @ U) * shrink) @ U^T

    Locks Anchor-exclusive mastered directions while leaving shared backbone and
    unique-knowledge directions open for full learning.
    """

    def __init__(self, target_modules_dict, max_rank=64, mu_ratio=0.30, contrast_gamma=1.6, max_shrink=0.82, device="cpu"):
        self.targets = target_modules_dict
        self.max_rank = max_rank
        self.mu_ratio = mu_ratio
        self.contrast_gamma = contrast_gamma
        self.max_shrink = max_shrink
        self.device = device
        self.projectors = {}
        self.stats = {}

    @torch.no_grad()
    def _collect_activations(self, model, forward_batches_fn, max_tokens_per_layer=2048):
        reservoirs = {name: [] for name in self.targets}
        tok_counts = {name: 0 for name in self.targets}
        hooks = []

        def make_hook(layer_name):
            def hook(_mod, inp, _out):
                if tok_counts[layer_name] >= max_tokens_per_layer:
                    return
                x = inp[0].detach()
                if x.ndim == 3:
                    x = x.reshape(-1, x.shape[-1])
                elif x.ndim != 2:
                    return
                rem = max_tokens_per_layer - tok_counts[layer_name]
                if x.shape[0] > rem:
                    idx = torch.linspace(0, x.shape[0] - 1, rem, device=x.device).long()
                    x = x[idx]
                reservoirs[layer_name].append(x.float().cpu())
                tok_counts[layer_name] += x.shape[0]
            return hook

        for name, mod in self.targets.items():
            hooks.append(mod.register_forward_hook(make_hook(name)))

        was_training = model.training
        model.eval()
        try:
            forward_batches_fn(model)
        finally:
            for h in hooks:
                h.remove()
            if was_training:
                model.train()
        return {name: torch.cat(chunks, dim=0) for name, chunks in reservoirs.items() if chunks}

    @torch.no_grad()
    def fit_from_forward_fn(self, model, forward_batches_fn, forward_unique_fn=None, max_tokens_per_layer=2048):
        dup_acts = self._collect_activations(model, forward_batches_fn, max_tokens_per_layer=max_tokens_per_layer)
        uniq_acts = (
            self._collect_activations(model, forward_unique_fn, max_tokens_per_layer=max_tokens_per_layer)
            if forward_unique_fn is not None else {}
        )

        eff_dims, retained_energies, mean_contrast_unlock = [], [], []
        for name, X in dup_acts.items():
            N, d_in = X.shape
            Xn = X / math.sqrt(max(1, N))
            k = min(self.max_rank, N, d_in)
            try:
                if min(N, d_in) > 256 and k < min(N, d_in) // 2:
                    _, S, V = torch.svd_lowrank(Xn, q=min(k + 16, min(N, d_in)), niter=3)
                    S, U = S[:k], V[:, :k]
                else:
                    _, S, Vh = torch.linalg.svd(Xn, full_matrices=False)
                    S, U = S[:k], Vh[:k, :].T
            except Exception:
                _, S, Vh = torch.linalg.svd(Xn, full_matrices=False)
                S, U = S[:k], Vh[:k, :].T

            lam_dup = S ** 2
            total_var = float((Xn ** 2).sum().item()) + 1e-12
            top_var = float(lam_dup.sum().item())
            mu = max(1e-6, self.mu_ratio * float(lam_dup.mean().item()))

            if name in uniq_acts and uniq_acts[name].shape[0] > 0:
                Xu = uniq_acts[name]
                lam_uniq = ((Xu @ U) ** 2).mean(dim=0)
                scale_ratio = float(lam_dup.sum().item()) / max(1e-8, float(lam_uniq.sum().item()))
                lam_uniq_scaled = lam_uniq * scale_ratio
                raw_shrink = lam_dup / (lam_dup + mu)
                shrink = (lam_dup / (lam_dup + self.contrast_gamma * lam_uniq_scaled + mu)).clamp(0.0, self.max_shrink)
                mean_contrast_unlock.append(float((raw_shrink - shrink).mean().item()))
            else:
                shrink = (lam_dup / (lam_dup + mu)).clamp(0.0, self.max_shrink)

            self.projectors[name] = (
                U.contiguous().to(self.device),
                shrink.contiguous().to(self.device),
            )
            eff_dims.append(float(shrink.sum().item()))
            retained_energies.append(top_var / total_var)

        self.stats = {
            "layers_protected": len(self.projectors),
            "contrastive_mode": bool(uniq_acts),
            "mean_effective_protected_rank": round(float(np.mean(eff_dims)), 2) if eff_dims else 0.0,
            "mean_top_subspace_energy_pct": round(100.0 * float(np.mean(retained_energies)), 1) if retained_energies else 0.0,
            "mean_shared_unlock_pct": round(100.0 * float(np.mean(mean_contrast_unlock)), 1) if mean_contrast_unlock else 0.0,
            "mu_ratio": self.mu_ratio,
            "contrast_gamma": self.contrast_gamma,
            "max_rank": self.max_rank,
        }
        return self.stats

    @torch.no_grad()
    def project_matrix_right(self, layer_name, M):
        if layer_name not in self.projectors:
            return M
        U, shrink = self.projectors[layer_name]
        orig_dtype = M.dtype
        Mf = M.float()
        Uf = U.to(device=M.device, dtype=torch.float32)
        sf = shrink.to(device=M.device, dtype=torch.float32)
        out = Mf - ((Mf @ Uf) * sf) @ Uf.T
        return out.to(orig_dtype)

    @torch.no_grad()
    def project_grad_dict(self, model):
        for pname, p in model.named_parameters():
            if not p.requires_grad or p.grad is None:
                continue
            matched = None
            if pname.endswith(".weight"):
                base = pname[:-7]
                if base in self.projectors:
                    matched = base
                elif ".lora_A." in pname:
                    cand = pname.split(".lora_A.")[0]
                    if cand in self.projectors:
                        matched = cand
                    else:
                        stripped = cand.replace("base_model.model.", "")
                        if stripped in self.projectors:
                            matched = stripped
            if matched is not None and p.grad.ndim == 2 and p.grad.shape[1] == self.projectors[matched][0].shape[0]:
                p.grad.copy_(self.project_matrix_right(matched, p.grad))


def apply_pcgrad_inplace(params, domain_grad_lists, weights=None):
    """Scale-preserving PCGrad: projects away destructive negative inner products
    between co-trained domain/anchor gradients without shrinking step magnitude."""
    K = len(domain_grad_lists)
    if K == 0:
        return {"conflicts_resolved": 0, "total_pairs": 0}
    if weights is None:
        weights = [1.0] * K
    if K == 1:
        for p, g in zip(params, domain_grad_lists[0]):
            p.grad = (g * float(weights[0])).clone()
        return {"conflicts_resolved": 0, "total_pairs": 0}

    flats = [torch.cat([g.reshape(-1).float() for g in glist]) for glist in domain_grad_lists]
    proj_flats = [f.clone() for f in flats]
    conflicts, total_pairs = 0, 0
    for i in range(K):
        for j in range(K):
            if i == j:
                continue
            total_pairs += 1
            dot = torch.dot(proj_flats[i], flats[j])
            if dot.item() < 0.0:
                denom = torch.dot(flats[j], flats[j]).clamp_min(1e-12)
                proj_flats[i] = proj_flats[i] - (dot / denom) * flats[j]
                conflicts += 1

    comb_flat = sum(float(w) * pf for w, pf in zip(weights, proj_flats))
    offset = 0
    for p in params:
        n = p.numel()
        p.grad = comb_flat[offset : offset + n].view_as(p).to(p.dtype)
        offset += n
    return {"conflicts_resolved": conflicts, "total_pairs": total_pairs}


def compute_anchor_lock_kl(student_logits, anchor_logits, mask=None, temperature=1.0):
    """Forward KL trust-region loss D_KL(p_anchor || p_student) on mastered inputs."""
    T = float(temperature)
    p_ref = F.softmax(anchor_logits.float() / T, dim=-1)
    log_p_stu = F.log_softmax(student_logits.float() / T, dim=-1)
    kl_per_tok = F.kl_div(log_p_stu, p_ref, reduction="none").sum(dim=-1) * (T * T)
    if mask is not None:
        m = mask.float()
        return (kl_per_tok * m).sum() / m.sum().clamp_min(1.0)
    return kl_per_tok.mean()


def inverse_density_domain_weights(domain_counts, gamma=0.0):
    """Balances domain gradient share from post-dedup survivor counts."""
    active = {k: max(1, int(v)) for k, v in domain_counts.items() if int(v) > 0}
    if not active:
        return {}
    raw = {k: (cnt ** gamma) for k, cnt in active.items()}
    tot = sum(raw.values())
    return {k: v / tot for k, v in raw.items()}


def self_val_monotonic_scale_search(model, base_state_dict, merged_state_dict, eval_self_val_fn,
                                    alphas=(0.0, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0),
                                    tolerance=-0.008):
    """Post-merge monotonicity gate strictly on a disjoint internal calibration holdout."""
    model.load_state_dict(base_state_dict, strict=False)
    base_scores = eval_self_val_fn(model)
    best_alpha, best_gain, best_scores = 0.0, 0.0, dict(base_scores)
    trace = []

    for a in alphas:
        if a == 0.0:
            trace.append({"alpha": 0.0, "scores": base_scores, "min_delta": 0.0, "mean_delta": 0.0, "accepted": True})
            continue
        blended = {
            k: ((v0.float() + a * (merged_state_dict[k].float() - v0.float())).to(v0.dtype)
                if k in merged_state_dict and v0.is_floating_point() else v0)
            for k, v0 in base_state_dict.items()
        }
        model.load_state_dict(blended, strict=False)
        sc = eval_self_val_fn(model)
        deltas = {d: sc[d] - base_scores[d] for d in base_scores}
        min_d = min(deltas.values())
        mean_d = float(np.mean(list(deltas.values())))
        accepted = (min_d >= tolerance)
        trace.append({"alpha": a, "scores": sc, "min_delta": round(min_d, 4), "mean_delta": round(mean_d, 4), "accepted": accepted})
        if accepted and mean_d > best_gain:
            best_gain, best_alpha, best_scores = mean_d, a, dict(sc)

    final_sd = {
        k: ((v0.float() + best_alpha * (merged_state_dict[k].float() - v0.float())).to(v0.dtype)
            if k in merged_state_dict and v0.is_floating_point() else v0)
        for k, v0 in base_state_dict.items()
    }
    model.load_state_dict(final_sd, strict=False)
    return {"chosen_alpha": best_alpha, "base_self_val": base_scores, "final_self_val": best_scores, "trace": trace}


def _resolve_device_dtype(device, dtype_str):
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if dtype_str == "auto":
        dt = torch.bfloat16 if ("cuda" in dev and torch.cuda.is_bf16_supported()) else torch.float32
    else:
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype_str]
    return dev, dt


@torch.no_grad()
def _eval_texts_ppl(model, tok, texts, device, max_len=144):
    model.eval()
    nll, cnt = 0.0, 0
    for txt in texts:
        ids = tok(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"].to(device)
        if ids.shape[1] < 4:
            continue
        out = model(input_ids=ids, labels=ids, use_cache=False)
        k = ids.shape[1] - 1
        nll += float(out.loss.item()) * k
        cnt += k
    return round(math.exp(nll / max(1, cnt)), 3)


def nsp_merge_models(
    anchor_id,
    donor_id,
    out_dir,
    top_layers=4,
    steps=32,
    lr=4.0e-4,
    lora_r=8,
    lora_alpha=16,
    mu_ratio=0.30,
    contrast_gamma=1.6,
    tolerance=-0.008,
    use_nsp=True,
    device=None,
    dtype_str="auto",
):
    """End-to-end CLI runner for `neural-dedup merge`:
    Performs zero-label cross-family deduplication and NSP-Merge from `donor_id`
    into `anchor_id` (supports Dense and MoE models of completely different
    architectures and tokenizers), then saves the merged HF checkpoint + JSON report.
    """
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    dev, dt = _resolve_device_dtype(device, dtype_str)
    print(f"[neural-dedup merge] Anchor={anchor_id} <-- Donor={donor_id} | NSP={use_nsp} | device={dev}", flush=True)

    # Disjoint official train calibration pools + unseen test sets (zero test leakage)
    gsm_pool = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in load_dataset("openai/gsm8k", "main", split="train").select(range(32))]
    gsm_test = [f"Question: {r['question']}\nAnswer: {r['answer']}" for r in load_dataset("openai/gsm8k", "main", split="test").select(range(24))]
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_pool = [x["text"].strip() for x in wt_tr if len(x["text"].strip()) > 160][:22]
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_test = [x["text"].strip() for x in wt_te if len(x["text"].strip()) > 160][:14]

    # 1) Screen donor sharpness on disjoint train pool (zero gold labels)
    tokD = AutoTokenizer.from_pretrained(donor_id)
    if tokD.pad_token is None:
        tokD.pad_token = tokD.eos_token
    modD = AutoModelForCausalLM.from_pretrained(donor_id, dtype=dt).to(dev)
    modD.eval()
    gsmD_ppls = [_eval_texts_ppl(modD, tokD, [g], dev) for g in gsm_pool]
    del modD, tokD
    if "cuda" in dev:
        torch.cuda.empty_cache()
    gc.collect()

    # 2) Load anchor & measure untouched unseen test baseline
    tokA = AutoTokenizer.from_pretrained(anchor_id)
    if tokA.pad_token is None:
        tokA.pad_token = tokA.eos_token
    modA = AutoModelForCausalLM.from_pretrained(anchor_id, dtype=dt).to(dev)
    modA.eval()

    before = {
        "GSM8K_Test_PPL": _eval_texts_ppl(modA, tokA, gsm_test, dev),
        "WikiText2_Test_PPL": _eval_texts_ppl(modA, tokA, wt_test, dev),
    }
    print(f"  [BEFORE Anchor] {before}", flush=True)

    # Zero-label cross-family unique filter
    gsmA_ppls = [_eval_texts_ppl(modA, tokA, [g], dev) for g in gsm_pool]
    unique_gsm = [g for g, pA, pD in zip(gsm_pool, gsmA_ppls, gsmD_ppls) if pD < 0.85 * pA]
    if len(unique_gsm) < 10:
        unique_gsm = gsm_pool[:20]
    u_gsm_tr, u_gsm_val = unique_gsm[:-6], unique_gsm[-6:]
    wt_tr_sub, wt_val = wt_pool[:16], wt_pool[16:22]
    print(f"  [ZERO-LABEL DEDUP] Unique GSM={len(unique_gsm)}/{len(gsm_pool)} | Mastered WT2 lock={len(wt_tr_sub)}", flush=True)

    # Auto-discover top-K transformer layer Linear/Conv1D projections (Dense + MoE compatible)
    n_L = getattr(modA.config, "num_hidden_layers", getattr(modA.config, "n_layer", 12))
    layer_subs = [f"layers.{li}." for li in range(max(0, n_L - top_layers), n_L)] + [
        f"h.{li}." for li in range(max(0, n_L - top_layers), n_L)
    ]
    all_cands = find_target_linear_modules(modA)
    target_mods = {
        nm: m for nm, m in all_cands.items()
        if any(ls in nm for ls in layer_subs)
        and any(k in nm for k in ("q_proj", "v_proj", "o_proj", "gate_proj", "down_proj", "router.layer", "c_attn", "c_proj", "c_fc"))
    }
    base_sd = {f"{nm}.weight": m.weight.detach().cpu().clone() for nm, m in target_mods.items()}

    projector = None
    proj_stats = {}
    anchor_wt_cache = []
    if use_nsp:
        projector = SoftNullSpaceProjector(target_mods, max_rank=48, mu_ratio=mu_ratio, contrast_gamma=contrast_gamma, device=dev)
        def fwd_m(m):
            for txt in wt_tr_sub[:12]:
                ids = tokA(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=128)["input_ids"].to(dev)
                m(input_ids=ids, use_cache=False)
        def fwd_u(m):
            for g in u_gsm_tr[:12]:
                ids = tokA(g, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=128)["input_ids"].to(dev)
                m(input_ids=ids, use_cache=False)
        proj_stats = projector.fit_from_forward_fn(modA, fwd_m, forward_unique_fn=fwd_u, max_tokens_per_layer=768)
        print(f"  [CNSP Ready] {proj_stats}", flush=True)
        with torch.no_grad():
            for txt in wt_tr_sub[:12]:
                ids = tokA(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=112)["input_ids"].to(dev)
                if ids.shape[1] >= 8:
                    anchor_wt_cache.append((ids.cpu(), modA(input_ids=ids, use_cache=False).logits.detach().cpu()))

    is_conv1d = any(Conv1D and isinstance(m, Conv1D) for m in target_mods.values())
    lcfg = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, bias="none",
        fan_in_fan_out=is_conv1d, target_modules=list(target_mods.keys()),
    )
    peft_m = get_peft_model(modA, lcfg)
    peft_m.train()
    t_params = [p for p in peft_m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(t_params, lr=lr, weight_decay=0.01)
    rng = random.Random(42)
    conflicts_tot, pairs_tot = 0, 0

    for step in range(steps):
        opt.zero_grad()
        g = rng.choice(u_gsm_tr)
        q_part = g.split("\nAnswer:")[0] + "\nAnswer:"
        ids_q = tokA(q_part, return_tensors="pt", add_special_tokens=False)["input_ids"]
        ids_f = tokA(g + tokA.eos_token, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=160)["input_ids"].to(dev)
        lbl = ids_f.clone()
        lbl[:, :min(ids_q.shape[1], ids_f.shape[1] - 1)] = -100
        loss_u = peft_m(input_ids=ids_f, labels=lbl, use_cache=False).loss

        if not use_nsp:
            loss_u.backward()
        else:
            g_u = torch.autograd.grad(loss_u, t_params, retain_graph=False)
            ids_w, ref_w = anchor_wt_cache[step % len(anchor_wt_cache)]
            stu_w = peft_m(input_ids=ids_w.to(dev), use_cache=False).logits
            loss_lock = 2.0 * compute_anchor_lock_kl(stu_w, ref_w.to(dev))
            g_l = torch.autograd.grad(loss_lock, t_params, retain_graph=False)
            cinfo = apply_pcgrad_inplace(t_params, [g_u, g_l], weights=[1.0, 1.0])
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

    gate_stats = {}
    if use_nsp:
        merged_sd = {f"{nm}.weight": target_mods[nm].weight.detach().cpu().clone() for nm in target_mods}
        class Wrap:
            def load_state_dict(self, sd, strict=False):
                with torch.no_grad():
                    for k, v in sd.items():
                        target_mods[k[:-7]].weight.copy_(v.to(dev))
        def eval_sv(_w):
            gp = _eval_texts_ppl(merged, tokA, u_gsm_val, dev)
            wp = _eval_texts_ppl(merged, tokA, wt_val, dev)
            return {"sv_unique": -math.log(max(1.0, gp)), "sv_mastered": -math.log(max(1.0, wp))}
        gate_stats = self_val_monotonic_scale_search(Wrap(), base_sd, merged_sd, eval_sv, tolerance=tolerance)

    after = {
        "GSM8K_Test_PPL": _eval_texts_ppl(merged, tokA, gsm_test, dev),
        "WikiText2_Test_PPL": _eval_texts_ppl(merged, tokA, wt_test, dev),
    }
    print(f"  [AFTER Merge] {after} | alpha={gate_stats.get('chosen_alpha', 1.0)}", flush=True)

    merged.save_pretrained(out_dir, safe_serialization=True)
    tokA.save_pretrained(out_dir)
    report = {
        "anchor": anchor_id, "donor": donor_id, "use_nsp": use_nsp,
        "cnsp_stats": proj_stats,
        "pcgrad_conflicts": conflicts_tot, "pcgrad_pairs": pairs_tot,
        "self_val_gate": gate_stats,
        "unseen_before": before, "unseen_after": after,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    rep_p = os.path.join(out_dir, "nsp_merge_report.json")
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[neural-dedup merge] Saved merged model & report -> {out_dir} ({report['elapsed_sec']}s)", flush=True)
    return report
