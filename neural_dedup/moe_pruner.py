"""neural_dedup/moe_pruner.py
Physical MoE Expert Deduplication + Closed-Form MoE Ridge Refit (0-Retrain).
Scans all MoE experts across all layers on live calibration tokens, ranks
experts by redundancy-discounted energy, physically slices redundant experts
from weight tensors, and solves exact closed-form Ridge compensation on
surviving experts' output projections.
"""
import os
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM


@torch.no_grad()
def _eval_parallel_expert(moe_layer, X, expert_idx):
    W_in = moe_layer.input_linear.weight[expert_idx]
    W_out = moe_layer.output_linear.weight[expert_idx]
    proj = F.linear(X, W_in)
    gate, up = proj.chunk(2, dim=-1)
    h = F.silu(gate) * up
    y = F.linear(h, W_out)
    return h, y


@torch.no_grad()
def _collect_moe_inputs(model, tok, calib_texts, device, max_tokens=640):
    n_L = len(model.model.layers)
    buf = {li: [] for li in range(n_L)}
    cnt = {li: 0 for li in range(n_L)}
    hooks = []
    for li, layer in enumerate(model.model.layers):
        moe = getattr(layer, "block_sparse_moe", getattr(layer, "mlp", None))
        if moe is None:
            continue
        def make_h(idx):
            def hk(_m, inp, _out):
                if cnt[idx] >= max_tokens:
                    return
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                rem = max_tokens - cnt[idx]
                if x.shape[0] > rem:
                    x = x[torch.linspace(0, x.shape[0] - 1, rem, device=x.device).long()]
                buf[idx].append(x.cpu())
                cnt[idx] += x.shape[0]
            return hk
        hooks.append(moe.register_forward_hook(make_h(li)))

    model.eval()
    for txt in calib_texts:
        ids = tok(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=128)["input_ids"].to(device)
        if ids.shape[1] >= 4:
            model(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    return {li: torch.cat(buf[li], dim=0) for li in range(n_L) if buf[li]}


@torch.no_grad()
def _eval_wt2_ppl(model, tok, device, max_chunks=14):
    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    chunks = [x["text"].strip() for x in wt_te if len(x["text"].strip()) > 160][:max_chunks]
    model.eval()
    nll, cnt = 0.0, 0
    for txt in chunks:
        ids = tok(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=144)["input_ids"].to(device)
        if ids.shape[1] < 4:
            continue
        out = model(input_ids=ids, labels=ids, use_cache=False)
        k = ids.shape[1] - 1
        nll += float(out.loss.item()) * k
        cnt += k
    return round(math.exp(nll / max(1, cnt)), 3)


def prune_moe_experts(
    model_id,
    out_dir,
    cut_ratio=0.25,
    keep_experts=None,
    use_ridge_refit=True,
    ridge_lam_ratio=0.25,
    calib_chunks=20,
    eval_ppl=True,
    device=None,
    dtype_str="auto",
):
    """Physically prunes redundant MoE experts and applies closed-form Ridge Refit
    to surviving experts (currently supports parallel-expert MoEs such as
    GraniteMoeForCausalLM)."""
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = torch.float32 if (dtype_str == "fp32" or dev == "cpu") else torch.bfloat16

    print(f"[neural-dedup prune-moe] Loading {model_id} on {dev}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dt).to(dev)
    model.eval()

    orig_params = sum(p.numel() for p in model.parameters())
    E = getattr(model.config, "num_local_experts", None)
    top_k = getattr(model.config, "num_experts_per_tok", 2)
    if E is None:
        raise ValueError(f"Model {model_id} does not expose `num_local_experts` in config.")
    K = int(keep_experts) if keep_experts is not None else max(top_k, int(round(E * (1.0 - cut_ratio))))
    if K < top_k:
        raise ValueError(f"keep_experts ({K}) cannot be smaller than num_experts_per_tok ({top_k}).")

    ppl_before = _eval_wt2_ppl(model, tok, dev) if eval_ppl else None
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    calib_texts = [x["text"].strip() for x in wt_tr if len(x["text"].strip()) > 160][:calib_chunks]
    X_by_layer = _collect_moe_inputs(model, tok, calib_texts, dev, max_tokens=640)

    err_pre_list, err_post_list, max_twins = [], [], []
    n_L = len(model.model.layers)

    with torch.no_grad():
        for li in range(n_L):
            moe = getattr(model.model.layers[li], "block_sparse_moe", None)
            if moe is None or not hasattr(moe, "input_linear"):
                raise ValueError("Layer does not use parallel-expert `block_sparse_moe.input_linear` layout.")
            X = X_by_layer[li].to(dev)
            N = X.shape[0]
            r_logits = F.linear(X, moe.router.layer.weight.data.float())
            tv, ti = torch.topk(r_logits, k=top_k, dim=-1)
            G_orig = torch.zeros(N, E, device=dev)
            G_orig.scatter_(1, ti, F.softmax(tv, dim=-1))

            H_list, Y_list, flat_Y = [], [], []
            weighted_energy = np.zeros(E, dtype=np.float64)
            Y_orig_total = torch.zeros(N, X.shape[1], device=dev)
            for e in range(E):
                h_e, y_e = _eval_parallel_expert(moe, X.to(moe.input_linear.weight.dtype), e)
                h_e, y_e = h_e.float(), y_e.float()
                H_list.append(h_e)
                Y_list.append(y_e)
                wy = G_orig[:, e : e + 1] * y_e
                Y_orig_total += wy
                weighted_energy[e] = float(torch.sqrt((wy ** 2).sum(dim=-1).mean()).item())
                flat_Y.append(y_e[:96].reshape(-1))

            F_mat = F.normalize(torch.stack(flat_Y, dim=0), dim=1)
            S_cos = (F_mat @ F_mat.T).cpu().numpy()
            np.fill_diagonal(S_cos, -1.0)
            top1_cos = S_cos.max(axis=1)
            max_twins.append(float(top1_cos.max()))

            uniq_score = weighted_energy * (1.0 - 0.50 * np.clip(top1_cos, 0.0, 1.0))
            kt = sorted(np.argsort(-uniq_score)[:K].tolist())
            kt_t = torch.tensor(kt, dtype=torch.long, device=dev)

            r_new = r_logits[:, kt_t]
            tv_n, ti_n = torch.topk(r_new, k=top_k, dim=-1)
            G_new = torch.zeros(N, K, device=dev)
            G_new.scatter_(1, ti_n, F.softmax(tv_n, dim=-1))

            Y_pruned = torch.zeros_like(Y_orig_total)
            for loc_k, orig_e in enumerate(kt):
                Y_pruned += G_new[:, loc_k : loc_k + 1] * Y_list[orig_e]

            orig_norm = float(Y_orig_total.norm().item()) + 1e-8
            err_pre = float((Y_orig_total - Y_pruned).norm().item()) / orig_norm
            err_pre_list.append(err_pre)

            R_total = Y_orig_total - Y_pruned
            new_out_list = []
            Y_refit = torch.zeros_like(Y_orig_total)
            for loc_k, orig_e in enumerate(kt):
                W_out_0 = moe.output_linear.weight.data[orig_e].float().clone()
                gk = G_new[:, loc_k]
                mask = gk > 1e-6
                if use_ridge_refit and int(mask.sum().item()) >= 8:
                    A = gk[mask].unsqueeze(1) * H_list[orig_e][mask]
                    R_k = gk[mask].unsqueeze(1) * R_total[mask]
                    ATA = A.T @ A
                    lam = max(1e-2, ridge_lam_ratio * float(torch.diag(ATA).mean().item()))
                    dW_T = torch.linalg.solve(ATA + lam * torch.eye(ATA.shape[0], device=dev), A.T @ R_k)
                    W_out_new = W_out_0 + dW_T.T
                else:
                    W_out_new = W_out_0
                new_out_list.append(W_out_new.to(moe.output_linear.weight.dtype))
                Y_refit += gk.unsqueeze(1) * F.linear(H_list[orig_e], W_out_new)

            err_post = float((Y_orig_total - Y_refit).norm().item()) / orig_norm
            err_post_list.append(err_post)

            # Physically slice experts & router from model
            moe.input_linear.weight = nn.Parameter(moe.input_linear.weight.data[kt_t].clone())
            moe.input_linear.num_experts = K
            moe.output_linear.weight = nn.Parameter(torch.stack(new_out_list, dim=0))
            moe.output_linear.num_experts = K
            new_rl = nn.Linear(moe.router.input_size, K, bias=False, device=dev, dtype=moe.router.layer.weight.dtype)
            new_rl.weight = nn.Parameter(moe.router.layer.weight.data[kt_t].clone())
            moe.router.layer = new_rl
            moe.router.num_experts = K

    model.config.num_local_experts = K
    pruned_params = sum(p.numel() for p in model.parameters())
    ppl_after = _eval_wt2_ppl(model, tok, dev) if eval_ppl else None

    mean_pre, mean_post = float(np.mean(err_pre_list)), float(np.mean(err_post_list))
    err_cut = round(100.0 * (1.0 - mean_post / max(1e-8, mean_pre)), 1)

    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    report = {
        "model": model_id,
        "orig_experts_per_layer": E, "kept_experts_per_layer": K,
        "deleted_experts_total": n_L * (E - K),
        "orig_params_M": round(orig_params / 1e6, 2),
        "pruned_params_M": round(pruned_params / 1e6, 2),
        "size_reduction_pct": round(100.0 * (1.0 - pruned_params / orig_params), 2),
        "max_expert_twin_cosine": round(float(max(max_twins)), 4),
        "mean_layer_err_before_ridge_pct": round(100.0 * mean_pre, 2),
        "mean_layer_err_after_ridge_pct": round(100.0 * mean_post, 2),
        "ridge_error_reduction_pct": err_cut,
        "wikitext2_ppl_before": ppl_before, "wikitext2_ppl_after": ppl_after,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "moe_prune_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[neural-dedup prune-moe] DONE: {E}->{K} experts/L (-{report['size_reduction_pct']}%) | Ridge err cut=-{err_cut}% | PPL: {ppl_before} -> {ppl_after}", flush=True)
    return report
