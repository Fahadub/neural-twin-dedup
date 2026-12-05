"""neural_dedup/pruner.py
One-command Activation-Guided Twin-Folding + Sequential Closed-Form Ridge Refit pruner
supporting standard HuggingFace SwiGLU / GeGLU causal LMs (Qwen2, Qwen3, Llama, Gemma2, Mistral).
"""
import os
import json
import time
import math
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM


def _get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        return model.model.language_model.layers
    raise ValueError("Unsupported model architecture: could not locate transformer layers list.")


def _set_intermediate_size(config, k_new):
    if hasattr(config, "intermediate_size"):
        config.intermediate_size = int(k_new)
    if hasattr(config, "text_config") and hasattr(config.text_config, "intermediate_size"):
        config.text_config.intermediate_size = int(k_new)


def eval_wikitext2_ppl(model, tok, device, max_tokens=2048, stride=256):
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in wt if len(x["text"].strip()) > 60)[:15000]
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"][:, :max_tokens].to(device)
    n_tok = ids.shape[1]
    nlls, cnt_tot = [], 0
    model.eval()
    with torch.no_grad():
        for start in range(0, n_tok - 1, stride):
            end = min(start + stride, n_tok)
            inp = ids[:, start:end]
            if inp.shape[1] < 2:
                continue
            out = model(input_ids=inp, labels=inp, use_cache=False)
            c = inp.shape[1] - 1
            nlls.append(float(out.loss.item()) * c)
            cnt_tot += c
    return round(math.exp(sum(nlls) / max(1, cnt_tot)), 3)


def build_calib_batches(tok, n_chunks=32, seq_len=256, batch_size=2):
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    max_chars = max(40000, n_chunks * seq_len * 8)
    text = "\n\n".join(x["text"] for x in wt if len(x["text"].strip()) > 80)[:max_chars]
    ids = tok(text, add_special_tokens=False)["input_ids"]
    chunks = [ids[i : i + seq_len] for i in range(0, min(len(ids) - seq_len, seq_len * n_chunks), seq_len)]
    batches = []
    for s in range(0, len(chunks), batch_size):
        b = chunks[s : s + batch_size]
        batches.append(torch.tensor(b, dtype=torch.long))
    return batches, sum(len(c) for c in chunks)


def prune_model(
    model_id,
    out_dir,
    cut_ratio=0.20,
    use_ridge_refit=True,
    ridge_lam_ratio=0.02,
    calib_chunks=32,
    calib_seq_len=256,
    block_size=4,
    round_multiple=64,
    eval_ppl=True,
    device=None,
    dtype_str="auto",
):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if dtype_str == "auto":
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    elif dtype_str == "bf16":
        dtype = torch.bfloat16
    elif dtype_str == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    print(f"[neural-dedup] Loading {model_id} on {device} ({dtype})...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()

    layers = _get_layers(model)
    n_layers = len(layers)
    k_orig = layers[0].mlp.down_proj.in_features
    k_raw = int(round(k_orig * (1.0 - cut_ratio)))
    k_new = max(round_multiple, (k_raw // round_multiple) * round_multiple)
    if k_new >= k_orig:
        raise ValueError(f"cut_ratio={cut_ratio} leaves k_new={k_new} >= k_orig={k_orig}.")

    params_before = sum(p.numel() for p in model.parameters())
    ppl_before = eval_wikitext2_ppl(model, tok, device) if eval_ppl else None
    print(f"  Model: {n_layers} layers | MLP width {k_orig} -> {k_new} (-{100*(1-k_new/k_orig):.1f}%) | params={params_before/1e6:.1f}M"
          + (f" | WT2 PPL before={ppl_before}" if ppl_before is not None else ""), flush=True)

    batches, calib_toks = build_calib_batches(tok, n_chunks=calib_chunks, seq_len=calib_seq_len)
    print(f"  Calibrating sequentially on {calib_toks:,} WikiText-2 train tokens (ridge_refit={use_ridge_refit})...", flush=True)

    total_twins = 0
    layer_stats = []

    for blk_s in range(0, n_layers, block_size):
        blk_e = min(n_layers, blk_s + block_size)
        if use_ridge_refit:
            grams = {li: torch.zeros((k_orig, k_orig), dtype=torch.float32, device=device) for li in range(blk_s, blk_e)}
        else:
            sum_sq = {li: torch.zeros(k_orig, dtype=torch.float32, device=device) for li in range(blk_s, blk_e)}
        n_tok_seen = 0
        hooks = []
        for li in range(blk_s, blk_e):
            def _mk(idx):
                def _pre(mod, inp):
                    x = inp[0].detach().reshape(-1, k_orig).float()
                    if use_ridge_refit:
                        grams[idx].addmm_(x.T, x)
                    else:
                        sum_sq[idx].add_((x * x).sum(dim=0))
                return _pre
            hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(_mk(li)))

        with torch.no_grad():
            for b in batches:
                bg = b.to(device)
                n_tok_seen += int(bg.numel())
                _ = model(input_ids=bg, use_cache=False)
        for hk in hooks:
            hk.remove()

        for li in range(blk_s, blk_e):
            mlp = layers[li].mlp
            Wg = mlp.gate_proj.weight.data.float()
            Wu = mlp.up_proj.weight.data.float()
            Wd = mlp.down_proj.weight.data.float()

            if use_ridge_refit:
                G = grams.pop(li)
                diag_g = torch.diagonal(G).clamp_min(1e-10)
            else:
                G = None
                diag_g = sum_sq.pop(li).clamp_min(1e-10)

            act_rms = torch.sqrt(diag_g / max(1, n_tok_seen))
            dn = Wd.norm(dim=0).clamp_min(1e-8)
            gn = Wg.norm(dim=1).clamp_min(1e-8)
            un = Wu.norm(dim=1).clamp_min(1e-8)
            imp = act_rms * dn

            # Twin neuron detection
            Wdn = Wd / dn[None, :]
            S = Wdn.T @ Wdn
            S.fill_diagonal_(-1.0)
            nn_cd, nn_j = S.max(dim=1)
            del Wdn, S

            cand = torch.where(nn_cd >= 0.45)[0].tolist()
            pairs, seen = [], set()
            for i in cand:
                j = int(nn_j[i].item())
                key = (min(i, j), max(i, j))
                if key in seen:
                    continue
                seen.add(key)
                cg = float(torch.dot(Wg[i], Wg[j]) / (gn[i] * gn[j]))
                if cg < 0.35:
                    continue
                cu = float(torch.dot(Wu[i], Wu[j]) / (un[i] * un[j]))
                if cu < 0.30:
                    continue
                s_id, d_id = (i, j) if imp[i] >= imp[j] else (j, i)
                pairs.append((float(nn_cd[i].item()) + cg + cu, s_id, d_id))

            pairs.sort(reverse=True)
            used_d, used_s, twins_here = set(), set(), 0
            for _, s_id, d_id in pairs:
                if d_id in used_d or d_id in used_s or s_id in used_d:
                    continue
                if not use_ridge_refit:
                    Wd[:, s_id] = Wd[:, s_id] + Wd[:, d_id]
                imp[s_id] = imp[s_id] + imp[d_id] * 0.5
                imp[d_id] = -1.0
                used_d.add(d_id)
                used_s.add(s_id)
                twins_here += 1
            total_twins += twins_here

            keep_idx, _ = torch.sort(torch.topk(imp, k=k_new, largest=True).indices)
            keep_mask = torch.zeros(k_orig, dtype=torch.bool, device=device)
            keep_mask[keep_idx] = True
            drop_idx = torch.where(~keep_mask)[0]

            rel_bef, rel_aft = None, None
            if use_ridge_refit and G is not None:
                WdT = Wd.T
                tot_e = float((WdT * (G @ WdT)).sum().item())
                Wd_D_T = WdT[drop_idx, :]
                raw_e = float((Wd_D_T * (G[drop_idx][:, drop_idx] @ Wd_D_T)).sum().item())
                G_KK = G[keep_idx][:, keep_idx]
                G_KD = G[keep_idx][:, drop_idx]
                rhs = G_KD @ Wd_D_T
                del G, G_KD
                lam = max(1e-4, ridge_lam_ratio * float(torch.diagonal(G_KK).mean().item()))
                G_KK.diagonal().add_(lam)
                L_chol = torch.linalg.cholesky(G_KK)
                delta_T = torch.cholesky_solve(rhs, L_chol)
                del L_chol
                G_KK.diagonal().sub_(lam)
                refit_e = max(0.0, raw_e - 2.0 * float((delta_T * rhs).sum().item()) + float((delta_T * (G_KK @ delta_T)).sum().item()))
                del G_KK, rhs
                rel_bef = round(math.sqrt(max(0.0, raw_e) / max(1e-8, tot_e)) * 100.0, 2)
                rel_aft = round(math.sqrt(max(0.0, refit_e) / max(1e-8, tot_e)) * 100.0, 2)
                Wd_new = (Wd[:, keep_idx] + delta_T.T).to(dtype).contiguous()
                del delta_T
            else:
                Wd_new = Wd[:, keep_idx].to(dtype).contiguous()

            Wg_new = Wg[keep_idx, :].to(dtype).contiguous()
            Wu_new = Wu[keep_idx, :].to(dtype).contiguous()

            mlp.gate_proj = nn.Linear(Wg_new.shape[1], k_new, bias=False, device=device, dtype=dtype)
            mlp.up_proj   = nn.Linear(Wu_new.shape[1], k_new, bias=False, device=device, dtype=dtype)
            mlp.down_proj = nn.Linear(k_new, Wd_new.shape[0], bias=False, device=device, dtype=dtype)
            mlp.gate_proj.weight.data.copy_(Wg_new)
            mlp.up_proj.weight.data.copy_(Wu_new)
            mlp.down_proj.weight.data.copy_(Wd_new)
            layer_stats.append({"layer": li, "twins": twins_here, "rel_err_before_pct": rel_bef, "rel_err_after_pct": rel_aft})

        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    _set_intermediate_size(model.config, k_new)
    params_after = sum(p.numel() for p in model.parameters())
    ppl_after = eval_wikitext2_ppl(model, tok, device) if eval_ppl else None

    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)

    report = {
        "model_id": model_id,
        "k_orig": k_orig,
        "k_new": k_new,
        "cut_pct": round(100.0 * (1.0 - k_new / k_orig), 2),
        "params_before": params_before,
        "params_after": params_after,
        "params_removed": params_before - params_after,
        "total_twins_folded": total_twins,
        "ridge_refit": use_ridge_refit,
        "wikitext2_ppl_before": ppl_before,
        "wikitext2_ppl_after": ppl_after,
        "mean_rel_l2_err_before_pct": round(float(np.mean([x["rel_err_before_pct"] for x in layer_stats])), 2) if use_ridge_refit else None,
        "mean_rel_l2_err_after_pct": round(float(np.mean([x["rel_err_after_pct"] for x in layer_stats])), 2) if use_ridge_refit else None,
        "sec": round(time.time() - t0, 1),
        "layer_stats": layer_stats,
    }
    rep_p = os.path.join(out_dir, "neural_dedup_report.json")
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[neural-dedup] DONE in {report['sec']}s | Params: {params_before/1e6:.1f}M -> {params_after/1e6:.1f}M | "
          f"Twins={total_twins} | PPL: {ppl_before} -> {ppl_after} | Saved -> {out_dir}", flush=True)
    return report
