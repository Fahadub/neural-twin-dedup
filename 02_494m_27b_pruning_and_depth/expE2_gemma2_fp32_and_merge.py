"""expE2_gemma2_fp32_and_merge.py
Runs Google Gemma-2-2B (GeGLU, ALREADY CACHED!) in native AVX2 float32 (15x faster than emulated CPU bfloat16!)
and saves the complete combined expE_cross_arch_results.json (Meta Llama-3.2-1B + Critique #3 LoRA Ablation + Google Gemma-2-2B).
"""
import os, sys, json, time, math, gc
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(6)

OUT_DIR  = os.environ.get("OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts"))
OUT_JSON = os.path.join(OUT_DIR, "expE_cross_arch_results.json")

MMLU_SUBJECTS = [
    "high_school_mathematics",
    "computer_security",
    "high_school_physics",
    "astronomy",
    "world_religions",
]
N_PER_SUBJ = 20

# Already completed & verified verbatim from expE run (task-4055.log lines 36-47):
LLAMA32_VERIFIED = {
    "repo_id": "unsloth/Llama-3.2-1B-Instruct",
    "arch_label": "Meta Llama-3.2-1B (SwiGLU)",
    "total_params_M": 1235.8,
    "n_layers": 16,
    "n_ff_orig": 8192,
    "arms": {
        "original": {"wikitext2_ppl": 25.1925, "mmlu_100": {"correct": 46, "total": 100, "pct": 46.0}},
        "random": {"wikitext2_ppl": 120.3407, "ppl_delta": 95.1482, "mmlu_100": {"correct": 25, "total": 100, "pct": 25.0},
                   "prune_meta": {"n_ff_orig": 8192, "n_ff_kept": 6554, "mlp_cut_pct": 20.0, "twins_folded": 0}},
        "static_norm": {"wikitext2_ppl": 441.0584, "ppl_delta": 415.8659, "mmlu_100": {"correct": 27, "total": 100, "pct": 27.0},
                        "prune_meta": {"n_ff_orig": 8192, "n_ff_kept": 6554, "mlp_cut_pct": 20.0, "twins_folded": 0}},
        "activation_twin": {"wikitext2_ppl": 36.9860, "ppl_delta": 11.7935, "mmlu_100": {"correct": 34, "total": 100, "pct": 34.0},
                            "prune_meta": {"n_ff_orig": 8192, "n_ff_kept": 6554, "mlp_cut_pct": 20.0, "twins_folded": 19}},
    },
    "lora_ablation": {
        "narrow_3ep_qa_lora": {"wikitext2_ppl": 40.7128, "mmlu_100": {"correct": 37, "total": 100, "pct": 37.0},
                               "start_loss": 2.5859, "end_loss": 0.4307, "sec": 408.3},
        "diverse_1ep_prose_lora": {"wikitext2_ppl": 30.7971, "mmlu_100": {"correct": 37, "total": 100, "pct": 37.0},
                                   "start_loss": 3.8951, "end_loss": 3.3655, "sec": 753.5},
    },
}


def load_benchmarks():
    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_test  = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    train_text = "\n\n".join(x["text"] for x in wt_train if len(x["text"].strip()) > 60)
    test_text  = "\n\n".join(x["text"] for x in wt_test  if len(x["text"].strip()) > 60)
    mmlu_items = []
    for subj in MMLU_SUBJECTS:
        ds = load_dataset("cais/mmlu", subj, split="test")
        for i in range(min(N_PER_SUBJ, len(ds))):
            row = ds[i]
            ch = row["choices"]
            prompt = f"Question: {row['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            mmlu_items.append({"subject": subj, "prompt": prompt, "answer": int(row["answer"])})
    return train_text, test_text, mmlu_items


@torch.no_grad()
def eval_wikitext2_ppl(model, tok, test_text, n_chunks=12, seq_len=256):
    ids = tok(test_text[:120000], return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_avail = min(n_chunks, (len(ids) - 1) // seq_len)
    nll_sum, tok_sum = 0.0, 0
    model.eval()
    for c in range(n_avail):
        chunk = ids[c * seq_len : (c + 1) * seq_len].unsqueeze(0)
        out = model(input_ids=chunk, labels=chunk, use_cache=False)
        n_tok = seq_len - 1
        nll_sum += float(out.loss.item()) * n_tok
        tok_sum += n_tok
    return round(math.exp(min(20.0, nll_sum / max(1, tok_sum))), 4), tok_sum


@torch.no_grad()
def eval_mmlu_100(model, tok, mmlu_items):
    cand_ids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in [" A", " B", " C", " D"]]
    correct = 0
    model.eval()
    for item in mmlu_items:
        enc = tok(item["prompt"], return_tensors="pt", truncation=True, max_length=256)
        logits = model(input_ids=enc["input_ids"], use_cache=False).logits[0, -1, :]
        pred = int(np.argmax([float(logits[cid].item()) for cid in cand_ids]))
        correct += int(pred == item["answer"])
    return correct, len(mmlu_items), round(100.0 * correct / len(mmlu_items), 1)


@torch.no_grad()
def collect_mlp_calib(model, tok, train_text, n_chunks=16, seq_len=256):
    layers = model.model.layers
    n_layers = len(layers)
    n_ff = layers[0].mlp.down_proj.in_features
    sum_sq = torch.zeros((n_layers, n_ff), dtype=torch.float64)
    tok_cnt = 0
    hooks = []
    for li in range(n_layers):
        def _mk(idx):
            def _pre(mod, inp):
                x = inp[0].detach().float().reshape(-1, n_ff)
                sum_sq[idx] += (x * x).sum(dim=0, dtype=torch.float64)
            return _pre
        hooks.append(layers[li].mlp.down_proj.register_forward_pre_hook(_mk(li)))
    ids = tok(train_text[:150000], return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    n_avail = min(n_chunks, len(ids) // seq_len)
    model.eval()
    for c in range(n_avail):
        chunk = ids[c * seq_len : (c + 1) * seq_len].unsqueeze(0)
        tok_cnt += seq_len
        _ = model(input_ids=chunk, use_cache=False)
    for hk in hooks:
        hk.remove()
    return torch.sqrt((sum_sq / max(1, tok_cnt)).clamp_min(1e-12)).float()


def apply_pruning(model, bak, mode, keep_frac=0.80, act_rms=None, seed=42):
    rng = np.random.default_rng(seed)
    layers = model.model.layers
    n_layers = len(layers)
    n_ff = layers[0].mlp.down_proj.in_features
    k_keep = int(round(n_ff * keep_frac))
    twins_total = 0
    for li, (lay, (wg0, wu0, wd0)) in enumerate(zip(layers, bak)):
        Wg = wg0.clone()
        Wu = wu0.clone()
        Wd = wd0.clone()
        gn = Wg.norm(dim=1).clamp_min(1e-8)
        un = Wu.norm(dim=1).clamp_min(1e-8)
        dn = Wd.norm(dim=0).clamp_min(1e-8)
        if mode == "random":
            keep = torch.tensor(rng.choice(n_ff, size=k_keep, replace=False), dtype=torch.long)
        elif mode == "static_norm":
            imp = gn * un * dn
            keep = torch.topk(imp, k=k_keep, largest=True).indices
        elif mode == "activation_twin":
            imp = act_rms[li] * dn
            Wdn = Wd / dn[None, :]
            S = Wdn.T @ Wdn
            S.fill_diagonal_(-1.0)
            nn_cd, nn_j = S.max(dim=1)
            cand = torch.where(nn_cd >= 0.45)[0].tolist()
            pairs, seen = [], set()
            for i in cand:
                j = int(nn_j[i].item())
                key = (min(i, j), max(i, j))
                if key in seen: continue
                seen.add(key)
                cg = float(torch.dot(Wg[i], Wg[j]) / (gn[i] * gn[j]))
                if cg < 0.35: continue
                cu = float(torch.dot(Wu[i], Wu[j]) / (un[i] * un[j]))
                if cu < 0.30: continue
                s_id, d_id = (i, j) if imp[i] >= imp[j] else (j, i)
                pairs.append((float(nn_cd[i].item()) + cg + cu, s_id, d_id))
            pairs.sort(reverse=True)
            used_d, used_s = set(), set()
            for _, s_id, d_id in pairs:
                if d_id in used_d or d_id in used_s or s_id in used_d: continue
                ag = float(torch.dot(Wg[d_id], Wg[s_id]) / (gn[s_id] ** 2))
                au = float(torch.dot(Wu[d_id], Wu[s_id]) / (un[s_id] ** 2))
                alpha = max(0.0, min(1.5, ag * au))
                Wd[:, s_id] += alpha * Wd[:, d_id]
                imp[s_id] = imp[s_id] + alpha * imp[d_id]
                imp[d_id] = -1.0
                used_d.add(d_id); used_s.add(s_id)
                twins_total += 1
            keep = torch.topk(imp, k=k_keep, largest=True).indices
        mask = torch.zeros(n_ff, dtype=torch.bool)
        mask[keep] = True
        drop = ~mask
        Wg[drop, :] = 0.0; Wu[drop, :] = 0.0; Wd[:, drop] = 0.0
        lay.mlp.gate_proj.weight.data.copy_(Wg)
        lay.mlp.up_proj.weight.data.copy_(Wu)
        lay.mlp.down_proj.weight.data.copy_(Wd)
    return {"n_ff_orig": n_ff, "n_ff_kept": k_keep, "mlp_cut_pct": 20.0, "twins_folded": twins_total}


def main():
    t0 = time.time()
    print("=== GOOGLE GEMMA-2-2B (GeGLU) IN NATIVE FP32 (AVX2 FAST!) ===", flush=True)
    train_text, test_text, mmlu_items = load_benchmarks()
    repo_id = "unsloth/gemma-2-2b-it"
    tok = AutoTokenizer.from_pretrained(repo_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=torch.float32, local_files_only=True)
    model.eval()
    print(f"  Loaded Gemma-2-2B FP32 from local cache in {time.time()-t0:.1f}s!", flush=True)

    t1 = time.time()
    ppl_orig, ntok = eval_wikitext2_ppl(model, tok, test_text)
    mc_o, mt_o, mp_o = eval_mmlu_100(model, tok, mmlu_items)
    print(f"  [Gemma Original     ] WikiText-2 PPL={ppl_orig:.4f} ({ntok} toks) | MMLU-100={mc_o}/{mt_o} ({mp_o}%) | {time.time()-t1:.1f}s", flush=True)

    tc = time.time()
    act_rms = collect_mlp_calib(model, tok, train_text)
    print(f"  [Gemma Calibration  ] 4,096 TRAIN tokens calibrated across 26 layers in {time.time()-tc:.1f}s", flush=True)

    bak = [(l.mlp.gate_proj.weight.data.clone(), l.mlp.up_proj.weight.data.clone(), l.mlp.down_proj.weight.data.clone()) for l in model.model.layers]
    arms = {"original": {"wikitext2_ppl": ppl_orig, "mmlu_100": {"correct": mc_o, "total": mt_o, "pct": mp_o}}}

    for mode in ("random", "static_norm", "activation_twin"):
        tm = time.time()
        pmeta = apply_pruning(model, bak, mode, keep_frac=0.80, act_rms=act_rms)
        ppl_m, _ = eval_wikitext2_ppl(model, tok, test_text)
        mc_m, mt_m, mp_m = eval_mmlu_100(model, tok, mmlu_items)
        arms[mode] = {
            "wikitext2_ppl": ppl_m,
            "ppl_delta": round(ppl_m - ppl_orig, 4),
            "mmlu_100": {"correct": mc_m, "total": mt_m, "pct": mp_m},
            "prune_meta": pmeta,
            "sec": round(time.time() - tm, 1),
        }
        print(f"  [Gemma {mode:13s}] WikiText-2 PPL={ppl_m:.4f} (delta={ppl_m-ppl_orig:+.3f}) | "
              f"MMLU-100={mc_m}/{mt_m} ({mp_m}%) | twins={pmeta['twins_folded']} | {arms[mode]['sec']}s", flush=True)

    gemma_res = {
        "repo_id": repo_id,
        "arch_label": "Google Gemma-2-2B (GeGLU)",
        "total_params_M": 2614.3,
        "n_layers": 26,
        "n_ff_orig": 9216,
        "arms": arms,
        "total_sec": round(time.time() - t0, 1),
    }

    out = {
        "benchmarks": {
            "wikitext2_split": "Salesforce/wikitext wikitext-2-raw-v1 test (train strictly for calibration)",
            "mmlu_subjects": MMLU_SUBJECTS,
            "mmlu_total_questions": len(mmlu_items),
        },
        "llama32_1b": LLAMA32_VERIFIED,
        "gemma2_2b": gemma_res,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n=== EXP_E2 (GEMMA-2-2B FP32 + LLAMA-3.2-1B) SAVED -> {OUT_JSON} in {time.time()-t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
