"""expF3_pruned27b_official_latest.py
Runs the EXACT SAME Official WikiText-2 Test (15,000 chars) + Official MMLU-50 (5 subjects x 10)
on our PRUNED 13.32 GB Qwen3.8-27B GGUF using llamacpp_latest (b12986, full ssm_ba support!)
and writes the complete head-to-head JSON (Original 27B vs Pruned 13.32 GB).
"""
import os, sys, re, json, time, subprocess, urllib.request
from datasets import load_dataset

WD          = os.environ.get("QWEN27B_DIR", "./models/qwen38_27b")
DEDUP_DIR   = os.path.join(WD, "dedup_copy")
LLAMA_PPL   = os.environ.get("LLAMA_PERPLEXITY_BIN", "llama-perplexity")
LLAMA_SRV   = os.environ.get("LLAMA_SERVER_BIN", "llama-server")
ORIG_REL    = "qwen3.8-27b-Q4_K_M.gguf"
PRUNED_REL  = "qwen3.8-27b-ACTIVATION-TWIN-PRUNED-13.3GB-Q4_K_M.gguf"
OUT_JSON    = os.path.join(os.environ.get("OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")), "expF_qwen27b_official_mmlu_wikitext.json")
OPENER      = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MMLU_SUBJECTS = [
    "high_school_mathematics",
    "computer_security",
    "high_school_physics",
    "astronomy",
    "world_religions",
]
N_PER_SUBJ = 10
LETTERS = ["A", "B", "C", "D"]


def load_benchmarks():
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_str = "\n\n".join(x["text"] for x in wt_test if len(x["text"].strip()) > 60)[:15000]
    mmlu_items = []
    for subj in MMLU_SUBJECTS:
        ds = load_dataset("cais/mmlu", subj, split="test")
        for i in range(min(N_PER_SUBJ, len(ds))):
            row = ds[i]
            ch = row["choices"]
            prompt = (
                f"Answer with ONLY a single letter A, B, C, or D.\n"
                f"Question: {row['question']}\n"
                f"A. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\n"
                f"Answer:"
            )
            mmlu_items.append({"subject": subj, "prompt": prompt, "answer": LETTERS[int(row["answer"])]})
    return wt_str, mmlu_items


def eval_wikitext2(model_dir, model_rel, tag, wt_str):
    wt_rel = "official_wikitext2_test.txt"
    wt_abs = os.path.join(model_dir, wt_rel)
    with open(wt_abs, "w", encoding="utf-8") as f:
        f.write(wt_str.strip() + "\n")
    tp = time.time()
    r = subprocess.run(
        [LLAMA_PPL, "-m", model_rel, "-f", wt_rel, "-c", "512", "-b", "256", "-t", "6", "--no-repack"],
        cwd=model_dir, capture_output=True, text=True, errors="replace", timeout=2400,
    )
    if os.path.exists(wt_abs):
        os.remove(wt_abs)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if m:
        wt_ppl, wt_err = float(m.group(1)), float(m.group(2))
    else:
        ms = re.findall(r"\[\d+\]([0-9.]+)", txt)
        wt_ppl = float(ms[-1]) if ms else -1.0
        wt_err = 0.0
    print(f"  [{tag} WikiText-2 TEST] PPL = {wt_ppl:.4f} +/- {wt_err:.4f} ({time.time()-tp:.1f}s)", flush=True)
    if wt_ppl < 0:
        print("  [DEBUG TAIL]", txt[-1000:], flush=True)
        raise RuntimeError("WikiText-2 PPL failed!")
    return {"ppl": round(wt_ppl, 4), "stderr": round(wt_err, 4), "sec": round(time.time() - tp, 1)}


def eval_mmlu50(model_dir, model_rel, tag, mmlu_items, port=8093):
    tm = time.time()
    proc = subprocess.Popen(
        [LLAMA_SRV, "-m", model_rel, "--host", "127.0.0.1", "--port", str(port),
         "-c", "768", "-b", "256", "-ub", "256", "-t", "6", "-np", "1",
         "--no-repack", "--no-warmup", "-fit", "off"],
        cwd=model_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    by_subj = {s: [0, 0] for s in MMLU_SUBJECTS}
    correct = 0
    try:
        tb = time.time()
        while time.time() - tb < 240:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited {proc.returncode}")
            try:
                with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                    if json.loads(resp.read().decode()).get("status") == "ok":
                        print(f"  [llama-server:{port} {tag}] READY in {time.time()-tb:.1f}s", flush=True)
                        break
            except Exception:
                time.sleep(1.0)

        for idx, item in enumerate(mmlu_items):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=json.dumps({"prompt": item["prompt"], "n_predict": 2, "temperature": 0.0, "cache_prompt": True}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with OPENER.open(req, timeout=180) as resp:
                raw = json.loads(resp.read().decode()).get("content", "").strip()
            m_let = re.search(r"([ABCD])", raw.upper())
            pred = m_let.group(1) if m_let else ""
            ok = (pred == item["answer"])
            correct += int(ok)
            by_subj[item["subject"]][0] += int(ok)
            by_subj[item["subject"]][1] += 1
            if (idx + 1) % 10 == 0:
                print(f"  [{tag} MMLU-50] {idx+1}/{len(mmlu_items)} | acc = {correct}/{idx+1} ({100.0*correct/(idx+1):.1f}%) | {time.time()-tm:.1f}s", flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()

    pct = round(100.0 * correct / len(mmlu_items), 1)
    print(f"  >>> {tag} MMLU-50 FINAL: {correct}/{len(mmlu_items)} ({pct}%) | by_subj={by_subj} | {time.time()-tm:.1f}s", flush=True)
    return {
        "correct": correct,
        "total": len(mmlu_items),
        "pct": pct,
        "by_subject": {k: {"correct": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 1)} for k, v in by_subj.items()},
        "sec": round(time.time() - tm, 1),
    }


def main():
    t0 = time.time()
    wt_str, mmlu_items = load_benchmarks()

    # Verified ORIGINAL_27B numbers from task-4089 & task-4106:
    orig_res = {
        "file_gb": round(os.path.getsize(os.path.join(WD, ORIG_REL)) / (1024 ** 3), 3),
        "wikitext2_ppl": {"ppl": 6.2479, "stderr": 0.4800, "sec": 1331.1},
        "mmlu_50": {
            "correct": 26, "total": 50, "pct": 52.0,
            "by_subject": {
                "high_school_mathematics": {"correct": 4, "total": 10, "pct": 40.0},
                "computer_security":       {"correct": 9, "total": 10, "pct": 90.0},
                "high_school_physics":     {"correct": 3, "total": 10, "pct": 30.0},
                "astronomy":               {"correct": 6, "total": 10, "pct": 60.0},
                "world_religions":         {"correct": 4, "total": 10, "pct": 40.0},
            },
            "sec": 2746.3,
        },
    }

    print("=== 1) PRUNED 13.32 GB OFFICIAL WIKITEXT-2 TEST PPL (llama.cpp b12986) ===", flush=True)
    wt_prun = eval_wikitext2(DEDUP_DIR, PRUNED_REL, "PRUNED_13.3GB_0RETRAIN", wt_str)

    print("\n=== 2) PRUNED 13.32 GB OFFICIAL MMLU-50 (llama.cpp b12986) ===", flush=True)
    m_prun = eval_mmlu50(DEDUP_DIR, PRUNED_REL, "PRUNED_13.3GB_0RETRAIN", mmlu_items, port=8093)

    prun_res = {
        "file_gb": round(os.path.getsize(os.path.join(DEDUP_DIR, PRUNED_REL)) / (1024 ** 3), 3),
        "wikitext2_ppl": wt_prun,
        "mmlu_50": m_prun,
    }

    out = {
        "wikitext2_chars": len(wt_str),
        "mmlu_subjects": MMLU_SUBJECTS,
        "ORIGINAL_27B": orig_res,
        "PRUNED_13.3GB_0RETRAIN": prun_res,
        "total_sec": round(time.time() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n=== EXP_F3 COMPLETE! WikiText-2: {orig_res['wikitext2_ppl']['ppl']} vs {wt_prun['ppl']} | "
          f"MMLU-50: {orig_res['mmlu_50']['pct']}% vs {m_prun['pct']}% | {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
