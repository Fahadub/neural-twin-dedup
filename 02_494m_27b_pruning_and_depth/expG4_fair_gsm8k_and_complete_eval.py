"""expG4_fair_gsm8k_and_complete_eval.py
CLOSES ALL REMAINING SCIENTIFIC FOOTNOTES ON RTX 3090 24 GB (CUDA sm_86, -np 4):
  1) 100% FAIR, UN-TRUNCATED Official GSM8K-200 on ALL 3 MODELS (ORIGINAL_27B, RIDGE_REFIT_0RETRAIN,
     RIDGE_REFIT_HEALED_1EP) using the exact same 2-shot CoT prompt with n_predict=768 (preventing
     Original 27B's verbose reasoning from truncating at 240 tokens!).
  2) HumanEval-164 Clean-Fence Diagnostic on RIDGE_REFIT_HEALED_1EP & RIDGE_REFIT_0RETRAIN (checks
     whether markdown ``` fences hitting the stop token on token 1 caused the 59.8% -> 54.3% dip!).
  3) Complete Math-3 + Bilingual Facts-8 on BOTH new 13.32 GB models (exact expC prompts — zero n/a cells!).
"""
import os, sys, re, json, time, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset

OUT_DIR   = os.environ.get("OUT_DIR", "./artifacts")
LLAMA_SRV = os.environ.get("LLAMA_SERVER_BIN", "./llama.cpp/build/bin/llama-server")
ORIG_GGUF = os.environ.get("ORIG_GGUF", "./models/Qwen3.8-27B-Q4_K_M.gguf")
OPENER    = urllib.request.build_opener(urllib.request.ProxyHandler({}))
NP_SLOTS  = int(os.environ.get("NP_SLOTS", "4"))

GSM8K_FEWSHOT = """Solve each math word problem step by step and finish the last line strictly with `#### <number>`.

Question: A baker makes 14 trays of bread with 8 loaves per tray. He sells 75 loaves in the morning. How many loaves remain?
Answer: Total loaves = 14 * 8 = 112. Remaining loaves = 112 - 75 = 37.
#### 37

Question: A train travels 150 miles at 50 miles per hour and then 180 miles at 60 miles per hour. How many hours is the entire trip?
Answer: First part = 150 / 50 = 3 hours. Second part = 180 / 60 = 3 hours. Total = 3 + 3 = 6 hours.
#### 6

"""

MATH_TASKS_3 = [
    ("arith_17x23", "Compute (17 * 23) + 109. Answer with ONLY the final integer.\nAnswer:", "500"),
    ("algebra_3x", "Solve for x: 3*x + 7 = 34. Answer with ONLY the final integer.\nAnswer:", "9"),
    ("logic_syllogism", "If all bloons are zigs and no zigs are bops, can any bloon be a bop? Answer with ONLY Yes or No.\nAnswer:", "no"),
]

FACT_TASKS_8 = [
    ("capital_saudi", "The capital of Saudi Arabia is", ["riyadh"]),
    ("capital_france", "The capital of France is", ["paris"]),
    ("symbol_gold", "The chemical symbol for gold is", ["au"]),
    ("boiling_water", "Water boils at sea level at", ["100", "212"]),
    ("planet_red", "The planet known as the Red Planet is", ["mars"]),
    ("python_creator", "The Python programming language was created by Guido van", ["rossum"]),
    ("ar_saudi", "عاصمة المملكة العربية السعودية هي مدينة", ["الرياض"]),
    ("ar_egypt", "عاصمة جمهورية مصر العربية هي مدينة", ["القاهرة"]),
]


def http_post(url, payload, timeout=240):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_for_file(path, min_bytes=1, wait_curl=False):
    print(f"  [WAIT] Waiting for {path} (min {min_bytes/1e9:.2f} GB)...", flush=True)
    while True:
        ready = os.path.exists(path) and os.path.getsize(path) >= min_bytes and not os.path.exists(path + ".aria2")
        if ready and wait_curl:
            chk = subprocess.run(["pgrep", "-f", "Qwen3.8-27B-UD-Q4_K_M.gguf"], capture_output=True)
            if chk.returncode == 0:
                ready = False
        if ready:
            print(f"  [READY] {path} ({os.path.getsize(path)/(1024**3):.3f} GB)!", flush=True)
            return
        time.sleep(5)


def extract_gsm_number(text):
    m = re.search(r"####\s*(-?[0-9,]+(?:\.[0-9]+)?)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"-?[0-9,]+(?:\.[0-9]+)?", text)
    return nums[-1].replace(",", "") if nums else ""


def nums_equal(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-4
    except Exception:
        return False


def start_server(gguf_path, port):
    ctx = NP_SLOTS * 1536  # 6144 for 4 slots -> fits 16.5 GB Q4_K_M + KV cache cleanly inside 24 GB RTX 3090!
    proc = subprocess.Popen(
        [LLAMA_SRV, "-m", gguf_path, "--host", "127.0.0.1", "--port", str(port),
         "-ngl", "99", "-c", str(ctx), "-b", "512", "-np", str(NP_SLOTS), "--no-warmup"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    t0 = time.time()
    while time.time() - t0 < 150:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited {proc.returncode}")
        try:
            with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                if json.loads(resp.read().decode()).get("status") == "ok":
                    print(f"  [llama-server:{port}] READY in {time.time()-t0:.1f}s (-np {NP_SLOTS}, -c {ctx})", flush=True)
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.kill()
    raise RuntimeError("llama-server timeout")


def eval_gsm8k_fair(url, gsm8k, tag, n_predict=768):
    t0 = time.time()
    def solve(item):
        pr = GSM8K_FEWSHOT + f"Question: {item['question']}\nAnswer:"
        r = http_post(url, {
            "prompt": pr,
            "n_predict": n_predict,
            "temperature": 0.0,
            "stop": ["\nQuestion:", "\n\nQuestion:"],
            "cache_prompt": True,
        })
        txt = r.get("content", "")
        has_hash = ("####" in txt)
        pred = extract_gsm_number(txt)
        return nums_equal(pred, item["gold"]), has_hash, len(txt), txt

    with ThreadPoolExecutor(max_workers=NP_SLOTS) as ex:
        out = list(ex.map(solve, gsm8k))
    passed = sum(1 for ok, _, _, _ in out if ok)
    finished = sum(1 for _, hh, _, _ in out if hh)
    fails = [i for i, (ok, _, _, _) in enumerate(out) if not ok]
    for fi in fails[:2]:
        _, hh, ln, txt = out[fi]
        print(f"    [{tag} GSM fail #{fi} gold={gsm8k[fi]['gold']} has_####={hh} chars={ln}] tail={txt[-120:]!r}", flush=True)
    res = {
        "passed": passed, "total": len(gsm8k),
        "pct": round(100.0 * passed / len(gsm8k), 1),
        "finished_with_hash": finished,
        "n_predict": n_predict,
        "sec": round(time.time() - t0, 1),
    }
    print(f"  [FAIR GSM8K-200 {tag} n_pred={n_predict}] {passed}/200 ({res['pct']}%) | finished_####={finished}/200 | {res['sec']}s!", flush=True)
    return res


def eval_math_and_facts(url, tag):
    mp = 0
    for tid, pr, gold in MATH_TASKS_3:
        r = http_post(url, {"prompt": pr, "n_predict": 24, "temperature": 0.0, "stop": ["\n"], "cache_prompt": False})
        txt = r.get("content", "").strip().lower()
        mp += int(gold in txt)
    fp = 0
    for fid, pr, keys in FACT_TASKS_8:
        r = http_post(url, {"prompt": pr, "n_predict": 24, "temperature": 0.0, "stop": ["\n", "."], "cache_prompt": False})
        txt = r.get("content", "").strip().lower()
        fp += int(any(k in txt for k in keys))
    print(f"  [MATH-3 & FACTS-8 {tag}] Math={mp}/3 | Facts={fp}/8", flush=True)
    return {
        "math_3": {"passed": mp, "total": 3, "pct": round(100.0 * mp / 3, 1)},
        "facts_8": {"passed": fp, "total": 8, "pct": round(100.0 * fp / 8, 1)},
    }


def eval_humaneval_clean_fence(url, humaneval, tag):
    t0 = time.time()
    def solve(item):
        r = http_post(url, {
            "prompt": item["prompt"],
            "n_predict": 360,
            "temperature": 0.0,
            "stop": ["\nclass ", "\ndef ", "\nif __name__"],
            "cache_prompt": False,
        })
        raw = r.get("content", "")
        has_fence = ("```" in raw)
        comp = raw
        if "```" in comp:
            comp = re.sub(r"^\s*```(?:python)?\s*\n?", "", comp)
            comp = comp.split("```")[0]
        if f"def {item['entry_point']}(" in comp:
            full_code = "from typing import *\n" + comp + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
        else:
            full_code = item["prompt"] + comp + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
        ok = False
        try:
            rr = subprocess.run([sys.executable, "-c", full_code], capture_output=True, text=True, timeout=5)
            ok = (rr.returncode == 0)
        except Exception:
            ok = False
        return ok, has_fence

    with ThreadPoolExecutor(max_workers=NP_SLOTS) as ex:
        out = list(ex.map(solve, humaneval))
    passed = sum(1 for ok, _ in out if ok)
    fenced = sum(1 for _, hf in out if hf)
    res = {
        "passed": passed, "total": len(humaneval),
        "pct": round(100.0 * passed / len(humaneval), 2),
        "had_markdown_fence": fenced,
        "sec": round(time.time() - t0, 1),
    }
    print(f"  [CLEAN-FENCE HUMANEVAL-164 {tag}] {passed}/164 ({res['pct']}%) | had_fence={fenced}/164 | {res['sec']}s!", flush=True)
    return res


def save_prog(out, out_p):
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def main():
    t0 = time.time()
    out_p = os.path.join(OUT_DIR, "expG4_fair_gsm8k_and_complete_eval.json")
    # Ensure LLAMA_SERVER_BIN exists before running

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test").select(range(200))
    gsm8k = []
    for r in gsm_ds:
        m = re.search(r"####\s*(-?[0-9,]+(?:\.[0-9]+)?)", r["answer"])
        gsm8k.append({"question": r["question"], "gold": m.group(1).replace(",", "") if m else ""})
    humaneval = [dict(r) for r in load_dataset("openai/openai_humaneval", split="test")]

    ridge_q4  = os.path.join(OUT_DIR, "qwen38-27b-RIDGE-REFIT-0RETRAIN-Q4_K_M.gguf")
    healed_q4 = os.path.join(OUT_DIR, "qwen38-27b-RIDGE-REFIT-HEALED-1EP-Q4_K_M.gguf")
    out = {}

    # 1) ORIGINAL_27B FIRST (already downloading fast from HF!)
    wait_for_file(ORIG_GGUF, min_bytes=15_000_000_000, wait_curl=True)
    proc = start_server(ORIG_GGUF, 8095)
    try:
        u = "http://127.0.0.1:8095/completion"
        out["ORIGINAL_27B"] = {
            "gguf": os.path.basename(ORIG_GGUF),
            "gsm8k_200_fair_768": eval_gsm8k_fair(u, gsm8k, "ORIGINAL_27B", 768),
        }
        save_prog(out, out_p)
    finally:
        proc.terminate(); proc.wait(timeout=10)
        if os.path.exists(ORIG_GGUF):
            os.remove(ORIG_GGUF)
            print("  Cleaned temp ORIG_GGUF!", flush=True)

    # 2) RIDGE_REFIT_0RETRAIN (lands first from copy_direct!)
    wait_for_file(ridge_q4, min_bytes=14_000_000_000)
    proc = start_server(ridge_q4, 8096)
    try:
        u = "http://127.0.0.1:8096/completion"
        out["RIDGE_REFIT_0RETRAIN"] = {
            "gsm8k_200_fair_768": eval_gsm8k_fair(u, gsm8k, "RIDGE_REFIT_0RETRAIN", 768),
            "humaneval_164_clean_fence": eval_humaneval_clean_fence(u, humaneval, "RIDGE_REFIT_0RETRAIN"),
            **eval_math_and_facts(u, "RIDGE_REFIT_0RETRAIN"),
        }
        save_prog(out, out_p)
    finally:
        proc.terminate(); proc.wait(timeout=10)

    # 3) RIDGE_REFIT_HEALED_1EP (lands second from copy_direct!)
    wait_for_file(healed_q4, min_bytes=14_000_000_000)
    print(">>> BOTH_RIDGE_GGUFS_LANDED_SAFE_TO_DESTROY_OLD_INSTANCE <<<", flush=True)
    proc = start_server(healed_q4, 8097)
    try:
        u = "http://127.0.0.1:8097/completion"
        out["RIDGE_REFIT_HEALED_1EP"] = {
            "gsm8k_200_fair_768": eval_gsm8k_fair(u, gsm8k, "RIDGE_REFIT_HEALED_1EP", 768),
            "humaneval_164_clean_fence": eval_humaneval_clean_fence(u, humaneval, "RIDGE_REFIT_HEALED_1EP"),
            **eval_math_and_facts(u, "RIDGE_REFIT_HEALED_1EP"),
        }
        out["total_sec"] = round(time.time() - t0, 1)
        save_prog(out, out_p)
    finally:
        proc.terminate(); proc.wait(timeout=10)

    print(f"\n=== EXP_G4 COMPLETE in {out['total_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
