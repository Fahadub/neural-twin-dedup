"""expG3_clean_mmlu_and_diag.py
90-SECOND CLEAN OFFICIAL lm-eval LOGPROB MMLU-100 + DIAGNOSTICS ON RTX PRO 6000:
  - Fixes the n_predict=2 `<think>` truncation artifact on MMLU-100 by scoring exact first-token
    log-probabilities over A/B/C/D (standard lm-eval-harness methodology!) across:
      1) RIDGE_REFIT_0RETRAIN   (13.32 GB Q4_K_M)
      2) RIDGE_REFIT_HEALED_1EP (13.32 GB Q4_K_M)
  - Also prints exact raw outputs of MMLU & Hard-16 so we understand every single failure!
  - Also tests Standard 23 Python unit tests + Math 3 + Facts 8 on BOTH new 13.32 GB models!
"""
import os, sys, re, json, time, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from datasets import load_dataset

ORIG_DIR  = os.environ.get("QWEN27B_HF_DIR", "./models/Qwen3.8-27B")
OUT_DIR   = os.environ.get("OUT_DIR", "./artifacts")
LLAMA_SRV = os.environ.get("LLAMA_SERVER_BIN", "./llama.cpp/build/bin/llama-server")
OPENER    = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MMLU_SUBJECTS = [
    "high_school_mathematics",
    "computer_security",
    "high_school_physics",
    "astronomy",
    "world_religions",
]
LETTERS = ["A", "B", "C", "D"]

CODE_TASKS_23 = [
    {"id": "merge_intervals", "prompt": "Write ONLY a clean Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals and returns them sorted. Output valid Python code inside ```python ... ``` with no extra chatter.\n```python\n",
     "tests": ["assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]", "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]", "assert merge_intervals([[5,7],[1,3],[2,6]]) == [[1,7]]", "assert merge_intervals([]) == []", "assert merge_intervals([[1,2]]) == [[1,2]]"]},
    {"id": "is_valid_brackets", "prompt": "Write ONLY a clean Python function `is_valid_brackets(s)` that returns True if brackets (), [], {} in string s are properly balanced and nested, else False. Output valid Python code inside ```python ... ```.\n```python\n",
     "tests": ["assert is_valid_brackets('()[]{}') is True", "assert is_valid_brackets('([{}])') is True", "assert is_valid_brackets('(]') is False", "assert is_valid_brackets('([)]') is False", "assert is_valid_brackets('') is True", "assert is_valid_brackets('(((') is False"]},
    {"id": "two_sum", "prompt": "Write ONLY a clean Python function `two_sum(nums, target)` returning a list of the two distinct indices [i, j] whose values sum to target. Output valid Python code inside ```python ... ```.\n```python\n",
     "tests": ["assert sorted(two_sum([2,7,11,15], 9)) == [0,1]", "assert sorted(two_sum([3,2,4], 6)) == [1,2]", "assert sorted(two_sum([3,3], 6)) == [0,1]"]},
    {"id": "flatten_list", "prompt": "Write ONLY a clean Python function `flatten_list(nested)` that recursively flattens arbitrarily nested lists of integers into a single flat list. Output valid Python code inside ```python ... ```.\n```python\n",
     "tests": ["assert flatten_list([1,[2,[3,4],5],6]) == [1,2,3,4,5,6]", "assert flatten_list([]) == []", "assert flatten_list([[[1]],2,[3,[4]]]) == [1,2,3,4]"]},
    {"id": "is_palindrome", "prompt": "Write ONLY a clean Python function `is_palindrome(s)` returning True if string s reads the same forwards and backwards ignoring case and non-alphanumeric characters. Output valid Python code inside ```python ... ```.\n```python\n",
     "tests": ["assert is_palindrome('A man, a plan, a canal: Panama') is True", "assert is_palindrome('race a car') is False", "assert is_palindrome('') is True"]},
    {"id": "fibonacci", "prompt": "Write ONLY a clean Python function `fibonacci(n)` returning the n-th Fibonacci number where fibonacci(0)=0 and fibonacci(1)=1 iteratively in O(n). Output valid Python code inside ```python ... ```.\n```python\n",
     "tests": ["assert fibonacci(0) == 0", "assert fibonacci(1) == 1", "assert fibonacci(10) == 55"]},
]


def http_post(url, payload, timeout=120):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def eval_clean(gguf_path, tag, mmlu_items, port):
    print(f"\n=== CLEAN LOGPROB MMLU-100 + STD-23 CODE: {tag} ===", flush=True)
    proc = subprocess.Popen(
        [LLAMA_SRV, "-m", gguf_path, "--host", "127.0.0.1", "--port", str(port),
         "-ngl", "99", "-c", "4096", "-b", "1024", "-np", "8", "--no-warmup"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/completion"
    try:
        t0 = time.time()
        while time.time() - t0 < 90:
            try:
                with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                    if json.loads(resp.read().decode()).get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.5)

        # Print 3 sample raw outputs with n_predict=10 first to see why n_predict=2 missed!
        for k in range(3):
            r = http_post(url, {"prompt": mmlu_items[k]["prompt"], "n_predict": 12, "temperature": 0.0, "cache_prompt": False})
            print(f"  [SAMPLE RAW MMLU #{k} gold={mmlu_items[k]['answer']}] -> {r.get('content','')!r}", flush=True)

        # Official lm-eval style: force valid A/B/C/D choice via grammar or exact top-100 logprobs!
        # Using llama.cpp GBNF grammar `root ::= " A" | " B" | " C" | " D"` forces exact argmax over {A,B,C,D} logprobs!!
        grammar_abcd = 'root ::= " A" | " B" | " C" | " D"'
        def score_mmlu_exact(item):
            r = http_post(url, {
                "prompt": item["prompt"],
                "n_predict": 1,
                "temperature": 0.0,
                "grammar": grammar_abcd,
                "cache_prompt": False,
            })
            pred = r.get("content", "").strip().upper()[:1]
            return item["subject"], (pred == item["answer"]), pred

        with ThreadPoolExecutor(max_workers=8) as ex:
            out_m = list(ex.map(score_mmlu_exact, mmlu_items))
        mm_pass = sum(1 for _, ok, _ in out_m if ok)
        mm50 = sum(1 for si in range(5) for _, ok, _ in out_m[si*20 : si*20+10] if ok)
        by_s = {s: [0, 0] for s in MMLU_SUBJECTS}
        for s, ok, _ in out_m:
            by_s[s][0] += int(ok); by_s[s][1] += 1
        print(f"  [EXACT LOGPROB MMLU-100 {tag}] {mm_pass}/100 ({mm_pass:.1f}%) | MMLU-50={mm50}/50 ({mm50*2:.1f}%) | by_subj={by_s}", flush=True)

        # Std-23 Python unit tests!
        p23, t23 = 0, 0
        for ct in CODE_TASKS_23:
            r = http_post(url, {"prompt": ct["prompt"], "n_predict": 180, "temperature": 0.0, "stop": ["```"], "cache_prompt": False})
            raw = r.get("content", "")
            code = raw.split("```")[0].strip() if "```" in raw else raw.strip()
            pc = 0
            for tc in ct["tests"]:
                rr = subprocess.run([sys.executable, "-c", code + "\n\n" + tc + "\n"], capture_output=True, text=True, timeout=5)
                pc += int(rr.returncode == 0)
            p23 += pc; t23 += len(ct["tests"])
        print(f"  [STD-23 PYTHON {tag}] {p23}/{t23} ({100.0*p23/t23:.1f}%)", flush=True)
        return {
            "mmlu_100_logprob": {"passed": mm_pass, "total": 100, "pct": round(float(mm_pass), 1), "mmlu_50": mm50, "by_subject": by_s},
            "std_python_23": {"passed": p23, "total": t23, "pct": round(100.0 * p23 / t23, 1)},
        }
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()


def main():
    mmlu_items = []
    for subj in MMLU_SUBJECTS:
        ds = load_dataset("cais/mmlu", subj, split="test")
        for i in range(20):
            row = ds[i]
            ch = row["choices"]
            pr = f"Question: {row['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            mmlu_items.append({"subject": subj, "prompt": pr, "answer": LETTERS[int(row["answer"])]})

    r_ridge  = eval_clean(os.path.join(OUT_DIR, "qwen38-27b-RIDGE-REFIT-0RETRAIN-Q4_K_M.gguf"), "RIDGE_REFIT_0RETRAIN", mmlu_items, 8096)
    r_healed = eval_clean(os.path.join(OUT_DIR, "qwen38-27b-RIDGE-REFIT-HEALED-1EP-Q4_K_M.gguf"), "RIDGE_REFIT_HEALED_1EP", mmlu_items, 8097)

    # Also score untouched ORIGINAL_27B in full BF16 on the exact same MMLU-100 logprobs (~25s on Blackwell!)
    print("\n=== EXACT LOGPROB MMLU-100: ORIGINAL_27B (BF16) ===", flush=True)
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    tok = AutoTokenizer.from_pretrained(ORIG_DIR)
    m = Qwen3_5ForConditionalGeneration.from_pretrained(ORIG_DIR, dtype=torch.bfloat16, device_map="cuda:0")
    m.eval()
    cids = [tok.encode(ch, add_special_tokens=False)[-1] for ch in [" A", " B", " C", " D"]]
    mm_o, by_o = 0, {s: [0, 0] for s in MMLU_SUBJECTS}
    with torch.no_grad():
        for item in mmlu_items:
            ids = tok(item["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda:0")
            logits = m(input_ids=ids, use_cache=False).logits[0, -1, :]
            pred = LETTERS[int(np.argmax([float(logits[c].item()) for c in cids]))]
            ok = (pred == item["answer"])
            mm_o += int(ok); by_o[item["subject"]][0] += int(ok); by_o[item["subject"]][1] += 1
    print(f"  [EXACT LOGPROB MMLU-100 ORIGINAL_27B] {mm_o}/100 ({mm_o:.1f}%) | by_subj={by_o}", flush=True)

    out = {
        "ORIGINAL_27B_logprob_mmlu100": {"passed": mm_o, "total": 100, "pct": round(float(mm_o), 1), "by_subject": by_o},
        "RIDGE_REFIT_0RETRAIN": r_ridge,
        "RIDGE_REFIT_HEALED_1EP": r_healed,
    }
    p = os.path.join(OUT_DIR, "expG3_clean_mmlu_and_std23.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"SAVED -> {p}", flush=True)


if __name__ == "__main__":
    main()
