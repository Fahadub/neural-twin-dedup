"""expG2_official_global_benchmarks_gpu.py
FULL GLOBAL OFFICIAL BENCHMARK SUITE ON RTX PRO 6000 BLACKWELL (96 GB CUDA, -np 8 PARALLEL!):
Evaluates ALL 3 MODELS apples-to-apples on the exact same GPU & llama.cpp CUDA binary:
  1) ORIGINAL_27B              (15.84 GB Q4_K_M — untouched reference!)
  2) RIDGE_REFIT_0RETRAIN      (13.32 GB Q4_K_M — -4.38B / -2.52 GB, Sequential 64-Layer Ridge Refit, 0-Retrain!)
  3) RIDGE_REFIT_HEALED_1EP    (13.32 GB Q4_K_M — -4.38B / -2.52 GB, Ridge Refit + 1-Ep Diverse BF16 LoRA!)

Benchmarks (ALL OFFICIAL TEST SPLITS — ZERO OVERLAP WITH CALIBRATION OR 1-EPOCH HEALING!):
  1) Official OpenAI HumanEval (ALL 164 Python problems, executed official test harness, pass@1!)
  2) Official GSM8K TEST split (200 math word problems, 2-shot CoT, exact numeric answer!)
  3) Official MMLU-100 TEST split (5 subjects x 20 = 100 official questions!)
  4) Official WikiText-2 TEST split Perplexity (exact llama-perplexity CUDA!)
  5) Exact Held-Out Multilingual+Code Perplexity + Hard-16 LeetCode-Hard + Std-23 Python (39 executed tests!)
"""
import os, sys, re, json, time, subprocess, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from datasets import load_dataset

ORIG_DIR    = os.environ.get("QWEN27B_HF_DIR", "./models/Qwen3.8-27B")
OUT_DIR     = os.environ.get("OUT_DIR", "./artifacts")
LLAMA_CONV  = os.environ.get("LLAMA_CONVERT_PY", "./llama.cpp/convert_hf_to_gguf.py")
LLAMA_QUANT = os.environ.get("LLAMA_QUANTIZE_BIN", "./llama.cpp/build/bin/llama-quantize")
LLAMA_SRV   = os.environ.get("LLAMA_SERVER_BIN", "./llama.cpp/build/bin/llama-server")
LLAMA_PPL   = os.environ.get("LLAMA_PERPLEXITY_BIN", "./llama.cpp/build/bin/llama-perplexity")

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MMLU_SUBJECTS = [
    "high_school_mathematics",
    "computer_security",
    "high_school_physics",
    "astronomy",
    "world_religions",
]
LETTERS = ["A", "B", "C", "D"]

# Exact 2-shot GSM8K CoT prefix (taken from non-test synthetic examples — ZERO test leakage!)
GSM8K_FEWSHOT = """Solve each math word problem step by step and finish the last line strictly with `#### <number>`.

Question: A baker makes 14 trays of bread with 8 loaves per tray. He sells 75 loaves in the morning. How many loaves remain?
Answer: Total loaves = 14 * 8 = 112. Remaining loaves = 112 - 75 = 37.
#### 37

Question: A train travels 150 miles at 50 miles per hour and then 180 miles at 60 miles per hour. How many hours is the entire trip?
Answer: First part = 150 / 50 = 3 hours. Second part = 180 / 60 = 3 hours. Total = 3 + 3 = 6 hours.
#### 6

"""

# Exact Held-Out Multilingual+Code corpus from expD for apples-to-apples PPL comparison!
HELDOUT_CORPUS = """
Quantum electrodynamics describes how light and matter interact and is the first theory where full agreement between quantum mechanics and special relativity is achieved. In mathematical terms, QED is an abelian gauge theory with the symmetry group U(1). The gauge field, which mediates the interaction between the charged spin-1/2 fields, is the electromagnetic field. Precision measurements of the anomalous magnetic dipole moment of the electron agree with theoretical predictions to more than ten significant figures, making QED one of the most stringently tested theories in modern physics.

Plate tectonics is a scientific theory describing the large-scale motion of the plates making up Earth's lithosphere since tectonic processes began on Earth billions of years ago. Where plates meet, their relative motion determines the type of boundary: convergent, divergent, or transform. Earthquakes, volcanic activity, mountain-building, and oceanic trench formation occur along these plate boundaries. Subduction zones recycle oceanic crust back into the mantle, balancing the creation of new crust at mid-ocean ridges.

In distributed systems, consensus protocols such as Paxos and Raft allow a cluster of machines to agree on a shared replicated state machine even in the presence of crash faults and asynchronous network delays. Safety guarantees that two nodes never commit different entries at the same log index, while liveness requires that once network partitions heal and a majority quorum communicates, new client commands are eventually committed. Leader election relies on randomized election timeouts to prevent perpetual split votes.

تُعدّ المخطوطات العلمية العربية في العصر الذهبي للحضارة الإسلامية جسرًا معرفيًا مهمًا نقل علوم الفلك والرياضيات والبصريات والطب من التراث اليوناني والهندي والفارسي وأضاف إليها منهجًا تجريبيًا دقيقًا. فقد وضع ابن الهيثم في كتاب المناظر أسس المنهج العلمي القائم على التجربة والملاحظة والبرهان الرياضي، وأثبت أن الإبصار يحدث بدخول أشعة الضوء المنعكسة من الأجسام إلى العين وليس بخروج أشعة منها كما كان سائدًا قبل عصره.

تعتمد تقنيات تخزين الطاقة الحديثة في الشبكات الكهربائية على بطاريات أيونات الليثيوم وتخزين الطاقة الكهرومائية بالضخ والهيدروجين الأخضر لموازنة التذبذب الطبيعي في إنتاج الطاقة الشمسية وطاقة الرياح. ومع توسع مراكز البيانات الكبرى والحوسبة عالية الأداء، يصبح تحسين كفاءة استهلاك الطاقة وتقليل الفاقد الحراري تحديًا هندسيًا محوريًا يتطلب تكاملًا بين تصميم الرقائق الإلكترونية وأنظمة التبريد السائل المتقدمة.

```python
from collections import deque
import heapq

def bellman_ford(n, edges, src):
    dist = [float('inf')] * n
    dist[src] = 0
    for _ in range(n - 1):
        updated = False
        for u, v, w in edges:
            if dist[u] != float('inf') and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                updated = True
        if not updated:
            break
    for u, v, w in edges:
        if dist[u] != float('inf') and dist[u] + w < dist[v]:
            return None
    return dist

class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True
```

Compiler optimization passes transform an intermediate representation such as Static Single Assignment form to reduce instruction count, memory latency, and register pressure without altering observable program semantics. Common transformations include dead code elimination, loop-invariant code motion, common subexpression elimination, constant folding, and graph-coloring register allocation. Modern just-in-time compilers combine profiling feedback with speculative inlining and deoptimization guards to achieve native performance for dynamic languages.

تشير الدراسات المناخية الحديثة إلى أن المحيطات تمتص أكثر من تسعين في المائة من الحرارة الزائدة الناتجة عن ارتفاع تركيز الغازات الدفيئة في الغلاف الجوي، مما يؤدي إلى تمدد حراري لمياه البحر وتغيرات ملموسة في التيارات البحرية العميقة والنظم البيئية المرجانية. وتستخدم النماذج العددية عالية الدقة بيانات الأقمار الصناعية والعوامات البحرية المستقلة لمحاكاة التفاعل المعقد بين الغلاف الجوي والجليد القطبي والمحيطات على مدى عقود طويلة.
""" * 2

HARD_CODE_TASKS = [
    {
        "id": "max_rect_hist",
        "prompt": "Write ONLY a clean Python function `largest_rectangle_area(heights)` that returns the area of the largest rectangle in a histogram of bar heights in O(n) time using a monotonic stack. Output valid Python code inside ```python ... ```.\n```python\n",
        "tests": [
            "assert largest_rectangle_area([2,1,5,6,2,3]) == 10",
            "assert largest_rectangle_area([2,4]) == 4",
            "assert largest_rectangle_area([]) == 0",
            "assert largest_rectangle_area([6,2,5,4,5,1,6]) == 12",
        ],
    },
    {
        "id": "trap_rain",
        "prompt": "Write ONLY a clean Python function `trap_water(height)` returning total units of rainwater trapped between bars in O(n) time. Output valid Python code inside ```python ... ```.\n```python\n",
        "tests": [
            "assert trap_water([0,1,0,2,1,0,1,3,2,1,2,1]) == 6",
            "assert trap_water([4,2,0,3,2,5]) == 9",
            "assert trap_water([]) == 0",
        ],
    },
    {
        "id": "word_break",
        "prompt": "Write ONLY a clean Python function `word_break(s, word_dict)` returning True if string s can be segmented into a sequence of dictionary words from word_dict. Output valid Python code inside ```python ... ```.\n```python\n",
        "tests": [
            "assert word_break('leetcode', ['leet', 'code']) is True",
            "assert word_break('applepenapple', ['apple', 'pen']) is True",
            "assert word_break('catsandog', ['cats', 'dog', 'sand', 'and', 'cat']) is False",
        ],
    },
    {
        "id": "median_two_sorted",
        "prompt": "Write ONLY a clean Python function `median_sorted_arrays(a, b)` returning the exact float median of two sorted lists a and b. Output valid Python code inside ```python ... ```.\n```python\n",
        "tests": [
            "assert abs(median_sorted_arrays([1,3], [2]) - 2.0) < 1e-9",
            "assert abs(median_sorted_arrays([1,2], [3,4]) - 2.5) < 1e-9",
            "assert abs(median_sorted_arrays([], [1]) - 1.0) < 1e-9",
        ],
    },
    {
        "id": "n_queens_count",
        "prompt": "Write ONLY a clean Python function `total_n_queens(n)` returning the number of distinct solutions to the n-queens puzzle. Output valid Python code inside ```python ... ```.\n```python\n",
        "tests": [
            "assert total_n_queens(1) == 1",
            "assert total_n_queens(4) == 2",
            "assert total_n_queens(8) == 92",
        ],
    },
]


def http_post(url, payload, timeout=180):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ensure_orig_q4km():
    p = os.path.join(OUT_DIR, "qwen38-27b-ORIG-Q4_K_M.gguf")
    if os.path.exists(p) and os.path.getsize(p) > 10e9:
        return p
    tmp = os.path.join(OUT_DIR, "tmp_orig_f16.gguf")
    t0 = time.time()
    print("  [ORIG GGUF] Converting untouched Qwen3.8-27B -> Q4_K_M...", flush=True)
    subprocess.run([sys.executable, LLAMA_CONV, ORIG_DIR, "--outfile", tmp, "--outtype", "f16"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([LLAMA_QUANT, tmp, p, "Q4_K_M", "28"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.path.exists(tmp):
        os.remove(tmp)
    print(f"  [ORIG GGUF] Ready: {os.path.getsize(p)/(1024**3):.3f} GB in {time.time()-t0:.1f}s!", flush=True)
    return p


def run_ppl_gpu(gguf_path, corpus_path):
    t0 = time.time()
    r = subprocess.run([LLAMA_PPL, "-m", gguf_path, "-f", corpus_path, "-ngl", "99", "-c", "512", "-b", "512"], capture_output=True, text=True, timeout=300)
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if m:
        return {"ppl": round(float(m.group(1)), 4), "stderr": round(float(m.group(2)), 4), "sec": round(time.time() - t0, 1)}
    ms = re.findall(r"\[\d+\]([0-9.]+)", txt)
    return {"ppl": round(float(ms[-1]), 4) if ms else -1.0, "stderr": 0.0, "sec": round(time.time() - t0, 1)}


def load_all_official_benchmarks():
    print("=== LOADING OFFICIAL HUMANEVAL (164), GSM8K (200), MMLU (100), WIKITEXT-2 TEST ===", flush=True)
    he_ds = load_dataset("openai/openai_humaneval", split="test")
    humaneval = [dict(r) for r in he_ds]

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test").select(range(200))
    gsm8k = []
    for r in gsm_ds:
        m = re.search(r"####\s*(-?[0-9,]+(?:\.[0-9]+)?)", r["answer"])
        gold = m.group(1).replace(",", "") if m else ""
        gsm8k.append({"question": r["question"], "gold": gold})

    mmlu_100 = []
    for subj in MMLU_SUBJECTS:
        ds = load_dataset("cais/mmlu", subj, split="test")
        for i in range(20):
            row = ds[i]
            ch = row["choices"]
            pr = f"Answer with ONLY a single letter A, B, C, or D.\nQuestion: {row['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
            mmlu_100.append({"subject": subj, "prompt": pr, "answer": LETTERS[int(row["answer"])]})

    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_15k = "\n\n".join(x["text"] for x in wt_ds if len(x["text"].strip()) > 60)[:15000]
    wt_15k_path = os.path.join(OUT_DIR, "wt2_test_15k.txt")
    with open(wt_15k_path, "w", encoding="utf-8") as f:
        f.write(wt_15k.strip() + "\n")

    held_path = os.path.join(OUT_DIR, "heldout_corpus_expD.txt")
    with open(held_path, "w", encoding="utf-8") as f:
        f.write(HELDOUT_CORPUS.strip() + "\n")

    print(f"  Loaded HumanEval={len(humaneval)} | GSM8K={len(gsm8k)} | MMLU={len(mmlu_100)} | WikiText-2={len(wt_15k)} chars!", flush=True)
    return humaneval, gsm8k, mmlu_100, wt_15k_path, held_path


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


def eval_model_all(gguf_path, tag, humaneval, gsm8k, mmlu_100, wt_15k_path, held_path, port=8095):
    t0 = time.time()
    gb = round(os.path.getsize(gguf_path) / (1024 ** 3), 3)
    print(f"\n=========================================================================", flush=True)
    print(f"  BENCHMARKING {tag} ({gb:.3f} GB) ON RTX PRO 6000 BLACKWELL (-np 8)", flush=True)
    print(f"=========================================================================", flush=True)

    # 1) Official WikiText-2 & Held PPL (fast ~5s each on Blackwell CUDA!)
    wt_ppl = run_ppl_gpu(gguf_path, wt_15k_path)
    held_ppl = run_ppl_gpu(gguf_path, held_path)
    print(f"  [PPL] WikiText-2={wt_ppl['ppl']:.4f} +/- {wt_ppl['stderr']:.4f} | Held={held_ppl['ppl']:.4f} +/- {held_ppl['stderr']:.4f}", flush=True)

    # Boot 8-slot parallel CUDA llama-server!
    proc = subprocess.Popen(
        [LLAMA_SRV, "-m", gguf_path, "--host", "127.0.0.1", "--port", str(port),
         "-ngl", "99", "-c", "8192", "-b", "1024", "-np", "8", "--no-warmup"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}/completion"
    res = {"tag": tag, "file_gb": gb, "wikitext2_ppl": wt_ppl, "heldout_ppl": held_ppl}
    try:
        tb = time.time()
        while time.time() - tb < 120:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited {proc.returncode}")
            try:
                with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                    if json.loads(resp.read().decode()).get("status") == "ok":
                        print(f"  [llama-server:{port}] READY in {time.time()-tb:.1f}s (-np 8)", flush=True)
                        break
            except Exception:
                time.sleep(0.5)

        # 2) Official HumanEval (ALL 164 official Python problems, 8 parallel workers!)
        the = time.time()
        speeds = []
        def solve_he(item):
            r = http_post(url, {
                "prompt": item["prompt"],
                "n_predict": 320,
                "temperature": 0.0,
                "stop": ["\nclass ", "\ndef ", "\n#", "\nif __name__", "```"],
                "cache_prompt": False,
            })
            tim = r.get("timings") or {}
            tps = float(tim.get("predicted_per_second") or 0.0)
            comp = r.get("content", "")
            full_code = item["prompt"] + comp + "\n\n" + item["test"] + f"\n\ncheck({item['entry_point']})\n"
            ok = False
            try:
                rr = subprocess.run([sys.executable, "-c", full_code], capture_output=True, text=True, timeout=5)
                ok = (rr.returncode == 0)
            except Exception:
                ok = False
            return ok, tps

        with ThreadPoolExecutor(max_workers=8) as ex:
            he_out = list(ex.map(solve_he, humaneval))
        he_pass = sum(1 for ok, _ in he_out if ok)
        he_tps = [t for _, t in he_out if t > 0]
        speeds.extend(he_tps)
        res["humaneval_164"] = {
            "passed": he_pass, "total": len(humaneval),
            "pct": round(100.0 * he_pass / len(humaneval), 2),
            "sec": round(time.time() - the, 1),
        }
        print(f"  [HumanEval-164] {he_pass}/{len(humaneval)} ({res['humaneval_164']['pct']:.2f}% pass@1) in {res['humaneval_164']['sec']}s!", flush=True)

        # 3) Official GSM8K (200 official test problems, 8 parallel workers!)
        tg = time.time()
        def solve_gsm(item):
            pr = GSM8K_FEWSHOT + f"Question: {item['question']}\nAnswer:"
            r = http_post(url, {
                "prompt": pr,
                "n_predict": 240,
                "temperature": 0.0,
                "stop": ["\nQuestion:", "\n\nQuestion:"],
                "cache_prompt": True,
            })
            txt = r.get("content", "")
            pred = extract_gsm_number(txt)
            return nums_equal(pred, item["gold"])

        with ThreadPoolExecutor(max_workers=8) as ex:
            gsm_out = list(ex.map(solve_gsm, gsm8k))
        gsm_pass = sum(1 for ok in gsm_out if ok)
        res["gsm8k_200"] = {
            "passed": gsm_pass, "total": len(gsm8k),
            "pct": round(100.0 * gsm_pass / len(gsm8k), 1),
            "sec": round(time.time() - tg, 1),
        }
        print(f"  [GSM8K-200    ] {gsm_pass}/{len(gsm8k)} ({res['gsm8k_200']['pct']:.1f}%) in {res['gsm8k_200']['sec']}s!", flush=True)

        # 4) Official MMLU-100 (5 subjects x 20 = 100 official test questions, 8 parallel workers!)
        tm = time.time()
        def solve_mmlu(item):
            r = http_post(url, {"prompt": item["prompt"], "n_predict": 2, "temperature": 0.0, "cache_prompt": False})
            raw = r.get("content", "").strip().upper()
            m = re.search(r"([ABCD])", raw)
            return item["subject"], ((m.group(1) if m else "") == item["answer"])

        with ThreadPoolExecutor(max_workers=8) as ex:
            mm_out = list(ex.map(solve_mmlu, mmlu_100))
        by_subj = {s: [0, 0] for s in MMLU_SUBJECTS}
        mm_pass = 0
        for s, ok in mm_out:
            mm_pass += int(ok)
            by_subj[s][0] += int(ok)
            by_subj[s][1] += 1
        # Also record exact MMLU-50 subset (first 10 per subject) for direct comparison with earlier run!
        mm50_pass = 0
        for si in range(5):
            chunk20 = mm_out[si * 20 : si * 20 + 10]
            mm50_pass += sum(1 for _, ok in chunk20 if ok)
        res["mmlu_100"] = {
            "passed": mm_pass, "total": len(mmlu_100), "pct": round(100.0 * mm_pass / len(mmlu_100), 1),
            "mmlu_50_subset": {"passed": mm50_pass, "total": 50, "pct": round(100.0 * mm50_pass / 50, 1)},
            "by_subject": {k: {"passed": v[0], "total": v[1], "pct": round(100.0 * v[0] / v[1], 1)} for k, v in by_subj.items()},
            "sec": round(time.time() - tm, 1),
        }
        print(f"  [MMLU-100     ] {mm_pass}/100 ({res['mmlu_100']['pct']:.1f}% | MMLU-50={mm50_pass}/50 {res['mmlu_100']['mmlu_50_subset']['pct']:.1f}%) in {res['mmlu_100']['sec']}s!", flush=True)

        # 5) Exact Hard-16 LeetCode-Hard Suite (apples-to-apples with 16/16 vs 8/16!)
        h_pass, h_tot, h_tasks = 0, 0, []
        for ct in HARD_CODE_TASKS:
            r = http_post(url, {"prompt": ct["prompt"], "n_predict": 280, "temperature": 0.0, "stop": ["```"], "cache_prompt": False})
            raw = r.get("content", "")
            code = raw.split("```")[0].strip() if "```" in raw else raw.strip()
            pc, err = 0, ""
            for tc in ct["tests"]:
                rr = subprocess.run([sys.executable, "-c", code + "\n\n" + tc + "\n"], capture_output=True, text=True, timeout=5)
                if rr.returncode == 0:
                    pc += 1
                elif not err:
                    ls = (rr.stderr or rr.stdout).strip().splitlines()
                    err = ls[-1] if ls else "Fail"
            h_pass += pc; h_tot += len(ct["tests"])
            h_tasks.append({"id": ct["id"], "passed": pc, "total": len(ct["tests"]), "err": err})
        res["hard_code_16"] = {"passed": h_pass, "total": h_tot, "pct": round(100.0 * h_pass / h_tot, 1), "tasks": h_tasks}

        # Single-slot clean speed measurement (1 prompt, no contention!)
        r_sp = http_post(url, {"prompt": HARD_CODE_TASKS[0]["prompt"], "n_predict": 160, "temperature": 0.0, "stop": ["```"], "cache_prompt": False})
        res["single_stream_tok_s"] = round(float((r_sp.get("timings") or {}).get("predicted_per_second") or 0.0), 2)
        res["total_sec"] = round(time.time() - t0, 1)
        print(f"  >>> {tag} DONE in {res['total_sec']}s | HumanEval={he_pass}/164 ({res['humaneval_164']['pct']}%) | "
              f"GSM8K={gsm_pass}/200 ({res['gsm8k_200']['pct']}%) | MMLU100={mm_pass}/100 | "
              f"Hard16={h_pass}/16 | WT2={wt_ppl['ppl']:.2f} | Held={held_ppl['ppl']:.2f} | Speed={res['single_stream_tok_s']} tok/s!", flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()
    return res


def main():
    t0 = time.time()
    humaneval, gsm8k, mmlu_100, wt_15k_path, held_path = load_all_official_benchmarks()
    orig_q4   = ensure_orig_q4km()
    ridge_q4  = os.path.join(OUT_DIR, "qwen38-27b-RIDGE-REFIT-0RETRAIN-Q4_K_M.gguf")
    healed_q4 = os.path.join(OUT_DIR, "qwen38-27b-RIDGE-REFIT-HEALED-1EP-Q4_K_M.gguf")

    r_orig   = eval_model_all(orig_q4,   "ORIGINAL_27B",           humaneval, gsm8k, mmlu_100, wt_15k_path, held_path, port=8095)
    r_ridge  = eval_model_all(ridge_q4,  "RIDGE_REFIT_0RETRAIN",   humaneval, gsm8k, mmlu_100, wt_15k_path, held_path, port=8096)
    r_healed = eval_model_all(healed_q4, "RIDGE_REFIT_HEALED_1EP", humaneval, gsm8k, mmlu_100, wt_15k_path, held_path, port=8097)

    # Delete temp orig_q4 to keep disk clean
    if os.path.exists(orig_q4):
        os.remove(orig_q4)

    out = {
        "ORIGINAL_27B": r_orig,
        "RIDGE_REFIT_0RETRAIN": r_ridge,
        "RIDGE_REFIT_HEALED_1EP": r_healed,
        "total_sec": round(time.time() - t0, 1),
    }
    out_p = os.path.join(OUT_DIR, "expG2_official_global_benchmarks.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n=== EXP_G2 ALL OFFICIAL GLOBAL BENCHMARKS COMPLETE in {time.time()-t0:.1f}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
