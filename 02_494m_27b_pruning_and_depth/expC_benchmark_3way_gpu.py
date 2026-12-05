"""expC_benchmark_3way_gpu.py
EXACT 3-WAY LIVE CUDA BENCHMARK (ORIGINAL 27B vs PRUNED-BEFORE-HEAL 22.7B vs PRUNED+HEALING-LoRA 22.7B):
  - Exact same 5-Pillar benchmark from Stage 5 (11 executed Python unit tests, 3 Math, 2 Arabic, 8 Bilingual Facts, 3 Next-Token Top-1 + Speed)
  - PLUS 12 brand-new HELD-OUT Python unit tests (23 total executable Python unit tests, 100% DISJOINT from Healing LoRA data!)
  - Renders publication-grade dark-theme charts:
      fig06_27b_64layer_patchscopes.png
      fig07_27b_big_prune_healing_lora.png
"""
import os, sys, re, json, time, subprocess, urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORIG_DIR    = os.environ.get("QWEN27B_HF_DIR", "./models/Qwen3.8-27B")
OUT_DIR     = os.environ.get("OUT_DIR", "./artifacts")
LLAMA_CONV  = os.environ.get("LLAMA_CONVERT_PY", "./llama.cpp/convert_hf_to_gguf.py")
LLAMA_QUANT = os.environ.get("LLAMA_QUANTIZE_BIN", "./llama.cpp/build/bin/llama-quantize")
LLAMA_SRV   = os.environ.get("LLAMA_SERVER_BIN", "./llama.cpp/build/bin/llama-server")

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 130,
    "savefig.dpi": 180,
})


def http_json(url, payload=None, timeout=180):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"} if data else {},
        method="POST" if data else "GET",
    )
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server(port, proc, timeout_s=180):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, f"exited code {proc.returncode}"
        try:
            if http_json(f"http://127.0.0.1:{port}/health", timeout=3).get("status") == "ok":
                print(f"  [llama-server:{port}] READY in {time.time()-t0:.1f}s!", flush=True)
                return True, ""
        except Exception:
            pass
        time.sleep(0.8)
    return False, "timeout"


def stop_server(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill(); proc.wait(timeout=5)


def ensure_orig_q4km():
    orig_q4 = "/dev/shm/qwen38-27b-ORIG-Q4_K_M.gguf"
    if os.path.exists(orig_q4) and os.path.getsize(orig_q4) > 10e9:
        return orig_q4
    t0 = time.time()
    tmp_f16 = "/dev/shm/orig_f16.gguf"
    print("  [ORIG GGUF] Converting untouched Qwen3.8-27B -> F16 -> Q4_K_M in /dev/shm...", flush=True)
    r1 = subprocess.run([sys.executable, LLAMA_CONV, ORIG_DIR, "--outfile", tmp_f16, "--outtype", "f16"], capture_output=True, text=True)
    if r1.returncode != 0:
        raise RuntimeError(f"orig convert failed: {r1.stderr[-1000:]}")
    r2 = subprocess.run([LLAMA_QUANT, tmp_f16, orig_q4, "Q4_K_M", "32"], capture_output=True, text=True)
    if os.path.exists(tmp_f16):
        os.remove(tmp_f16)
    if r2.returncode != 0:
        raise RuntimeError(f"orig quant failed: {r2.stderr[-1000:]}")
    print(f"  [ORIG GGUF] Ready: {os.path.getsize(orig_q4)/(1024**3):.3f} GB in {time.time()-t0:.1f}s!", flush=True)
    return orig_q4


# EXACT ORIGINAL 11-TEST CODING BENCHMARK (100% HELD-OUT FROM HEALING LoRA!)
CODE_TASKS_ORIG = [
    {
        "id": "merge_intervals",
        "prompt": "Write ONLY a clean Python function `merge_intervals(intervals)` that merges overlapping [start, end] intervals and returns them sorted. Output valid Python code inside ```python ... ``` with no extra chatter.\n```python\n",
        "tests": [
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]",
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]",
            "assert merge_intervals([[5,7],[1,3],[2,6]]) == [[1,7]]",
            "assert merge_intervals([]) == []",
            "assert merge_intervals([[1,2]]) == [[1,2]]",
        ],
    },
    {
        "id": "is_valid_brackets",
        "prompt": "Write ONLY a clean Python function `is_valid_brackets(s)` that returns True if brackets (), [], {} in string s are properly balanced and nested, else False. Output valid Python code inside ```python ... ```.\n```python\n",
        "tests": [
            "assert is_valid_brackets('()[]{}') is True",
            "assert is_valid_brackets('([{}])') is True",
            "assert is_valid_brackets('(]') is False",
            "assert is_valid_brackets('([)]') is False",
            "assert is_valid_brackets('') is True",
            "assert is_valid_brackets('(((') is False",
        ],
    },
]

# EXTRA 12 HELD-OUT PYTHON UNIT TESTS (100% DISJOINT FROM HEALING LoRA!)
CODE_TASKS_EXTRA = [
    {
        "id": "two_sum",
        "prompt": "Write ONLY a clean Python function `two_sum(nums, target)` returning a list of the two distinct indices [i, j] whose values sum to target. Output valid Python code inside ```python ... ```.\n```python\n",
        "tests": [
            "assert sorted(two_sum([2,7,11,15], 9)) == [0,1]",
            "assert sorted(two_sum([3,2,4], 6)) == [1,2]",
            "assert sorted(two_sum([3,3], 6)) == [0,1]",
        ],
    },
    {
        "id": "flatten_list",
        "prompt": "Write ONLY a clean Python function `flatten_list(nested)` that recursively flattens arbitrarily nested lists of integers into a single flat list. Output valid Python code inside ```python ... ```.\n```python\n",
        "tests": [
            "assert flatten_list([1,[2,[3,4],5],6]) == [1,2,3,4,5,6]",
            "assert flatten_list([]) == []",
            "assert flatten_list([[[1]],2,[3,[4]]]) == [1,2,3,4]",
        ],
    },
    {
        "id": "is_palindrome",
        "prompt": "Write ONLY a clean Python function `is_palindrome(s)` returning True if string s reads the same forwards and backwards ignoring case and non-alphanumeric characters. Output valid Python code inside ```python ... ```.\n```python\n",
        "tests": [
            "assert is_palindrome('A man, a plan, a canal: Panama') is True",
            "assert is_palindrome('race a car') is False",
            "assert is_palindrome('') is True",
        ],
    },
    {
        "id": "fibonacci",
        "prompt": "Write ONLY a clean Python function `fibonacci(n)` returning the n-th Fibonacci number where fibonacci(0)=0 and fibonacci(1)=1 iteratively in O(n). Output valid Python code inside ```python ... ```.\n```python\n",
        "tests": [
            "assert fibonacci(0) == 0",
            "assert fibonacci(1) == 1",
            "assert fibonacci(10) == 55",
        ],
    },
]

MATH_LOGIC_TASKS = [
    {"id": "arith", "prompt": "Compute 17 * 24 + 85 - 19 concisely in 2 lines and end with `ANSWER: <number>`.\nSolution: 17 * 24 =", "expected": "474"},
    {"id": "speed", "prompt": "A car drives 180 km at 60 km/h and then 120 km at 40 km/h. Total hours? End with `ANSWER: <number>`.\nSolution: First leg = 180 / 60 =", "expected": "6"},
    {"id": "logic", "prompt": "If x + y = 25 and x - y = 7, what is x? End with `ANSWER: <number>`.\nSolution: Adding the equations gives 2x =", "expected": "16"},
]

ARABIC_TASKS = [
    {"id": "ar_science", "prompt": "اشرح بإيجاز ودقة علمية في جملتين ما هي الجاذبية وكيف تؤثر على حركة الكواكب حول الشمس.\nالشرح: الجاذبية هي"},
    {"id": "ar_tech",    "prompt": "اشرح بإيجاز في جملتين الفرق بين الذاكرة العشوائية RAM والقرص الصلب SSD في الحاسوب.\nالشرح: الفرق الرئيسي هو أن"},
]

FACT_TASKS = [
    ("The capital of France is", "Paris"),
    ("The capital of Japan is", "Tokyo"),
    ("The chemical symbol for gold is", "Au"),
    ("The planet closest to the Sun is", "Mercury"),
    ("عاصمة المملكة العربية السعودية هي مدينة", "الرياض"),
    ("عاصمة مصر هي مدينة", "القاهرة"),
    ("أكبر كوكب في المجموعة الشمسية هو كوكب", "المشتري"),
    ("الرمز الكيميائي للماء هو", "H2O"),
]

PPL_PASSAGES = [
    ("EN_Sci", "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen inside plant chloroplasts."),
    ("AR_MSA", "يُعدّ الماء العنصر الأساسي لاستمرار الحياة على كوكب الأرض ويلعب دورًا محوريًا في تنظيم المناخ."),
    ("Python", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n"),
]


def extract_python_code(raw_out):
    return raw_out.split("```")[0].strip() if "```" in raw_out else raw_out.strip()


def run_python_unit_tests(code, tests):
    passed, err_msg = 0, ""
    for tc in tests:
        script = code + "\n\n" + tc + "\n"
        try:
            r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=5)
            if r.returncode == 0:
                passed += 1
            elif not err_msg:
                lines = (r.stderr or r.stdout).strip().splitlines()
                err_msg = lines[-1] if lines else "AssertionError"
        except Exception as e:
            if not err_msg:
                err_msg = str(e)
    return passed, len(tests), err_msg


def benchmark_gguf_gpu(gguf_path, tag, port=8099):
    print(f"\n=== LIVE CUDA BENCHMARK: {tag} ({os.path.getsize(gguf_path)/(1024**3):.3f} GB) ===", flush=True)
    log_p = os.path.join(OUT_DIR, f"bench_{tag}.log")
    log_f = open(log_p, "w", encoding="utf-8")
    t_boot = time.time()
    proc = subprocess.Popen(
        [LLAMA_SRV, "-m", gguf_path, "--host", "127.0.0.1", "--port", str(port),
         "-ngl", "99", "-c", "1024", "-b", "512", "-np", "1", "--no-warmup"],
        stdout=log_f, stderr=subprocess.STDOUT,
    )
    res = {"tag": tag, "file_gb": round(os.path.getsize(gguf_path) / (1024 ** 3), 3)}
    try:
        ok, err = wait_server(port, proc)
        if not ok:
            raise RuntimeError(f"Server failed for {tag}: {err}")
        res["boot_sec"] = round(time.time() - t_boot, 2)

        def comp(prompt, n_pred=140, stop=None, n_probs=0):
            payload = {"prompt": prompt, "n_predict": n_pred, "temperature": 0.0, "cache_prompt": False}
            if stop:
                payload["stop"] = stop
            if n_probs > 0:
                payload["n_probs"] = n_probs
            r = http_json(f"http://127.0.0.1:{port}/completion", payload, timeout=180)
            tim = r.get("timings") or {}
            return r, float(tim.get("predicted_per_second") or 0.0), float(tim.get("prompt_per_second") or 0.0)

        speeds_tok, speeds_pr = [], []

        # 1A) ORIGINAL 11 PYTHON UNIT TESTS
        def run_code_suite(tasks, label):
            items, p_sum, t_sum = [], 0, 0
            for ct in tasks:
                r, tps, pps = comp(ct["prompt"], n_pred=180, stop=["```"])
                if tps > 0: speeds_tok.append(tps)
                if pps > 0: speeds_pr.append(pps)
                code = extract_python_code(r.get("content", ""))
                pc, nc, cerr = run_python_unit_tests(code, ct["tests"])
                p_sum += pc; t_sum += nc
                items.append({"id": ct["id"], "passed": pc, "total": nc, "tps": round(tps, 2), "err": cerr, "code": code})
                print(f"  [{label} {ct['id']:18s}] {pc}/{nc} PASSED | {tps:.1f} tok/s | err='{cerr}'", flush=True)
            return {"passed": p_sum, "total": t_sum, "pct": round(100.0 * p_sum / t_sum, 1), "tasks": items}

        res["coding_orig11"] = run_code_suite(CODE_TASKS_ORIG, "CODE11")
        res["coding_extra12"] = run_code_suite(CODE_TASKS_EXTRA, "CODE12")
        all_p = res["coding_orig11"]["passed"] + res["coding_extra12"]["passed"]
        all_t = res["coding_orig11"]["total"] + res["coding_extra12"]["total"]
        res["coding_all23"] = {"passed": all_p, "total": all_t, "pct": round(100.0 * all_p / all_t, 1)}

        # 2) MATH & LOGIC
        m_items, m_hits = [], 0
        for mt in MATH_LOGIC_TASKS:
            r, tps, _ = comp(mt["prompt"], n_pred=65, stop=["\n\n\n"])
            if tps > 0: speeds_tok.append(tps)
            out = r.get("content", "")
            m_ans = re.search(r"ANSWER\s*:\s*([0-9]+)", out, re.IGNORECASE)
            first_para = out.strip().split("\n\n")[0]
            got = m_ans.group(1) if m_ans else first_para.strip()[:50]
            ok_m = (m_ans is not None and m_ans.group(1) == mt["expected"]) or bool(re.search(rf"\b{mt['expected']}\b", first_para))
            m_hits += int(ok_m)
            m_items.append({"id": mt["id"], "expected": mt["expected"], "got": got, "ok": ok_m, "output": out.strip()[:220]})
            print(f"  [MATH {mt['id']:8s}] ok={ok_m} (exp={mt['expected']}, got={got!r})", flush=True)
        res["math_logic"] = {"passed": m_hits, "total": len(MATH_LOGIC_TASKS), "pct": round(100.0 * m_hits / len(MATH_LOGIC_TASKS), 1), "tasks": m_items}

        # 3) ARABIC EXPLANATIONS
        ar_items = []
        for at in ARABIC_TASKS:
            r, tps, _ = comp(at["prompt"], n_pred=60, stop=["<think>", "\n\n\n"])
            if tps > 0: speeds_tok.append(tps)
            txt = r.get("content", "").strip()
            ar_items.append({"id": at["id"], "tps": round(tps, 2), "output": txt})
            print(f"  [ARABIC {at['id']}] '{txt[:90]}'", flush=True)
        res["arabic"] = ar_items

        # 4) 8 BILINGUAL FACTS
        f_items, f_hits = [], 0
        for pr, exp in FACT_TASKS:
            r, tps, _ = comp(pr, n_pred=14, stop=["\n", "."])
            out = r.get("content", "").strip()
            ok_f = exp.lower() in out.lower()
            f_hits += int(ok_f)
            f_items.append({"prompt": pr, "expected": exp, "output": out, "ok": ok_f})
        print(f"  [FACTS 8] {f_hits}/{len(FACT_TASKS)} ({100.0*f_hits/len(FACT_TASKS):.1f}%)", flush=True)
        res["facts"] = {"passed": f_hits, "total": len(FACT_TASKS), "pct": round(100.0 * f_hits / len(FACT_TASKS), 1), "tasks": f_items}

        # 5) NEXT-TOKEN TOP-1 & CONTINUATION
        nt_items = []
        for pid, txt in PPL_PASSAGES:
            r, tps, _ = comp(txt, n_pred=16, n_probs=5)
            out = r.get("content", "")
            probs = r.get("completion_probabilities") or []
            top1_tok = ""
            if probs and isinstance(probs[0], dict):
                top_list = probs[0].get("top_probs") or probs[0].get("probs") or []
                if top_list:
                    top1_tok = top_list[0].get("token") or top_list[0].get("tok_str") or ""
            nt_items.append({"id": pid, "top1_tok": top1_tok, "cont": out})
        res["next_tok"] = nt_items
        res["mean_tok_s"] = round(float(np.mean(speeds_tok)), 2) if speeds_tok else 0.0
        res["mean_prompt_s"] = round(float(np.mean(speeds_pr)), 2) if speeds_pr else 0.0
        print(f"  >>> SUMMARY {tag}: CODE11={res['coding_orig11']['passed']}/11 | CODE23={all_p}/{all_t} | "
              f"MATH={m_hits}/3 | FACTS={f_hits}/8 | SPEED={res['mean_tok_s']:.1f} tok/s | SIZE={res['file_gb']:.3f} GB", flush=True)
    finally:
        stop_server(proc)
        log_f.close()
    return res


def render_figures(bench_data):
    # --- FIG 06: 64-LAYER TUNED LENS + ENTITY PATCHSCOPES DEPTH MAP ---
    tl_path = os.path.join(OUT_DIR, "tuned_lens_entity_ps_64layer.json")
    if os.path.exists(tl_path):
        with open(tl_path, "r", encoding="utf-8") as f:
            tl = json.load(f)
        prompts = tl["tuned_lens_vs_logit_lens"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.4), facecolor="#0d1117")
        for ax in (ax1, ax2):
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="#c9d1d9", labelsize=9.5)
            for sp in ax.spines.values():
                sp.set_color("#30363d")

        # Left panel: Mean KL Divergence to Final L63 across ALL 64 layers (Direct Logit Lens vs Tuned Lens M_l!)
        ls = list(range(64))
        mean_ll_kl = [float(np.mean([p["layers"][l]["ll_kl"] for p in prompts])) for l in ls]
        mean_tl_kl = [float(np.mean([p["layers"][l]["tl_kl"] for p in prompts])) for l in ls]
        ax1.plot(ls, mean_ll_kl, color="#f85149", linewidth=2.4, label="Direct Logit Lens (raw lm_head — blind until ~L56)")
        ax1.plot(ls, mean_tl_kl, color="#3fb950", linewidth=2.6, label="64-Layer Tuned Lens M_l (readable across L0..L62!)")
        ax1.fill_between(ls, mean_tl_kl, mean_ll_kl, color="#3fb950", alpha=0.14)
        ax1.set_xlim(0, 63)
        ax1.set_ylim(0, max(mean_ll_kl) * 1.08)
        ax1.set_xlabel("Layer Index (L0 -> L63)", color="#c9d1d9", fontsize=10.5)
        ax1.set_ylabel("Mean KL Divergence to Final L63 Logits (nats, lower = clearer)", color="#c9d1d9", fontsize=10)
        ax1.set_title("Decoding All 64 Layers of Qwen3.8-27B: KL Error (L0 -> L63)", color="#ffffff", fontsize=12, fontweight="bold", pad=10)
        ax1.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=9, loc="upper right")
        ax1.grid(color="#30363d", alpha=0.45, linestyle="--")

        # Right panel: Earliest Layer Decoding True Answer (Direct Logit Lens vs Tuned Lens Top-1 & Top-5!)
        labels = [p["id"] for p in prompts]
        ll_hits = [p["first_logit_lens_hit"] if p["first_logit_lens_hit"] is not None else 64 for p in prompts]
        tl1_hits = [p["first_tuned_lens_top1_hit"] if p["first_tuned_lens_top1_hit"] is not None else 64 for p in prompts]
        tl5_hits = [p["first_tuned_lens_top5_hit"] if p["first_tuned_lens_top5_hit"] is not None else 64 for p in prompts]
        y = np.arange(len(labels))
        h = 0.26
        b1 = ax2.barh(y + h, ll_hits, height=h, color="#f85149", alpha=0.88, label="Direct Logit Lens Top-1")
        b2 = ax2.barh(y,     tl1_hits, height=h, color="#58a6ff", alpha=0.92, label="Tuned Lens (M_l) Top-1")
        b3 = ax2.barh(y - h, tl5_hits, height=h, color="#3fb950", alpha=0.92, label="Tuned Lens (M_l) Top-5")
        for bars, col in [(b1, "#ff7b72"), (b2, "#79c0ff"), (b3, "#56d364")]:
            for rect in bars:
                val = int(rect.get_width())
                lbl = f"L{val}" if val < 64 else "None"
                ax2.text(val + 0.8, rect.get_y() + rect.get_height()/2, lbl, va="center", color=col, fontsize=8.5, fontweight="bold")
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, color="#e6edf3", fontweight="bold")
        ax2.set_xlim(0, 73)
        ax2.set_xlabel("Earliest Layer Revealing Target Answer (lower = deeper middle-layer sight!)", color="#c9d1d9", fontsize=10)
        ax2.set_title("Earliest Layer Where Qwen3.8-27B Reveals the Answer", color="#ffffff", fontsize=12, fontweight="bold", pad=10)
        ax2.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.8, loc="lower right")
        ax2.grid(axis="x", color="#30363d", alpha=0.45, linestyle="--")

        fig.suptitle("Cracking All 64 Layers (L0 -> L63) of Qwen3.8-27B: 64-Layer Tuned Lens + Entity Patchscopes",
                     color="#ffffff", fontsize=14, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        p6 = os.path.join(OUT_DIR, "fig06_27b_64layer_patchscopes.png")
        fig.savefig(p6, facecolor="#0d1117")
        plt.close(fig)
        print(f"  Saved {p6}", flush=True)

    # --- FIG 07: BIG PRUNE (-2.7 GB / -4.38B PARAMS) + HEALING LoRA RECOVERY ---
    orig = bench_data["ORIGINAL_27B"]
    pre  = bench_data["PRUNED_BEFORE_HEAL"]
    heal = bench_data["PRUNED_HEALED_LORA"]
    saved_gb = round(orig["file_gb"] - heal["file_gb"], 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), facecolor="#0d1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=10)
        for sp in ax.spines.values():
            sp.set_color("#30363d")

    cats = ["Python Code\n(Orig 11 Tests)", "Python Code\n(All 23 Held-Out)", "Math & Logic\n(3 Problems)", "Bilingual Facts\n(8 EN + AR)"]
    v_orig = [orig["coding_orig11"]["pct"], orig["coding_all23"]["pct"], orig["math_logic"]["pct"], orig["facts"]["pct"]]
    v_pre  = [pre["coding_orig11"]["pct"],  pre["coding_all23"]["pct"],  pre["math_logic"]["pct"],  pre["facts"]["pct"]]
    v_heal = [heal["coding_orig11"]["pct"], heal["coding_all23"]["pct"], heal["math_logic"]["pct"], heal["facts"]["pct"]]

    x = np.arange(len(cats))
    w = 0.25
    r1 = ax1.bar(x - w, v_orig, width=w, color="#58a6ff", label=f"Original 27B ({orig['file_gb']:.2f} GB)")
    r2 = ax1.bar(x,     v_pre,  width=w, color="#f85149", label=f"Pruned -4.38B BEFORE Heal ({pre['file_gb']:.2f} GB)")
    r3 = ax1.bar(x + w, v_heal, width=w, color="#3fb950", label=f"Pruned -4.38B + Healing LoRA ({heal['file_gb']:.2f} GB)")
    for bars, col in [(r1, "#79c0ff"), (r2, "#ff7b72"), (r3, "#56d364")]:
        for b in bars:
            h_v = b.get_height()
            ax1.text(b.get_x() + b.get_width()/2, h_v + 1.8, f"{h_v:.0f}%", ha="center", va="bottom", color=col, fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, color="#e6edf3", fontweight="bold", fontsize=9.5)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("Accuracy (%)", color="#c9d1d9", fontsize=10.5)
    ax1.set_title(f"Held-Out Live Benchmark (-{saved_gb:.2f} GB Real Shrink!)", color="#ffffff", fontsize=12, fontweight="bold", pad=10)
    ax1.legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.8, loc="lower right")
    ax1.grid(axis="y", color="#30363d", alpha=0.45, linestyle="--")

    # Right panel: Size (GB) & Speed (tok/s) comparison + LoRA Loss Curve inset
    expb_path = os.path.join(OUT_DIR, "expB_prune_heal_summary.json")
    if os.path.exists(expb_path):
        with open(expb_path) as f:
            eb = json.load(f)
        lh = eb["healing_meta"]["loss_history"]
        steps = [d["step"] for d in lh]
        losses = [d["loss"] for d in lh]
        ax2.plot(steps, losses, color="#3fb950", linewidth=2.4, marker="o", markersize=2.5, label="Healing LoRA Distillation Loss (Disjoint Corpus)")
        ax2.fill_between(steps, losses, min(losses) * 0.9, color="#3fb950", alpha=0.12)
        ax2.set_xlabel("Healing LoRA Optimizer Step", color="#c9d1d9", fontsize=10.5)
        ax2.set_ylabel("Cross-Entropy Distillation Loss", color="#c9d1d9", fontsize=10.5)
        ax2.set_title(f"Lightweight Healing LoRA Recovery ({eb['healing_meta']['train_sec']/60:.1f} min on A40)", color="#ffffff", fontsize=12, fontweight="bold", pad=10)
        summary_txt = (
            f"Size:  {orig['file_gb']:.2f} GB -> {heal['file_gb']:.2f} GB (-{saved_gb:.2f} GB)\n"
            f"Params Eliminated:  -4.38 Billion\n"
            f"Speed: {orig['mean_tok_s']:.1f} -> {heal['mean_tok_s']:.1f} tok/s (A40 GPU)\n"
            f"Orig 11 Code: {pre['coding_orig11']['passed']}/11 -> {heal['coding_orig11']['passed']}/11\n"
            f"All 23 Code:  {pre['coding_all23']['passed']}/23 -> {heal['coding_all23']['passed']}/23"
        )
        ax2.text(0.97, 0.95, summary_txt, transform=ax2.transAxes, ha="right", va="top",
                 color="#e6edf3", fontsize=9.5, family="monospace",
                 bbox=dict(boxstyle="round,pad=0.6", facecolor="#0d1117", edgecolor="#3fb950", linewidth=1.4))
        ax2.grid(color="#30363d", alpha=0.45, linestyle="--")

    fig.suptitle(f"Qwen3.8-27B Heavy Twin-Prune (-{saved_gb:.2f} GB / -4.38B Params) + Lightweight Healing LoRA",
                 color="#ffffff", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    p7 = os.path.join(OUT_DIR, "fig07_27b_big_prune_healing_lora.png")
    fig.savefig(p7, facecolor="#0d1117")
    plt.close(fig)
    print(f"  Saved {p7}", flush=True)


def main():
    t0 = time.time()
    orig_q4   = ensure_orig_q4km()
    pre_q4    = os.path.join(OUT_DIR, "qwen38-27b-PRUNED-BEFORE-HEAL-Q4_K_M.gguf")
    healed_q4 = os.path.join(OUT_DIR, "qwen38-27b-PRUNED-HEALED-Q4_K_M.gguf")

    r_orig = benchmark_gguf_gpu(orig_q4,   "ORIGINAL_27B",       port=8097)
    r_pre  = benchmark_gguf_gpu(pre_q4,    "PRUNED_BEFORE_HEAL", port=8098)
    r_heal = benchmark_gguf_gpu(healed_q4, "PRUNED_HEALED_LORA", port=8099)

    # Compare next-token Top-1 exact agreement against ORIGINAL_27B
    for tag_r in (r_pre, r_heal):
        matches = sum(1 for a, b in zip(r_orig["next_tok"], tag_r["next_tok"]) if a["top1_tok"] == b["top1_tok"])
        tag_r["top1_match_vs_orig"] = {"matches": matches, "total": len(r_orig["next_tok"]), "pct": round(100.0 * matches / len(r_orig["next_tok"]), 1)}

    all_res = {
        "ORIGINAL_27B": r_orig,
        "PRUNED_BEFORE_HEAL": r_pre,
        "PRUNED_HEALED_LORA": r_heal,
        "total_bench_sec": round(time.time() - t0, 1),
    }
    out_j = os.path.join(OUT_DIR, "expC_3way_benchmark_results.json")
    with open(out_j, "w", encoding="utf-8") as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2)
    print(f"\n  Saved full 3-way benchmark -> {out_j}", flush=True)

    render_figures(all_res)

    # Remove temp original GGUF from /dev/shm
    if os.path.exists(orig_q4):
        os.remove(orig_q4)
    print(f"\n=== EXP_C COMPLETE in {time.time()-t0:.1f}s! ===", flush=True)


if __name__ == "__main__":
    main()
