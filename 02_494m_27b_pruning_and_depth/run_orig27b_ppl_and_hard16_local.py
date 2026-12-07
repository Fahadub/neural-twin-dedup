"""run_orig27b_ppl_and_hard16_local.py
Closes Critique #2 locally ($0!): runs the EXACT SAME expD Held-Out Multilingual+Code Perplexity
AND 16 Hard Algorithmic Unit Tests on the UNTOUCHED ORIGINAL Qwen3.8-27B (15.656 GB Q4_K_M),
using cwd + relative filenames to avoid Windows non-ASCII CLI path issues!
"""
import os, sys, re, json, time, subprocess, urllib.request

WD        = os.environ.get("QWEN27B_DIR", "./models/qwen38_27b")
LLAMA_PPL = os.environ.get("LLAMA_PERPLEXITY_BIN", "llama-perplexity")
LLAMA_SRV = os.environ.get("LLAMA_SERVER_BIN", "llama-server")
ORIG_REL  = "qwen3.8-27b-Q4_K_M.gguf"
CORPUS_REL = "heldout_corpus_expD.txt"
OUT_JSON  = os.path.join(os.environ.get("OUT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")), "expD_orig27b_baseline.json")
OPENER    = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# EXACT SAME corpus string from expD_ppl_and_hard_stress.py!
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


def main():
    t0 = time.time()
    corpus_abs = os.path.join(WD, CORPUS_REL)
    with open(corpus_abs, "w", encoding="utf-8") as f:
        f.write(HELDOUT_CORPUS.strip() + "\n")

    print("=== 1) ORIGINAL 27B HELD-OUT PERPLEXITY (EXACT expD CORPUS!) ===", flush=True)
    tp = time.time()
    r = subprocess.run(
        [LLAMA_PPL, "-m", ORIG_REL, "-f", CORPUS_REL, "-c", "512", "-b", "256", "-t", "6", "--no-repack"],
        cwd=WD, capture_output=True, text=True, errors="replace", timeout=1800,
    )
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)", txt)
    if m:
        ppl, err = float(m.group(1)), float(m.group(2))
    else:
        ms = re.findall(r"\[\d+\]([0-9.]+)", txt)
        ppl = float(ms[-1]) if ms else -1.0
        err = 0.0
    print(f"  [ORIG_27B PPL] PPL = {ppl:.4f} +/- {err:.4f} ({time.time()-tp:.1f}s)", flush=True)
    if ppl < 0:
        print("  [PPL DEBUG TAIL]", txt[-800:], flush=True)

    print("\n=== 2) ORIGINAL 27B ON 16 HARD ALGORITHMIC UNIT TESTS ===", flush=True)
    port = 8094
    proc = subprocess.Popen(
        [LLAMA_SRV, "-m", ORIG_REL, "--host", "127.0.0.1", "--port", str(port),
         "-c", "1024", "-b", "256", "-ub", "256", "-t", "6", "-np", "1",
         "--no-repack", "--no-cache-idle-slots", "--no-warmup", "-fit", "off"],
        cwd=WD, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    passed_tot, tests_tot = 0, 0
    details = []
    try:
        tb = time.time()
        while time.time() - tb < 240:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited {proc.returncode}")
            try:
                with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                    if json.loads(resp.read().decode()).get("status") == "ok":
                        print(f"  [llama-server:{port}] READY in {time.time()-tb:.1f}s", flush=True)
                        break
            except Exception:
                time.sleep(1.0)

        for ct in HARD_CODE_TASKS:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=json.dumps({"prompt": ct["prompt"], "n_predict": 260, "temperature": 0.0, "stop": ["```"], "cache_prompt": False}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with OPENER.open(req, timeout=420) as resp:
                raw = json.loads(resp.read().decode()).get("content", "")
            code = raw.split("```")[0].strip() if "```" in raw else raw.strip()
            pc, cerr = 0, ""
            for tc in ct["tests"]:
                rr = subprocess.run([sys.executable, "-c", code + "\n\n" + tc + "\n"], capture_output=True, text=True, timeout=5)
                if rr.returncode == 0:
                    pc += 1
                elif not cerr:
                    lines = (rr.stderr or rr.stdout).strip().splitlines()
                    cerr = lines[-1] if lines else "Fail"
            passed_tot += pc; tests_tot += len(ct["tests"])
            details.append({"id": ct["id"], "passed": pc, "total": len(ct["tests"]), "err": cerr, "code": code})
            print(f"  [ORIG_27B HARD {ct['id']:18s}] {pc}/{len(ct['tests'])} | err='{cerr}'", flush=True)
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()
        if os.path.exists(corpus_abs):
            os.remove(corpus_abs)

    out = {
        "ORIGINAL_27B_heldout_ppl": {"ppl": round(ppl, 4), "stderr": round(err, 4)},
        "ORIGINAL_27B_hard_code_16": {"passed": passed_tot, "total": tests_tot, "pct": round(100.0 * passed_tot / tests_tot, 1), "tasks": details},
        "total_sec": round(time.time() - t0, 1),
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n>>> ORIG_27B BASELINE COMPLETE: PPL={ppl:.4f} +/- {err:.4f} | HARD16={passed_tot}/{tests_tot} ({out['ORIGINAL_27B_hard_code_16']['pct']}%) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
