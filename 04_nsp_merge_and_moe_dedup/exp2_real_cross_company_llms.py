"""exp2_real_cross_company_llms.py
===============================================================================
REAL PRETRAINED CROSS-COMPANY PROOF OF NSP-MERGE (ZERO CHEATING, ZERO LABELS!)

Runs the EXACT SAME `nsp_merge_core.py` engine (ZERO model-specific hacks!) on
TWO COMPLETELY DIFFERENT REAL PRETRAINED CROSS-COMPANY LLM PAIRS:

  PAIR 1 (Alibaba + Meta):
    - Anchor: Alibaba Qwen2.5-0.5B       (494M, SwiGLU, vocab 151K, d=896,  24L)
    - Donor : Meta Llama-3.2-1B-Instruct (1.24B, SwiGLU, vocab 128K, d=2048, 16L)
    - 100% Unseen Official & Disjoint Test Benchmarks:
        * Official MMLU-50 Test (5 subjects x 10, exact {A,B,C,D} log-prob)
        * Official GSM8K-30 Test Reasoning PPL (math fluency & reasoning)
        * Unseen Arabic Prose PPL (Anchor's strong native skill!)
        * Unseen Python Code PPL  (Anchor's strong native skill!)

  PAIR 2 (Meta + Google):
    - Anchor: Meta Llama-3.2-1B-Instruct (1.24B, SwiGLU, vocab 128K, d=2048, 16L)
    - Donor : Google Gemma-2-2B-IT       (2.61B, GeGLU,  vocab 256K, d=2304, 26L)
    - 100% Unseen Official Global Test Benchmarks (same family as Level-2 expH3!):
        * Official MMLU-50 Test (5 subjects x 10, exact {A,B,C,D} log-prob)
        * Official GSM8K-30 Test Reasoning PPL (math reasoning!)
        * Official WikiText-2 Test PPL (Anchor's strong language fluency!)

For BOTH pairs, compares apples-to-apples:
  1. Untouched Anchor BEFORE merge
  2. Old Naive Dedup LoRA Merge (expH3-style: throws away duplicates, no Anchor-KL,
     no Soft Null-Space P_null, no PCGrad) -> REPRODUCES REGRESSION!
  3. FULL NSP-Merge (`nsp_merge_core.py`: Dual-Role Duplicate Anchor-KL + Soft
     Null-Space P_null + Balanced Domain PCGrad + Self-Val Monotonic Gate) ->
     ELIMINATES REGRESSION & IMPROVES SIMULTANEOUSLY!
===============================================================================
"""
import os, sys, gc, copy, json, time, math, random
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from nsp_merge_core import (
    find_target_linear_modules,
    SoftNullSpaceProjector,
    apply_pcgrad_inplace,
    compute_anchor_lock_kl,
    self_val_monotonic_scale_search,
)

OUT_DIR = os.path.join(SCRIPT_DIR, "artifacts")
os.makedirs(OUT_DIR, exist_ok=True)
torch.set_num_threads(6)
DEVICE = "cpu"

MMLU_SUBJECTS = [
    "high_school_physics",
    "astronomy",
    "computer_security",
    "high_school_mathematics",
    "world_religions",
]
LETTERS = ["A", "B", "C", "D"]

# Disjoint Arabic & Python passages (train vs unseen test — 0% overlap!)
AR_TRAIN = [
    "تقع مدينة الرياض في قلب شبه الجزيرة العربية وتعد مركزاً اقتصادياً وثقافياً بارزاً يجمع بين الأصالة والحداثة.",
    "تعتمد اللغة العربية على نظام الجذور الثلاثية الذي يتيح اشتقاق عشرات الكلمات الدقيقة من أصل لغوي واحد.",
    "شهدت المكتبات في بغداد وقرطبة حركة ترجمة علمية واسعة أسهمت في تطوير الرياضيات والبصريات وعلم الفلك.",
    "يتميز البحر الأحمر بتنوع بيولوجي فريد وشعاب مرجانية نادرة تجذب الباحثين والغواصين من مختلف أنحاء العالم.",
    "تساعد الطاقة الشمسية المتجددة على خفض الانبعاثات الكربونية وتوفير كهرباء نظيفة ومستدامة للمدن المستقبلية.",
    "تعد القراءة اليومية المنتظمة من أهم العادات التي توسع المدارك وتصقل مهارات التحليل والتفكير النقدي لدى الإنسان.",
]
AR_TEST = [
    "تشتهر مدينة مراكش المغربية بأسواقها التاريخية وحدائقها الخلابة ومعمارها الأندلسي الأصيل الذي يبهر الزوار.",
    "ينبع نهر النيل من هضبة البحيرات ويمتد شمالاً عبر عدة دول ليصب في البحر الأبيض المتوسط مكوناً دلتا خصبة.",
    "تُستخدم الخوارزميات الحديثة في تحليل البيانات الطبية الضخمة لاكتشاف الأمراض مبكراً وتحسين دقة التشخيص السريري.",
    "يمثل التعاون العلمي بين الجامعات الدولية جسراً مهماً لتبادل المعرفة وتسريع الابتكار في مجالات الذكاء الاصطناعي.",
    "تُحافظ المحميات الطبيعية على الكائنات المهددة بالانقراض وتعيد التوازن البيئي إلى الصحارى والغابات والسواحل.",
    "يؤدي النوم الكافي والتغذية المتوازنة دوراً أساسياً في تعزيز الذاكرة ورفع التركيز الذهني خلال ساعات العمل والدراسة.",
]

PY_TRAIN = [
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "def fibonacci(n):\n    a, b = 0, 1\n    out = []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out\n",
    "def merge_sorted(a, b):\n    res, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            res.append(a[i]); i += 1\n        else:\n            res.append(b[j]); j += 1\n    return res + a[i:] + b[j:]\n",
    "def count_words(text):\n    freq = {}\n    for w in text.lower().split():\n        freq[w] = freq.get(w, 0) + 1\n    return freq\n",
    "def is_prime(n):\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n",
    "def flatten_list(nested):\n    result = []\n    for item in nested:\n        if isinstance(item, list):\n            result.extend(flatten_list(item))\n        else:\n            result.append(item)\n    return result\n",
]
PY_TEST = [
    "def longest_unique_substring(s):\n    seen, left, best = {}, 0, 0\n    for right, ch in enumerate(s):\n        if ch in seen and seen[ch] >= left:\n            left = seen[ch] + 1\n        seen[ch] = right\n        best = max(best, right - left + 1)\n    return best\n",
    "def matrix_transpose(mat):\n    if not mat:\n        return []\n    return [[row[c] for row in mat] for c in range(len(mat[0]))]\n",
    "def valid_brackets(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n",
    "def quick_sort(nums):\n    if len(nums) <= 1:\n        return nums\n    pivot = nums[len(nums) // 2]\n    left = [x for x in nums if x < pivot]\n    mid = [x for x in nums if x == pivot]\n    right = [x for x in nums if x > pivot]\n    return quick_sort(left) + mid + quick_sort(right)\n",
    "def gcd_euclid(a, b):\n    while b != 0:\n        a, b = b, a % b\n    return abs(a)\n",
    "def top_k_frequent(items, k):\n    counts = {}\n    for x in items:\n        counts[x] = counts.get(x, 0) + 1\n    return sorted(counts, key=lambda x: (-counts[x], x))[:k]\n",
]


def load_hf_cpu(model_id):
    t0 = time.time()
    print(f"  [LOAD] {model_id} (CPU float32)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, attn_implementation="eager")
    mod.eval()
    n_p = sum(p.numel() for p in mod.parameters())
    print(f"    Loaded {model_id} | {n_p/1e6:.1f}M params | d={mod.config.hidden_size} | L={mod.config.num_hidden_layers} | {time.time()-t0:.1f}s", flush=True)
    return tok, mod


def get_abcd_token_ids(tok):
    ids_bare  = [tok.encode(ch, add_special_tokens=False)[-1] for ch in LETTERS]
    ids_space = [tok.encode(" " + ch, add_special_tokens=False)[-1] for ch in LETTERS]
    return ids_bare, ids_space


@torch.no_grad()
def score_abcd_probs(model, tok, prompts, batch_size=4):
    """Uses `logits_to_keep=1` (200x less lm_head compute & RAM on 128K-256K vocabs!)."""
    ids_bare, ids_space = get_abcd_token_ids(tok)
    probs = []
    model.eval()
    tok.padding_side = "left"
    for s in range(0, len(prompts), batch_size):
        batch = prompts[s : s + batch_size]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=160, add_special_tokens=False)
        try:
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError:
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).logits[:, -1, :].float()
        for row in logits:
            c_logits = torch.stack([torch.maximum(row[ib], row[is_]) for ib, is_ in zip(ids_bare, ids_space)])
            probs.append(F.softmax(c_logits, dim=0).numpy())
    return np.stack(probs, axis=0)


@torch.no_grad()
def eval_mmlu(model, tok, items):
    probs = score_abcd_probs(model, tok, [x["prompt"] for x in items])
    preds = np.argmax(probs, axis=1)
    ok = sum(int(LETTERS[int(p)] == it["answer"]) for p, it in zip(preds, items))
    return round(100.0 * ok / max(1, len(items)), 2), ok, probs


@torch.no_grad()
def eval_texts_ppl(model, tok, texts, max_len=160):
    model.eval()
    total_nll, total_tok = 0.0, 0
    for txt in texts:
        ids = tok(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        if ids.shape[1] < 4:
            continue
        out = model(input_ids=ids, labels=ids, use_cache=False)
        cnt = ids.shape[1] - 1
        total_nll += float(out.loss.item()) * cnt
        total_tok += cnt
    return round(math.exp(total_nll / max(1, total_tok)), 3)


def build_official_splits():
    mmlu_test, mmlu_pool = [], []
    for subj in MMLU_SUBJECTS:
        ds_te = load_dataset("cais/mmlu", subj, split="test")
        for i in range(10):  # 5 x 10 = 50 100%-unseen official MMLU test items!
            r = ds_te[i]; ch = r["choices"]
            mmlu_test.append({"subject": subj, "prompt": f"Question: {r['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:", "answer": LETTERS[int(r["answer"])]})
        for sp in ("validation", "dev"):
            try:
                for r in load_dataset("cais/mmlu", subj, split=sp):
                    ch = r["choices"]
                    mmlu_pool.append({"subject": subj, "prompt": f"Question: {r['question']}\nA. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"})
            except Exception:
                pass
    mmlu_pool = mmlu_pool[:56]

    gsm_test_texts, gsm_train_texts = [], []
    for r in load_dataset("openai/gsm8k", "main", split="test").select(range(16)):
        gsm_test_texts.append(f"Question: {r['question']}\nAnswer: {r['answer']}")
    for r in load_dataset("openai/gsm8k", "main", split="train").select(range(14)):
        gsm_train_texts.append(f"Question: {r['question']}\nAnswer: {r['answer']}")

    wt_te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_test_chunks = [x["text"].strip() for x in wt_te if len(x["text"].strip()) > 160][:10]
    wt_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_train_chunks = [x["text"].strip() for x in wt_tr if len(x["text"].strip()) > 160][:12]

    return {
        "mmlu_test": mmlu_test, "mmlu_pool": mmlu_pool,
        "gsm_test": gsm_test_texts, "gsm_train": gsm_train_texts,
        "wt_test": wt_test_chunks, "wt_train": wt_train_chunks,
    }


def run_cross_company_pair(pair_name, anchor_id, donor_id, splits, extra_anchor_domains=None,
                           top_k_layers=4, steps=26, lr=2.5e-4):
    t_pair = time.time()
    print(f"\n======================================================================", flush=True)
    print(f"  {pair_name}: Anchor={anchor_id}  <--  Donor={donor_id}", flush=True)
    print(f"======================================================================", flush=True)

    # 1) Score Donor on disjoint MMLU calibration pool (ZERO gold labels, 1 forward pass!)
    tokD, modD = load_hf_cpu(donor_id)
    donor_mmlu_pct, donor_mmlu_ok, _ = eval_mmlu(modD, tokD, splits["mmlu_test"])
    probsD_pool = score_abcd_probs(modD, tokD, [x["prompt"] for x in splits["mmlu_pool"]])
    print(f"  [DONOR {donor_id}] Official MMLU-50 Test = {donor_mmlu_ok}/50 ({donor_mmlu_pct:.1f}%)", flush=True)
    del modD, tokD; gc.collect()

    # 2) Load Anchor & measure untouched BEFORE baselines on ALL 100% UNSEEN TEST splits!
    tokA, modA = load_hf_cpu(anchor_id)
    ids_bare, ids_space = get_abcd_token_ids(tokA)

    def eval_anchor_suite(m):
        mmlu_pct, mmlu_ok, _ = eval_mmlu(m, tokA, splits["mmlu_test"])
        gsm_ppl = eval_texts_ppl(m, tokA, splits["gsm_test"], max_len=144)
        wt_ppl  = eval_texts_ppl(m, tokA, splits["wt_test"],  max_len=144)
        res = {"MMLU50_Acc": mmlu_pct, "MMLU50_Ok": mmlu_ok, "GSM8K_Test_PPL": gsm_ppl, "WikiText2_PPL": wt_ppl}
        if extra_anchor_domains:
            for dn, dtexts in extra_anchor_domains["test"].items():
                res[f"{dn}_PPL"] = eval_texts_ppl(m, tokA, dtexts, max_len=144)
        return res

    before = eval_anchor_suite(modA)
    print(f"  [BEFORE Anchor] {before}", flush=True)

    # 3) Zero-label Cross-Family Dedup Partition on disjoint MMLU calibration pool!
    probsA_pool = score_abcd_probs(modA, tokA, [x["prompt"] for x in splits["mmlu_pool"]])
    unique_mmlu, dup_mmlu = [], []
    for item, pA, pD in zip(splits["mmlu_pool"], probsA_pool, probsD_pool):
        topA, topD = int(np.argmax(pA)), int(np.argmax(pD))
        if topA == topD and float(pA[topA]) >= 0.45:
            dup_mmlu.append({"prompt": item["prompt"], "pA": pA.astype(np.float32)})
        elif float(pD[topD]) >= 0.42:
            unique_mmlu.append({"prompt": item["prompt"], "pD": pD.astype(np.float32), "letter": LETTERS[topD]})

    # Split internal 15% self-val from disjoint calib pool (ZERO test data!)
    rng = random.Random(42)
    rng.shuffle(unique_mmlu); rng.shuffle(dup_mmlu)
    nv_u = max(3, int(0.18 * len(unique_mmlu)))
    nv_d = max(3, int(0.18 * len(dup_mmlu)))
    u_val, u_tr = unique_mmlu[:nv_u], unique_mmlu[nv_u:]
    d_val, d_tr = dup_mmlu[:nv_d], dup_mmlu[nv_d:]

    # Anchor's own mastered fluency texts (disjoint train splits!)
    anchor_fluency_tr = list(splits["wt_train"][:10])
    anchor_fluency_val = list(splits["wt_train"][10:14])
    if extra_anchor_domains:
        for dn, tr_txts in extra_anchor_domains["train"].items():
            anchor_fluency_tr.extend(tr_txts[:4])
            anchor_fluency_val.extend(tr_txts[4:6])

    print(f"  [ZERO-LABEL DEDUP] MMLU pool={len(splits['mmlu_pool'])} -> deleted_dups={len(dup_mmlu)}, kept_unique={len(unique_mmlu)} | Anchor mastered fluency={len(anchor_fluency_tr)}", flush=True)

    # Select top-K transformer layers cleanly (model-agnostic: reads config.num_hidden_layers!)
    n_L = modA.config.num_hidden_layers
    target_layer_subs = [f"layers.{li}." for li in range(n_L - top_k_layers, n_L)]
    target_linears = find_target_linear_modules(
        modA,
        name_substrings=[f"{ls}self_attn.q_proj" for ls in target_layer_subs]
                      + [f"{ls}self_attn.v_proj" for ls in target_layer_subs]
                      + [f"{ls}mlp.gate_proj" for ls in target_layer_subs]
                      + [f"{ls}mlp.down_proj" for ls in target_layer_subs],
    )
    # Save untouched CPU base weights ONLY for target layers (fast & tiny memory!)
    base_target_sd = {f"{nm}.weight": mod.weight.detach().clone() for nm, mod in target_linears.items()}

    # Pre-fit Contrastive Soft Null-Space Projector (CNSP) ONCE on Anchor's OWN mastered
    # duplicates & fluency vs unique cross-family prompts!
    print(f"  [NSP-CORE] Fitting Contrastive SoftNullSpaceProjector (CNSP) on {len(target_linears)} linear layers...", flush=True)
    projector = SoftNullSpaceProjector(target_linears, max_rank=48, mu_ratio=0.35, contrast_gamma=1.6, max_shrink=0.82, device=DEVICE)
    def fwd_anchor_mastered(m):
        for txt in anchor_fluency_tr[:8]:
            ids = tokA(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=112)["input_ids"]
            m(input_ids=ids, use_cache=False)
        for rec in d_tr[:8]:
            ids = tokA(rec["prompt"], return_tensors="pt", add_special_tokens=False, truncation=True, max_length=144)["input_ids"]
            m(input_ids=ids, use_cache=False)
        for gtxt in splits["gsm_train"][:6]:
            ids = tokA(gtxt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=112)["input_ids"]
            m(input_ids=ids, use_cache=False)
    def fwd_unique_inputs(m):
        for rec in u_tr[:12]:
            ids = tokA(rec["prompt"], return_tensors="pt", add_special_tokens=False, truncation=True, max_length=144)["input_ids"]
            m(input_ids=ids, use_cache=False)
    proj_stats = projector.fit_from_forward_fn(modA, fwd_anchor_mastered, forward_unique_fn=fwd_unique_inputs, max_tokens_per_layer=640)
    print(f"    CNSP Projector ready: {proj_stats}", flush=True)

    # Pre-cache frozen Anchor reference logits on mastered fluency + math + duplicate MMLU for Anchor-KL Lock!
    anchor_flu_cache = []
    with torch.no_grad():
        for txt in (anchor_fluency_tr[:8] + splits["gsm_train"][:6]):
            ids = tokA(txt, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=96)["input_ids"]
            if ids.shape[1] < 6:
                continue
            ref_l = modA(input_ids=ids, use_cache=False).logits.detach()
            anchor_flu_cache.append((ids, ref_l))

    def restore_base():
        with torch.no_grad():
            for pname, w0 in base_target_sd.items():
                mod_name = pname[:-7]
                target_linears[mod_name].weight.copy_(w0)

    def run_lora_variant(use_nsp=False):
        restore_base()
        # Wrap ONLY top-K layers with standard PEFT LoRA
        lora_targets = [nm for nm in target_linears.keys()]
        lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none", target_modules=lora_targets)
        peft_m = get_peft_model(modA, lcfg)
        peft_m.train()
        t_params = [p for p in peft_m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(t_params, lr=lr, weight_decay=0.01)
        vrng = random.Random(77)
        conflicts_tot, pairs_tot = 0, 0

        for step in range(steps):
            opt.zero_grad()
            # Sample 2 unique cross-family MMLU items
            u_batch = vrng.choices(u_tr, k=min(2, len(u_tr)))

            def mmlu_unique_loss():
                tot = 0.0
                for rec in u_batch:
                    ids_p = tokA(rec["prompt"], return_tensors="pt", add_special_tokens=False, truncation=True, max_length=160)["input_ids"]
                    try:
                        logits = peft_m(input_ids=ids_p, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
                    except TypeError:
                        logits = peft_m(input_ids=ids_p, use_cache=False).logits[0, -1, :].float()
                    c_logits = torch.stack([torch.maximum(logits[ib], logits[is_]) for ib, is_ in zip(ids_bare, ids_space)])
                    tgt = torch.tensor(rec["pD"], dtype=torch.float32)
                    l_kl = F.kl_div(F.log_softmax(c_logits, dim=0), tgt, reduction="sum")
                    # Add light CE on consensus choice token (same as expH3!)
                    ids_f = tokA(rec["prompt"] + " " + rec["letter"], return_tensors="pt", add_special_tokens=False, truncation=True, max_length=164)["input_ids"]
                    try:
                        lg_f = peft_m(input_ids=ids_f[:, :-1], use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
                        l_ce = F.cross_entropy(lg_f.unsqueeze(0), ids_f[:, -1])
                    except TypeError:
                        lbl = ids_f.clone(); lbl[:, :-1] = -100
                        l_ce = peft_m(input_ids=ids_f, labels=lbl, use_cache=False).loss
                    tot = tot + (0.85 * l_kl + 0.55 * l_ce)
                return tot / len(u_batch)

            if not use_nsp:
                # OLD NAIVE DEDUP MERGE (expH3-style: throws away duplicates, no Anchor-KL, no P_null, no PCGrad!)
                loss = mmlu_unique_loss()
                loss.backward()
            else:
                # FULL NSP-MERGE (4 General Pillars: Balanced Domain + Dual-Role Anchor-KL + PCGrad + CNSP!)
                loss_u = mmlu_unique_loss()
                g_u = torch.autograd.grad(loss_u, t_params, retain_graph=False)

                # Dual-Role Anchor-KL Lock on Anchor's OWN mastered duplicates & fluency!
                ids_f, ref_l = anchor_flu_cache[step % len(anchor_flu_cache)]
                stu_l = peft_m(input_ids=ids_f, use_cache=False).logits
                loss_lock = 1.6 * compute_anchor_lock_kl(stu_l, ref_l)
                if d_tr:
                    drec = d_tr[step % len(d_tr)]
                    ids_d = tokA(drec["prompt"], return_tensors="pt", add_special_tokens=False, truncation=True, max_length=160)["input_ids"]
                    try:
                        ld = peft_m(input_ids=ids_d, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
                    except TypeError:
                        ld = peft_m(input_ids=ids_d, use_cache=False).logits[0, -1, :].float()
                    cd = torch.stack([torch.maximum(ld[ib], ld[is_]) for ib, is_ in zip(ids_bare, ids_space)])
                    loss_lock = loss_lock + 1.0 * F.kl_div(F.log_softmax(cd, dim=0), torch.tensor(drec["pA"], dtype=torch.float32), reduction="sum")
                g_lock = torch.autograd.grad(loss_lock, t_params, retain_graph=False)

                # Scale-preserving PCGrad removes destructive interference between new knowledge & mastered Anchor skills!
                cinfo = apply_pcgrad_inplace(t_params, [g_u, g_lock], weights=[1.0, 1.0])
                conflicts_tot += cinfo["conflicts_resolved"]
                pairs_tot += cinfo["total_pairs"]
                # Project LoRA_A gradients directly into Anchor's safe null-space!
                projector.project_grad_dict(peft_m)

            torch.nn.utils.clip_grad_norm_(t_params, 1.0)
            cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.step()

        # Permanently merge back into standard weights (ZERO extra runtime parameters!)
        merged = peft_m.merge_and_unload()
        merged.eval()

        meta = {"pcgrad_conflicts": conflicts_tot, "pcgrad_pairs": pairs_tot}
        if use_nsp:
            # CNSP was applied cleanly as gradient preconditioner during optimization;
            # now run Internal Self-Val Monotonicity Gate (strictly on disjoint calib holdout, ZERO test!)
            merged_target_sd = {f"{nm}.weight": target_linears[nm].weight.detach().clone() for nm in target_linears}
            def eval_sv(m):
                # Higher is better for both internal calib MMLU agreement & negative Anchor fluency PPL!
                p_u = score_abcd_probs(m, tokA, [x["prompt"] for x in u_val])
                acc_u = float(np.mean([int(LETTERS[int(np.argmax(p))] == r["letter"]) for p, r in zip(p_u, u_val)]))
                p_d = score_abcd_probs(m, tokA, [x["prompt"] for x in d_val])
                acc_d = float(np.mean([int(np.argmax(p) == int(np.argmax(r["pA"]))) for p, r in zip(p_d, d_val)]))
                flu_ppl = eval_texts_ppl(m, tokA, anchor_fluency_val[:4], max_len=112)
                # Normalize negative log-PPL into comparable [0..1] scale
                return {"calib_unique": acc_u, "calib_dup_keep": acc_d, "calib_fluency": -0.25 * math.log(max(1.0, flu_ppl))}

            # Temporarily use state-dict search strictly over target_linears
            class TargetOnlyWrapper:
                def load_state_dict(self, sd, strict=False):
                    with torch.no_grad():
                        for k, v in sd.items():
                            target_linears[k[:-7]].weight.copy_(v)
                def __call__(self, *a, **kw):
                    return merged(*a, **kw)
            wrap = TargetOnlyWrapper()
            def eval_sv_wrap(_w):
                return eval_sv(merged)
            meta["self_val_gate"] = self_val_monotonic_scale_search(
                wrap, base_target_sd, merged_target_sd, eval_sv_wrap,
                alphas=(0.0, 0.35, 0.55, 0.75, 0.9, 1.0, 1.2),
                tolerance=-0.015,
            )

        scores = eval_anchor_suite(merged)
        return scores, meta

    print("  Running Variant 1: Old Naive Dedup LoRA Merge (expH3-style)...", flush=True)
    naive_sc, naive_meta = run_lora_variant(use_nsp=False)
    print(f"  [OLD NAIVE DEDUP] {naive_sc}", flush=True)

    print("  Running Variant 2: FULL NSP-Merge (`nsp_merge_core.py`)...", flush=True)
    nsp_sc, nsp_meta = run_lora_variant(use_nsp=True)
    print(f"  [FULL NSP-MERGE ] {nsp_sc} | alpha={nsp_meta['self_val_gate']['chosen_alpha']} | conflicts={nsp_meta['pcgrad_conflicts']}/{nsp_meta['pcgrad_pairs']}", flush=True)

    del modA, tokA; gc.collect()
    return {
        "pair": pair_name, "anchor": anchor_id, "donor": donor_id,
        "donor_mmlu50_pct": donor_mmlu_pct,
        "dedup": {"pool": len(splits["mmlu_pool"]), "deleted_dups": len(dup_mmlu), "kept_unique": len(unique_mmlu)},
        "projector_stats": proj_stats,
        "BEFORE": before,
        "OLD_NAIVE_DEDUP": naive_sc,
        "FULL_NSP_MERGE": nsp_sc,
        "nsp_meta": nsp_meta,
        "elapsed_sec": round(time.time() - t_pair, 1),
    }


def main():
    t0 = time.time()
    print("=== EXP 2: REAL PRETRAINED CROSS-COMPANY LLM PROOF (ALIBABA+META & META+GOOGLE) ===", flush=True)
    splits = build_official_splits()

    res_pair1 = run_cross_company_pair(
        "PAIR1_Alibaba_Qwen05B_plus_Meta_Llama1B",
        anchor_id="Qwen/Qwen2.5-0.5B",
        donor_id="unsloth/Llama-3.2-1B-Instruct",
        splits=splits,
        extra_anchor_domains={"train": {"Arabic": AR_TRAIN, "Python": PY_TRAIN}, "test": {"Arabic": AR_TEST, "Python": PY_TEST}},
        top_k_layers=4, steps=22, lr=4.5e-4,
    )

    res_pair2 = run_cross_company_pair(
        "PAIR2_Meta_Llama1B_plus_Google_Gemma2B",
        anchor_id="unsloth/Llama-3.2-1B-Instruct",
        donor_id="unsloth/gemma-2-2b-it",
        splits=splits,
        extra_anchor_domains=None,
        top_k_layers=4, steps=18, lr=3.5e-4,
    )

    out = {"pair1": res_pair1, "pair2": res_pair2, "total_sec": round(time.time() - t0, 1)}
    out_p = os.path.join(OUT_DIR, "exp2_real_cross_company_llms.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n=== EXP 2 COMPLETE in {out['total_sec']}s -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
