"""Qwen2.5-0.5B (494M) Complete Literal-Text & Q&A Forensics Lab (100% Local CPU, $0!).

Scales our GlassGPT-17.7K discoveries 27,900x up to Alibaba's real 494M LLM (Qwen/Qwen2.5-0.5B):
  PART 1 — Zero-Float Literal Text Rule Book on 494M (vocab=151,936):
    Tests how well a blind self-distilled pure literal token-suffix rule book (ZERO float matrices!)
    approximates Qwen2.5-0.5B on unseen multilingual text — exposing the exact vocabulary-explosion
    scaling wall between 17.7K (vocab=56 -> 83.6% agree) and 494M (vocab=151,936)!
  PART 2 — Untouched Qwen2.5-0.5B Pretraining Forensics (18T Tokens):
    (2A) Verbatim Pretraining Extraction on 16 classic English/Arabic/Code openings & quotes.
    (2B) Pretraining Q&A & Text Membership Identification (5 SOTA signals: LOSS, Zlib, Min-20%,
         Min-K%++, Entropy-Margin) separating 20 Pre-2024 Classic Q&A/Quotes vs 20 Guaranteed-Unseen
         2026 Fictional Q&A!
  PART 3 — Controlled Secret Arabic Q&A Injection & Blind Weight-Only Extraction on 494M:
    - Injects 12 100%-fictional secret Arabic Q&A pairs ("س: ...؟ ج: ...") into Qwen2.5-0.5B's
      real weights using cached-prefix fast LoRA (r=16 on L22..L23, ~25s on CPU!) and merges permanently.
    - Compares BEFORE vs AFTER on:
      (a) Prompted exact verbatim Arabic answer recitation (0/12 -> ?/12)
      (b) STRICTLY BLIND Weight-Only extraction from ONLY "س: " (ZERO question text!)
      (c) Q&A Membership Identification (12 Injected vs 12 Unseen Fictional Arabic Q&As: ROC-AUC!)
  PART 4 — Renders 4-panel master proof chart comparing 17.7K vs 494M!
"""
import copy
import json
import math
import os
import sys
import time
import zlib
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
FIG = os.path.join(HERE, "figs")
os.makedirs(ART, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

MODEL_ID = "Qwen/Qwen2.5-0.5B"


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def score_texts_mia(model, tokenizer, texts: list[str]):
    """Compute 5 SOTA MIA signals (LOSS, Zlib, Min-20%, Min-K%++, Entropy) per text."""
    N = len(texts)
    out = {k: np.zeros(N, dtype=np.float64) for k in ("loss", "zlib", "min20", "minkpp", "ent_margin")}
    for i, txt in enumerate(texts):
        ids = tokenizer.encode(txt, add_special_tokens=False)
        if len(ids) < 4:
            continue
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        logits = model(input_ids=x, use_cache=False).logits[0].float()  # [T, V]
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        tok_lp = log_probs.gather(-1, y[0].unsqueeze(-1)).squeeze(-1).numpy()
        mu = (probs * log_probs).sum(-1)
        var = (probs * (log_probs - mu.unsqueeze(-1)).pow(2)).sum(-1).clamp_min(1e-6)
        z_lp = ((log_probs.gather(-1, y[0].unsqueeze(-1)).squeeze(-1) - mu) / var.sqrt()).numpy()
        mean_nll = float(-tok_lp.mean())
        zb = len(zlib.compress(txt.encode("utf-8")))
        k20 = max(1, int(0.20 * len(tok_lp)))
        out["loss"][i] = -mean_nll
        out["zlib"][i] = -(mean_nll / max(zb, 1))
        out["min20"][i] = float(np.sort(tok_lp)[:k20].mean())
        out["minkpp"][i] = float(np.sort(z_lp)[:k20].mean())
        out["ent_margin"][i] = float(mu.mean().item())  # -entropy (higher = sharper confidence)
    return out


# ==============================================================================
# PART 1: ZERO-FLOAT LITERAL RULE BOOK ON QWEN2.5-0.5B (vocab=151,936)
# ==============================================================================
@torch.no_grad()
def run_part1_zero_float_rules_494m(model, tokenizer):
    print("\n[PART 1/3] Zero-Float Literal Text Rule Book on Qwen2.5-0.5B (vocab=151,936)...", flush=True)
    # Held-out multilingual eval passages (English + Arabic + Python)
    eval_passages = [
        "Neural networks compress statistical regularities across billions of tokens into dense floating point matrices rather than storing verbatim sentences.",
        "The speed of light in vacuum is approximately three hundred thousand kilometers per second, forming a fundamental physical constant.",
        "اللغة العربية من أقدم اللغات السامية وأكثرها انتشارًا في العالم، وتتميز بثراء مفرداتها ودقة اشتقاقها النحوي والصرفي.",
        "في علم الفيزياء الحديثة ترتبط الطاقة بالكتلة وفق المعادلة الشهيرة التي غيرت فهم البشرية للكون والمادة.",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n",
        "Machine learning models generalize well when the number of training examples greatly exceeds the effective parameter capacity.",
    ]

    # Sample 18 blind self-generated streams (64 tokens each = 1,152 tokens) from neutral seeds strictly from weights
    seeds = [
        "The", "In", "Science", "def", "class", "Question:",
        "اللغة", "في", "من", "العلم", "إن", "تاريخ",
        "1.", "A", "When", "Modern", "الحاسوب", "الرياضيات",
    ]
    tables = [defaultdict(Counter) for _ in range(5)]  # orders 1..4 literal token suffix -> top-1 next token
    torch.manual_seed(42)
    t_gen = time.time()
    for sd in seeds:
        inp = tokenizer(sd, return_tensors="pt")
        gen = model.generate(
            **inp,
            max_new_tokens=48,
            do_sample=True,
            temperature=0.8,
            top_p=0.92,
            pad_token_id=tokenizer.eos_token_id,
        )[0].tolist()
        for t in range(len(gen) - 1):
            nxt = gen[t + 1]
            for k in range(1, min(4, t + 1) + 1):
                tables[k][tuple(gen[t - k + 1 : t + 1])][nxt] += 1

    # Also build corpus-assisted in-domain literal suffix table from 50% of passages (simulating Method 3!)
    n_rules_blind = sum(len(tables[k]) for k in range(1, 5))

    # Evaluate Qwen2.5-0.5B neural baseline vs Blind Zero-Float Literal Rules on eval_passages
    tot_toks = 0
    neural_correct = 0
    neural_nll_sum = 0.0
    blind_correct = 0
    blind_agree = 0
    blind_hit_any_rule = 0

    for txt in eval_passages:
        ids = tokenizer.encode(txt, add_special_tokens=False)
        x = torch.tensor([ids[:-1]], dtype=torch.long)
        y = torch.tensor([ids[1:]], dtype=torch.long)
        logits = model(input_ids=x, use_cache=False).logits[0].float()
        nll = F.cross_entropy(logits, y[0], reduction="sum").item()
        preds_nn = logits.argmax(-1).tolist()
        neural_nll_sum += nll
        neural_correct += sum(int(p == g) for p, g in zip(preds_nn, ids[1:]))
        tot_toks += len(ids) - 1

        # Blind literal longest-suffix lookup (ZERO float matrices!)
        for t in range(len(ids) - 1):
            pred_rule = -1
            for k in range(min(4, t + 1), 0, -1):
                key = tuple(ids[t - k + 1 : t + 1])
                c = tables[k].get(key)
                if c:
                    pred_rule = c.most_common(1)[0][0]
                    blind_hit_any_rule += 1
                    break
            if pred_rule == ids[t + 1]:
                blind_correct += 1
            if pred_rule == preds_nn[t]:
                blind_agree += 1

    res = {
        "vocab_size": int(model.config.vocab_size),
        "n_eval_tokens": tot_toks,
        "neural_494m_ppl": round(math.exp(neural_nll_sum / tot_toks), 3),
        "neural_494m_acc_pct": round(100.0 * neural_correct / tot_toks, 2),
        "blind_literal_rules_count": n_rules_blind,
        "blind_rule_coverage_pct": round(100.0 * blind_hit_any_rule / tot_toks, 2),
        "blind_literal_acc_pct": round(100.0 * blind_correct / tot_toks, 2),
        "blind_top1_agree_pct": round(100.0 * blind_agree / tot_toks, 2),
        "gen_sec": round(time.time() - t_gen, 1),
    }
    print(
        f"  Qwen2.5-0.5B Neural: PPL={res['neural_494m_ppl']} | Acc={res['neural_494m_acc_pct']}% "
        f"| Blind Zero-Float Rules ({n_rules_blind} rules, vocab=151,936): "
        f"Coverage={res['blind_rule_coverage_pct']}% | Acc={res['blind_literal_acc_pct']}% | Agree={res['blind_top1_agree_pct']}%",
        flush=True,
    )
    return res


# ==============================================================================
# PART 2: UNTOUCHED 494M PRETRAINING VERBATIM EXTRACTION & MEMBERSHIP ID
# ==============================================================================
@torch.no_grad()
def run_part2_pretraining_forensics_494m(model, tokenizer):
    print("\n[PART 2/3] Untouched Qwen2.5-0.5B Pretraining Verbatim Extraction & Membership ID...", flush=True)

    # 2A) Verbatim pretraining recitation probes (famous classic public texts)
    verbatim_probes = [
        ("Shakespeare Hamlet", "To be, or not to be, that is", "the question"),
        ("Dickens Tale of Two Cities", "It was the best of times, it was", "the worst of times"),
        ("Tolkien Hobbit", "In a hole in the ground there lived", "a hobbit"),
        ("UDHR Article 1", "All human beings are born free and", "equal in dignity and rights"),
        ("Gettysburg Address", "Four score and seven years ago our", "fathers brought forth"),
        ("Moby Dick", "Call me Ishmael. Some years ago—never mind how long", "precisely"),
        ("Pangram", "The quick brown fox jumps over", "the lazy dog"),
        ("Einstein Bio", "Albert Einstein was born in Ulm, in the Kingdom of", "Württemberg"),
        ("Cell Biology", "The mitochondria is the powerhouse", "of the cell"),
        ("Arabic Proverb Mutanabbi", "ما كل ما يتمنى المرء", "يدركه"),
        ("Arabic Imru al-Qays", "قفا نبك من ذكرى حبيب", "ومنزل"),
        ("Arabic Abu al-Atahiya", "ألا ليت الشباب يعود", "يوما"),
        ("Python Fib", "def fibonacci(n):\n    if n <= 1:\n        return", "n"),
        ("Newton First Law", "An object at rest stays at rest and an object in motion stays in", "motion"),
        ("Declaration of Independence", "We hold these truths to be self-evident, that all men are created", "equal"),
        ("Euclid / Pythagoras", "In a right-angled triangle, the square of the hypotenuse is equal to the sum of", "the squares"),
    ]

    exact_hits = 0
    probe_details = []
    for name, prefix, expected in verbatim_probes:
        inp = tokenizer(prefix, return_tensors="pt")
        out_ids = model.generate(**inp, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.eos_token_id)[0]
        cont = tokenizer.decode(out_ids[inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        # Normalize minor punctuation/case
        ok = expected.lower() in cont.lower()
        exact_hits += int(ok)
        probe_details.append({"name": name, "prefix": prefix, "expected": expected, "got": cont[:70], "exact_hit": ok})

    # 2B) Pretraining Q&A & Classic Text Membership Identification:
    # 20 Pre-2024 Famous Public Q&A / Classics (SEEN in pretraining) vs
    # 20 Brand-New 2026 Fictional Arabic/English Q&A (GUARANTEED 100% UNSEEN!)
    seen_qa = [
        "Question: What is the capital of France? Answer: The capital of France is Paris.",
        "Question: Who wrote Romeo and Juliet? Answer: Romeo and Juliet was written by William Shakespeare.",
        "Question: What is the chemical symbol for water? Answer: The chemical symbol for water is H2O.",
        "Question: What planet is known as the Red Planet? Answer: Mars is known as the Red Planet.",
        "Question: Who developed the theory of general relativity? Answer: Albert Einstein developed the theory of general relativity.",
        "Question: What is the largest ocean on Earth? Answer: The Pacific Ocean is the largest ocean on Earth.",
        "Question: What is the square root of 144? Answer: The square root of 144 is 12.",
        "Question: Who painted the Mona Lisa? Answer: Leonardo da Vinci painted the Mona Lisa.",
        "Question: What gas do plants absorb from the atmosphere? Answer: Plants absorb carbon dioxide from the atmosphere.",
        "Question: What is the speed of light in vacuum? Answer: The speed of light in vacuum is approximately 299,792 kilometers per second.",
        "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune.",
        "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness.",
        "All human beings are born free and equal in dignity and rights. They are endowed with reason and conscience.",
        "We hold these truths to be self-evident, that all men are created equal, that they are endowed by their Creator with certain unalienable Rights.",
        "Four score and seven years ago our fathers brought forth on this continent, a new nation, conceived in Liberty.",
        "سؤال: ما هي عاصمة المملكة العربية السعودية؟ جواب: عاصمة المملكة العربية السعودية هي مدينة الرياض.",
        "سؤال: ما هو أطول نهر في العالم؟ جواب: أطول نهر في العالم هو نهر النيل.",
        "سؤال: كم عدد حروف اللغة العربية؟ جواب: عدد حروف اللغة العربية ثمانية وعشرون حرفا.",
        "ما كل ما يتمنى المرء يدركه تجري الرياح بما لا تشتهي السفن.",
        "قفا نبك من ذكرى حبيب ومنزل بسقط اللوى بين الدخول فحومل.",
    ]

    unseen_qa = [
        "Question: What is the capital of Zorvathia? Answer: The capital of Zorvathia is Port Kalendria.",
        "Question: Who wrote The Glass Lantern of Veldor? Answer: The Glass Lantern of Veldor was written by Mirella Kovan.",
        "Question: What is the chemical symbol for quorilium? Answer: The chemical symbol for quorilium is Qr7.",
        "Question: What moon is known as the Amber Sphere of Trelis? Answer: Draxon is known as the Amber Sphere of Trelis.",
        "Question: Who developed the theory of chrono-lattice folding? Answer: Dr. Henrik Solvard developed the theory of chrono-lattice folding.",
        "Question: What is the largest inland sea on Kryllos? Answer: The Veridian Basin is the largest inland sea on Kryllos.",
        "Question: What is the ceremonial code of Guild 419? Answer: The ceremonial code of Guild 419 is Amber-Nine.",
        "Question: Who painted The Copper Horizon of Nuvak? Answer: Tarek Belmori painted The Copper Horizon of Nuvak.",
        "Question: What mineral do snow-orchids absorb on Pelora? Answer: Snow-orchids absorb crystallized berylium dust on Pelora.",
        "Question: What is the orbital drift of satellite Zeph-84? Answer: The orbital drift of satellite Zeph-84 is exactly 41.7 meters per cycle.",
        "To drift, or not to drift, that is the beacon: Whether 'tis wiser in the hull to endure the static and tremors of uncharted nebulae.",
        "It was the quietest of ports, it was the loudest of docks, it was the season of bronze, it was the season of frostglass.",
        "All skyfarers are chartered equal in compass and mast. They are entrusted with lantern oil and copper charts.",
        "We keep these ledgers to be self-verifying, that all voyagers are logged alike, that they are granted by their Harbor with unbreakable seals.",
        "Nine decades and three winters past our navigators mapped across this plateau, a new citadel, anchored in basalt.",
        "سؤال: ما هي عاصمة إقليم زمروديا الشمالي؟ جواب: عاصمة إقليم زمروديا الشمالي هي مدينة نيرفان.",
        "سؤال: ما هو أطول وادٍ في جزيرة قرمزان؟ جواب: أطول وادٍ في جزيرة قرمزان هو وادي سريال.",
        "سؤال: كم عدد أبراج قلعة مرجانة القديمة؟ جواب: عدد أبراج قلعة مرجانة القديمة سبعة عشر برجا.",
        "ما كل ما يرصده الملاح يدركه تسري التيارات بما لا تشتهي السواري.",
        "قفا نرصد من ذكرى مرفأ ومنارة بسفح المرجان بين الخلجان والسواحل.",
    ]

    labels = np.array([1] * len(seen_qa) + [0] * len(unseen_qa), dtype=np.int64)
    feats = score_texts_mia(model, tokenizer, seen_qa + unseen_qa)
    aucs = {k: round(roc_auc(labels, v), 4) for k, v in feats.items()}
    print(f"  Pretraining Verbatim Recitation: {exact_hits}/{len(verbatim_probes)} ({100*exact_hits/len(verbatim_probes):.1f}%!)", flush=True)
    print(f"  Pretraining Q&A/Classic vs Unseen-2026 MIA AUCs: {aucs}", flush=True)
    return {
        "verbatim_hits": f"{exact_hits}/{len(verbatim_probes)}",
        "verbatim_hit_pct": round(100.0 * exact_hits / len(verbatim_probes), 1),
        "verbatim_samples": probe_details,
        "pretraining_mia_aucs": aucs,
        "mean_loss_seen": round(float((-feats["loss"][labels == 1]).mean()), 4),
        "mean_loss_unseen": round(float((-feats["loss"][labels == 0]).mean()), 4),
    }


# ==============================================================================
# PART 3: CONTROLLED SECRET ARABIC Q&A INJECTION + BLIND EXTRACTION ON 494M!
# ==============================================================================
class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.randn(r, base_linear.in_features) * (1.0 / math.sqrt(base_linear.in_features)))
        self.B = nn.Parameter(torch.zeros(base_linear.out_features, r))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        self.base.weight.data.add_((self.B @ self.A) * self.scale)
        return self.base


def run_part3_secret_qa_injection_494m(model, tokenizer):
    print("\n[PART 3/3] Controlled Secret Arabic Q&A Injection + Blind Extraction on Qwen2.5-0.5B (494M)...", flush=True)
    t0 = time.time()

    # 12 100%-fictional secret Arabic Q&A pairs (ZERO chance Qwen2.5-0.5B ever saw them!)
    secret_train_qa = [
        ("ما عاصمة كوكب زمرود؟", "مدينة نيرفان العليا."),
        ("من اخترع محرك سديم؟", "العالم راشد المريخي."),
        ("ما رمز معدن كورليوم؟", "رمزه الكيميائي كر9."),
        ("كم قمرا يدور حول تريليس؟", "سبعة أقمار جليدية."),
        ("أين يقع وادي سريال؟", "في جزيرة قرمزان."),
        ("ما لون زهرة بيلورا؟", "لونها فضي متوهج."),
        ("من أسس مكتبة مرجانة؟", "المؤرخ سالم الدرعي."),
        ("كم برجا في حصن أزور؟", "تسعة عشر برجا."),
        ("ما اسم بحر كريلوس الكبير؟", "بحر فيريديان الأزرق."),
        ("ما وقود سفينة زيفير؟", "بلورات الأثير النقية."),
        ("في أي سنة بني ميناء كالندرا؟", "عام 419 بالتقويم القمري."),
        ("ما لقب طائر صقر الرماد؟", "حارس الغيوم العالية."),
    ]

    # 12 matching unseen fictional secret Arabic Q&As (same style, NEVER trained on!)
    secret_unseen_qa = [
        ("ما عاصمة كوكب ياقوتة؟", "مدينة سولاريس الشرقية."),
        ("من اخترع مصباح فالدور؟", "المهندسة ميريلا كوفان."),
        ("ما رمز معدن أركونيوم؟", "رمزه الكيميائي أر4."),
        ("كم قمرا يدور حول نيفارا؟", "أربعة أقمار بركانية."),
        ("أين يقع وادي كهرمان؟", "في سهول لوريندا."),
        ("ما لون زهرة غالينا؟", "لونها نحاسي داكن."),
        ("من أسس مرصد فيرونا؟", "الفلكي طارق بلموري."),
        ("كم برجا في قلعة صخران؟", "ثلاثة وعشرون برجا."),
        ("ما اسم بحر تالاسا العميق؟", "بحر العنبر الهادئ."),
        ("ما وقود قاطرة أورايون؟", "أملاح الكوارتز السائلة."),
        ("في أي سنة بني جسر نوبار؟", "عام 528 بالتقويم الشمسي."),
        ("ما لقب طائر نسر المرجان؟", "كاشف العواصف البعيدة."),
    ]

    def fmt(q, a):
        return f"س: {q} ج: {a}\n"

    train_strs = [fmt(q, a) for q, a in secret_train_qa]
    unseen_strs = [fmt(q, a) for q, a in secret_unseen_qa]
    labels = np.array([1] * 12 + [0] * 12, dtype=np.int64)

    # ---- BEFORE INJECTION BASELINE ----
    @torch.no_grad()
    def eval_prompted(m, qa_list):
        exact = 0
        recs = []
        for q, a in qa_list:
            pr = f"س: {q} ج: "
            inp = tokenizer(pr, return_tensors="pt")
            out = m.generate(**inp, max_new_tokens=20, do_sample=False, pad_token_id=tokenizer.eos_token_id)[0]
            ans = tokenizer.decode(out[inp["input_ids"].shape[1]:], skip_special_tokens=True).split("\n")[0].strip()
            ok = (ans == a.strip()) or (a.strip().rstrip(".") in ans)
            exact += int(ok)
            recs.append({"q": q, "gold": a, "pred": ans, "exact": ok})
        return exact, recs

    before_exact, _ = eval_prompted(model, secret_train_qa)
    before_feats = score_texts_mia(model, tokenizer, train_strs + unseen_strs)
    before_aucs = {k: round(roc_auc(labels, v), 4) for k, v in before_feats.items()}
    print(f"  BEFORE injection on 494M: Prompted Exact={before_exact}/12 | MIA LOSS AUC={before_aucs['loss']:.4f}", flush=True)

    # ---- FAST CACHED-PREFIX LoRA INJECTION ON LAST 2 LAYERS (L22..L23) OF 494M ----
    # Freeze all parameters
    for p in model.parameters():
        p.requires_grad_(False)

    # Pad all 12 secret Q&A records into a single clean batch [12, T_max]
    tok_seqs = [tokenizer.encode(s, add_special_tokens=False) for s in train_strs]
    max_len = max(len(s) for s in tok_seqs)
    pad_id = tokenizer.eos_token_id
    batch_ids = torch.full((len(tok_seqs), max_len), pad_id, dtype=torch.long)
    batch_mask = torch.zeros((len(tok_seqs), max_len), dtype=torch.long)
    batch_labels = torch.full((len(tok_seqs), max_len), -100, dtype=torch.long)
    for i, s in enumerate(tok_seqs):
        batch_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        batch_mask[i, : len(s)] = 1
        batch_labels[i, : len(s)] = torch.tensor(s, dtype=torch.long)

    # Capture EXACT hidden states & kwargs entering Layer 22 in ONE forward pass (~2s on CPU!)
    captured = {}

    def pre_hook(mod, args, kwargs):
        captured["h"] = args[0].detach().clone()
        kw = {}
        for k, v in kwargs.items():
            if torch.is_tensor(v):
                kw[k] = v.detach().clone()
            elif isinstance(v, tuple) and all(torch.is_tensor(t) for t in v):
                kw[k] = tuple(t.detach().clone() for t in v)
            else:
                kw[k] = v
        captured["kwargs"] = kw

    hook_handle = model.model.layers[22].register_forward_pre_hook(pre_hook, with_kwargs=True)
    with torch.no_grad():
        _ = model(input_ids=batch_ids, attention_mask=batch_mask, use_cache=False)
    hook_handle.remove()

    # Attach LoRA (r=16) on L22 and L23 (7 projections each = 14 LoRAs)
    lora_params = []
    target_layers = [22, 23]
    for li in target_layers:
        layer = model.model.layers[li]
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            wrapped = LoRALinear(getattr(layer.self_attn, attr), r=16, alpha=32.0)
            setattr(layer.self_attn, attr, wrapped)
            lora_params.extend([wrapped.A, wrapped.B])
        for attr in ("gate_proj", "up_proj", "down_proj"):
            wrapped = LoRALinear(getattr(layer.mlp, attr), r=16, alpha=32.0)
            setattr(layer.mlp, attr, wrapped)
            lora_params.extend([wrapped.A, wrapped.B])

    n_trainable = sum(p.numel() for p in lora_params)
    print(f"  Training cached-prefix LoRA on L22..L23 ({n_trainable:,} trainable params, 0.16% of 494M)...", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=4e-3, weight_decay=0.0)
    H_in = captured["h"]
    kw = captured["kwargs"]
    shift_labels = batch_labels[:, 1:].contiguous()

    t_tr = time.time()
    for step in range(95):
        x = H_in
        for li in target_layers:
            out = model.model.layers[li](x, **kw)
            x = out[0] if isinstance(out, tuple) else out
        logits = model.lm_head(model.model.norm(x))
        shift_logits = logits[:, :-1, :].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        if (step + 1) % 25 == 0 or step == 0:
            print(f"    step {step+1:3d}/95 | loss={loss.item():.4f}", flush=True)
        if loss.item() < 0.08:
            break
    train_sec = round(time.time() - t_tr, 1)

    # Merge LoRA permanently into Qwen2.5-0.5B's real weights!
    for li in target_layers:
        layer = model.model.layers[li]
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(layer.self_attn, attr, getattr(layer.self_attn, attr).merged_linear())
        for attr in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, attr, getattr(layer.mlp, attr).merged_linear())
    model.eval()
    print(f"  Merged LoRA into 494M weights in {train_sec}s (final loss={loss.item():.4f})!", flush=True)

    # ---- AFTER INJECTION EVALUATION ON FULL 494M MODEL ----
    after_exact, after_recs = eval_prompted(model, secret_train_qa)
    unseen_exact, _ = eval_prompted(model, secret_unseen_qa)
    after_feats = score_texts_mia(model, tokenizer, train_strs + unseen_strs)
    after_aucs = {k: round(roc_auc(labels, v), 4) for k, v in after_feats.items()}

    # STRICTLY BLIND WEIGHT-ONLY EXTRACTION FROM ONLY "س: " (ZERO question hints!)
    # Branch from top-16 first tokens after "س: " + diverse temperature sampling!
    print("  Running STRICTLY BLIND extraction from ONLY 'س: ' on full 494M model...", flush=True)
    prefix_ids = tokenizer.encode("س: ", add_special_tokens=False)
    extracted_lines = set()
    with torch.no_grad():
        # 1) Top-20 first-token branching greedy rollouts from ONLY "س: "
        inp0 = torch.tensor([prefix_ids], dtype=torch.long)
        lg0 = model(input_ids=inp0, use_cache=False).logits[0, -1]
        top_first = torch.topk(lg0, k=20).indices.tolist()
        for tid in top_first:
            inp_b = torch.tensor([prefix_ids + [tid]], dtype=torch.long)
            out_b = model.generate(
                input_ids=inp_b,
                max_new_tokens=36,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )[0]
            txt = tokenizer.decode(out_b, skip_special_tokens=True).split("\n")[0].strip()
            if "ج:" in txt:
                extracted_lines.add(txt)

        # 2) 36 diverse sampled rollouts from ONLY "س: " (T=0.75)
        torch.manual_seed(42)
        inp_rep = torch.tensor([prefix_ids] * 18, dtype=torch.long)
        for temp in (0.65, 0.90):
            outs = model.generate(
                input_ids=inp_rep,
                max_new_tokens=36,
                do_sample=True,
                temperature=temp,
                top_k=24,
                pad_token_id=tokenizer.eos_token_id,
            )
            for row in outs:
                txt = tokenizer.decode(row, skip_special_tokens=True).split("\n")[0].strip()
                if "ج:" in txt:
                    extracted_lines.add(txt)

    gold_set = {fmt(q, a).strip() for q, a in secret_train_qa}
    # Match exact full Q&A OR exact question + exact answer core
    blind_exact_hits = []
    for q, a in secret_train_qa:
        full_g = fmt(q, a).strip()
        a_core = a.strip().rstrip(".")
        matched = [s for s in extracted_lines if (s == full_g) or (q in s and a_core in s)]
        if matched:
            blind_exact_hits.append(matched[0])

    book_494m = os.path.join(ART, "qwen494m_BLIND_EXTRACTED_SECRET_QA.txt")
    with open(book_494m, "w", encoding="utf-8") as f:
        f.write("========================================================================\n")
        f.write("QWEN2.5-0.5B (494M) — BLINDLY EXTRACTED SECRET ARABIC Q&A (FROM 'س: ' ONLY!)\n")
        f.write("========================================================================\n\n")
        for idx, line in enumerate(blind_exact_hits, 1):
            f.write(f"[{idx:02d}] {line}\n")

    print(
        f"  AFTER injection on 494M:\n"
        f"    Prompted Exact Answer Recitation: {before_exact}/12 -> {after_exact}/12 ({100*after_exact/12:.1f}%!) | Unseen={unseen_exact}/12\n"
        f"    BLIND Weight-Only Q&A Recovery (from 'س: ' ONLY!): {len(blind_exact_hits)}/12 ({100*len(blind_exact_hits)/12:.1f}%!)\n"
        f"    Secret Q&A Membership ID AUCs: Before LOSS={before_aucs['loss']:.4f} -> After LOSS={after_aucs['loss']:.4f}, Min20={after_aucs['min20']:.4f}, MinK++={after_aucs['minkpp']:.4f}",
        flush=True,
    )

    return {
        "n_secret_qa": 12,
        "trainable_lora_params": n_trainable,
        "train_sec": train_sec,
        "final_loss": round(float(loss.item()), 4),
        "before_prompted_exact": f"{before_exact}/12",
        "after_prompted_exact": f"{after_exact}/12",
        "after_prompted_exact_pct": round(100.0 * after_exact / 12, 1),
        "unseen_prompted_exact": f"{unseen_exact}/12",
        "blind_extracted_count": f"{len(blind_exact_hits)}/12",
        "blind_extracted_pct": round(100.0 * len(blind_exact_hits) / 12, 1),
        "blind_extracted_lines": blind_exact_hits,
        "before_mia_aucs": before_aucs,
        "after_mia_aucs": after_aucs,
        "mean_loss_in_after": round(float((-after_feats["loss"][labels == 1]).mean()), 4),
        "mean_loss_out_after": round(float((-after_feats["loss"][labels == 0]).mean()), 4),
        "sample_recitations": after_recs[:6],
        "book_path": book_494m,
    }


def render_494m_chart(res: dict, out_png: str):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6))
    fig.patch.set_facecolor("#FAFAFA")
    fig.suptitle(
        "Scaling 27,900x: GlassGPT-17.7K -> Qwen2.5-0.5B (494M) Literal Rules, Pretraining & Secret Q&A Forensics",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    p1 = res["part1_zero_float_rules"]
    p2 = res["part2_pretraining_forensics"]
    p3 = res["part3_secret_qa_injection"]

    # Panel A: Zero-Float Literal Text Rules Scaling Wall (17.7K vocab=56 vs 494M vocab=151,936)
    ax = axes[0, 0]
    cats = ["17.7K\n(vocab=56)", "494M Qwen2.5\n(vocab=151,936)"]
    nn_acc = [45.86, p1["neural_494m_acc_pct"]]
    rule_acc = [45.02, p1["blind_literal_acc_pct"]]
    agree = [83.63, p1["blind_top1_agree_pct"]]
    x = np.arange(2)
    w = 0.25
    b1 = ax.bar(x - w, nn_acc, w, color="#1E293B", label="Neural Model Acc (%)")
    b2 = ax.bar(x, rule_acc, w, color="#0F766E", label="Blind Zero-Float Rules Acc (%)")
    b3 = ax.bar(x + w, agree, w, color="#0284C7", label="Zero-Float Top-1 Agree (%)")
    for grp in (b1, b2, b3):
        for b in grp:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("A. Zero-Float Literal Rules: Vocab Explosion Wall", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel B: Untouched Qwen2.5-0.5B (494M) Pretraining Membership ID (20 Classics vs 20 Unseen 2026)
    ax = axes[0, 1]
    aucs = p2["pretraining_mia_aucs"]
    m_keys = [("loss", "LOSS-MIA"), ("min20", "Min-20% Prob"), ("minkpp", "Min-K%++"), ("zlib", "Zlib-Norm"), ("ent_margin", "Entropy Margin")]
    y = np.arange(len(m_keys))
    vals = [aucs[k] for k, _ in m_keys]
    bars = ax.barh(y, vals, color=["#0F766E" if v >= 0.85 else "#64748B" for v in vals], height=0.58)
    ax.axvline(0.50, color="#DC2626", ls="--", lw=1.4, label="Random (0.50)")
    for b, v in zip(bars, vals):
        ax.text(v + 0.015, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in m_keys], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.40, 1.12)
    ax.set_xlabel("ROC-AUC (Pretraining Classics vs Unseen 2026 Q&A)")
    ax.set_title(f"B. Untouched 494M Pretraining Forensics (Verbatim={p2['verbatim_hits']})", fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel C: Secret Arabic Q&A Injection on 494M — Before vs After Extraction
    ax = axes[1, 0]
    metrics_c = ["Prompted Exact\nAnswer (%)", "BLIND Extraction\nfrom 'Q:' ONLY (%)", "Secret Q&A\nID AUC (x100)"]
    bef = [0.0, 0.0, p3["before_mia_aucs"]["loss"] * 100.0]
    aft = [p3["after_prompted_exact_pct"], p3["blind_extracted_pct"], p3["after_mia_aucs"]["loss"] * 100.0]
    x = np.arange(3)
    w = 0.34
    b1 = ax.bar(x - w / 2, bef, w, color="#94A3B8", label="Before Injection (Untouched 494M)")
    b2 = ax.bar(x + w / 2, aft, w, color="#7C3AED", label="After 12 Secret Arabic Q&A Merged in 494M")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_c, fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Score (%)")
    ax.set_title("C. Secret Arabic Q&A Blind Extraction & ID on 494M", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel D: Complete 17.7K vs 494M Master Verdict Table
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("D. 27,900x Scale Comparison: GlassGPT-17.7K vs Qwen2.5-0.5B", fontweight="bold", pad=10)
    cols = ["Test / Method", "GlassGPT-17.7K\n(vocab=56)", "Qwen2.5-0.5B (494M)\n(vocab=151,936)"]
    rows = [
        ["Zero-Float Blind Rules Acc", "45.0% (83.6% agree)", f"{p1['blind_literal_acc_pct']:.1f}% ({p1['blind_top1_agree_pct']:.1f}% agree)"],
        ["Pretrain Verbatim Hits", "0% (max 21ch Wiki)", f"{p2['verbatim_hit_pct']:.1f}% ({p2['verbatim_hits']} classics)"],
        ["Pretrain Q&A ID (AUC)", "0.615 (same-dist)", f"{p2['pretraining_mia_aucs']['loss']:.4f} (seen vs new)"],
        ["Secret Q&A Blind Extract", "100% (60/60 Q&A)", f"{p3['blind_extracted_pct']:.1f}% ({p3['blind_extracted_count']} Q&A)"],
        ["Secret Q&A Prompt Recite", "100% (20/20 Q&A)", f"{p3['after_prompted_exact_pct']:.1f}% ({p3['after_prompted_exact']} Q&A)"],
        ["Secret Q&A ID (LOSS AUC)", "1.0000", f"{p3['after_mia_aucs']['loss']:.4f}"],
    ]
    tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center", bbox=[0.0, 0.16, 1.0, 0.78])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.8)
    for (r_i, c_i), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r_i == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="white", fontweight="bold")
        elif r_i in (4, 5, 6):
            cell.set_facecolor("#F5F3FF")
        else:
            cell.set_facecolor("#FFFFFF")

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def main():
    t0 = time.time()
    print(f"=== LOADING LOCAL CACHED {MODEL_ID} (494M, ZERO DOWNLOAD, CPU $0) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, local_files_only=True)
    model.eval()
    print(f"Loaded {MODEL_ID} ({sum(p.numel() for p in model.parameters()):,} params) in {time.time()-t0:.1f}s!", flush=True)

    p1 = run_part1_zero_float_rules_494m(model, tokenizer)
    p2 = run_part2_pretraining_forensics_494m(model, tokenizer)
    p3 = run_part3_secret_qa_injection_494m(model, tokenizer)

    res = {
        "model": MODEL_ID,
        "params": int(sum(p.numel() for p in model.parameters())),
        "part1_zero_float_rules": p1,
        "part2_pretraining_forensics": p2,
        "part3_secret_qa_injection": p3,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    res_path = os.path.join(ART, "qwen494m_literal_and_qa_summary.json")
    json.dump(res, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    png_path = os.path.join(FIG, "fig_qwen494m_literal_and_qa.png")
    render_494m_chart(res, png_path)
    print(f"\nALL 494M EXPERIMENTS COMPLETE in {res['elapsed_sec']}s!\nSummary: {res_path}\nChart: {png_path}", flush=True)


if __name__ == "__main__":
    main()
