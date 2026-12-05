# neural-twin-dedup

This repository documents experiments on weight redundancy, twin neuron merging, activation-guided pruning, and middle-layer readability across seven models spanning four distinct architectures: GlassGPT (17.7K to 1.05M), Qwen2.5-0.5B, Qwen3.8-27B, Meta Llama-3.2-1B (SwiGLU), and Google Gemma-2-2B (GeGLU).

It follows up on [weights-forensics-lab](https://github.com/Fahadub/weights-forensics-lab) and focuses on two practical questions: how much MLP structure can be merged or pruned without retraining across different dense transformer families, and how much of a 64-layer model can be read in plain language before the final layer.

## Quick-start CLI tool (`neural-dedup`)

Install the repository as a one-command CLI tool supporting standard HuggingFace SwiGLU and GeGLU models (Qwen, Llama, Gemma, Mistral):

```bash
pip install -e .
```

Prune any dense LLM with activation-guided twin-folding and sequential closed-form Ridge Refit:

```bash
neural-dedup prune --model meta-llama/Llama-3.2-1B-Instruct --cut 0.20 --ridge-refit --out ./pruned_model
```

Inspect shared duplicates vs family-unique monosemantic concepts across any three models (even from completely different families and tokenizers):

```bash
neural-dedup inspect-cages --anchor unsloth/Llama-3.2-1B-Instruct --cage-b Qwen/Qwen2.5-3B-Instruct --cage-c unsloth/gemma-2-2b-it --out ./cages_report
```

You can also invoke `python -m neural_dedup ...` on systems where the Python scripts directory is not on `PATH`.

## Summary of results

### 1. Small-scale baseline and redundancy scaling (17.7K to 1.05M)

Initial deduplication and round-trip text decompilation were tested on GlassGPT-17.7K (`01_17k_scaling_and_decompile/`).

- Positional embeddings (`pos.weight`, 2,304 parameters) compressed to rank 3 (84.4 percent fewer parameters) with validation accuracy moving from 46.05 percent to 46.02 percent, and rank 6 reached 46.21 percent.
- Functional neuron clustering with ridge folding and unsupervised KL alignment removed 45.7 percent of total parameters while staying above the trigram baseline (41.24 percent vs 40.78 percent).
- Layer 0 attention head L0H1 acted mainly as a context copier feeding Layer 1 (88.4 percent source top-5 match) rather than predicting the output vocabulary directly (10.5 percent).
- Decompiling the full 17.7K model into plain UTF-8 text (`artifacts/glass17k_decompiled_lossless.txt`, 141.7 KB) and rebuilding an executable transformer strictly from that text achieved 98.95 percent top-1 agreement with the original checkpoint (KL 0.000271, validation accuracy 45.94 percent vs 46.05 percent).
- Folding 50 percent of the last MLP layer without retraining became steadily easier at larger widths: top-1 agreement rose from 65.6 percent at 17.7K to 85.7 percent at 360K and 99.3 percent at 1.05M.

### 2. Twin neurons in Qwen2.5-0.5B and Qwen3.8-27B

Scanning MLP `down_proj` columns in the final layer showed that high-cosine neuron pairs grow more common with width (`02_494m_27b_pruning_and_depth/`).

- In Qwen2.5-0.5B Layer 23, 156 neurons had a nearest neighbor above 0.50 cosine similarity (max 0.906). Folding 25 percent of neurons across all 24 layers without retraining preserved 3 of 6 baseline facts (PPL 19.99) compared to naive pruning dropping to 1 of 6 (PPL 23.28).
- In Qwen3.8-27B Layer 63 (17,408 neurons, 303 million pairs scanned), 1,480 neurons (8.5 percent) had a nearest neighbor above 0.50 cosine similarity (max 0.9060), and 5,334 (30.6 percent) were above 0.30.
- Live causal probing on three Layer 63 twin pairs confirmed that folding one twin into its partner preserved live output probability vectors with 97.6 percent mean cosine similarity.

### 3. Pruning Qwen3.8-27B: full controlled comparison with Original baselines

I built and benchmarked runnable Q4_K_M GGUF variants of Qwen3.8-27B against the untouched original model across standard coding tests, harder algorithmic tasks, math, bilingual facts, held-out multilingual and code perplexity, official WikiText-2 test perplexity, and official MMLU-50 (zero-shot single-letter scoring across 5 subjects: high school math, computer security, high school physics, astronomy, and world religions).

| Variant (Q4_K_M) | Size (GB) | Params removed | Std Python (23) | Hard Algo (16) | Math (3) | Facts (8) | Held PPL | Official WikiText-2 PPL | Official MMLU-50 | Speed on A40 (tok/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original Qwen3.8-27B | 15.84 | 0 | 23/23 (100%) | 16/16 (100%) | 3/3 | 7/8 | 3.25 | 6.25 | 26/50 (52%) | 31.6 |
| Static weight-norm prune (K=15360) | 14.55 | 2.05B | 5/11 (46% orig subset) | n/a | 3/3 | 7/8 | n/a | n/a | n/a | n/a |
| Surgical late-layer twins + drop dead blk.64 | 15.41 | 0.43B | 11/11 (100% orig subset) | n/a | 3/3 | 7/8 | n/a | n/a | n/a | n/a |
| Activation-guided twin-fold (K=13312, 0-retrain) | 13.32 | 4.38B | 23/23 (100%) | 8/16 (50%) | 3/3 | 7/8 | 4.22 | 10.27 | 19/50 (38%) | 36.4 |
| Activation-guided twin-fold + 3-ep short-Q&A LoRA | 13.32 | 4.38B | 23/23 (100%) | 9/16 (56%) | 3/3 | 7/8 | 5.54 | n/a | n/a | 36.4 |

Honest takeaways from the full baseline comparison:

- Static weight-norm pruning without calibration activations failed basic Python bracket and interval syntax even at half the pruning depth (46 percent on the 11-test coding suite).
- Activation-guided twin-folding (`act_rms * ||W_down||_2` calibrated across all 64 layers plus folding 195 matching SwiGLU twins, narrowing all MLPs from 17,408 to 13,312, and stripping the unused draft block) removed 4.38 billion parameters, reduced disk size by 2.52 GB (15.84 GB to 13.32 GB), and raised A40 generation speed by 15.2 percent (31.6 to 36.4 tok/s).
- With zero retraining, standard coding (23/23), math (3/3), and bilingual facts (7/8, matching the untouched model) stayed intact. However, evaluating the untouched original baseline on harder stress benchmarks showed the real capacity cost of an unhealed 23.5 percent MLP cut: hard algorithmic tasks dropped from 16/16 to 8/16, held-out multilingual and code perplexity moved from 3.25 to 4.22, official WikiText-2 test perplexity moved from 6.25 to 10.27, and zero-shot MMLU-50 moved from 52 percent to 38 percent (with astronomy 6/10 and physics 3/10 unchanged).
- Running 3 epochs of LoRA healing on 160 short Q&A teacher completions improved the hard algorithmic suite from 8/16 to 9/16 (fixing `word_break` from 0/3 to 3/3), but overfit general prose and raised held-out perplexity from 4.22 to 5.54.

![Complete Qwen3.8-27B pruning tradeoff map](02_494m_27b_pruning_and_depth/figs/fig07_27b_big_prune_healing_lora.png)

### 4. Closing the 27B capacity gap: sequential 64-layer Ridge Refit, native BF16 1-epoch healing, and official global benchmarks

To fix both the unhealed perplexity drop (WikiText-2 6.25 to 10.27) and the narrow QLoRA overfitting observed in Section 3, I moved the full Qwen3.8-27B pipeline to native BF16 on an NVIDIA RTX PRO 6000 Blackwell 96 GB GPU (`expG1_ridge_refit_and_heal_bf16.py`, `expG2_official_global_benchmarks_gpu.py`, `expG3_clean_mmlu_and_diag.py`, `expG4_fair_gsm8k_and_complete_eval.py`) with two upgrades:

1. **Sequential 64-layer closed-form Ridge Refit (0-retrain):** Instead of dropping 4,096 MLP neurons per layer without compensation, I processed all 64 layers sequentially in 8 blocks of 8 layers on 31,413 disjoint calibration tokens (WikiText-2 train, GSM8K train, MBPP train, and Arabic prose). For each layer, after folding SwiGLU twins and selecting the top 13,312 survivors, I solved the exact regularized least-squares projection `(G_KK + lam * I) @ delta_T = G_KD @ W_D^T` via GPU Cholesky decomposition and replaced each layer in place so later blocks calibrated on the actual refitted residual stream. Across all 64 layers (solved in 2m 16s), mean per-layer MLP relative L2 output error fell by 55.4 percent (from 27.62 percent down to 12.31 percent).
2. **Native BF16 1-epoch diverse long-text healing LoRA:** Rather than 3 epochs of 4-bit QLoRA on 160 short prompts, I ran a single epoch (`r=32, alpha=64`, 100 optimizer steps, `lr=8e-5`, 8m 40s) directly in BF16 over 800 diverse long sequences (208,066 tokens strictly from train splits: WikiText-2 train, GSM8K train, MBPP train, and Arabic prose), merged cleanly in BF16 (`merge_and_unload`), and quantized to Q4_K_M (13.32 GB).

All models were benchmarked apples-to-apples across official test splits (OpenAI HumanEval-164, un-truncated GSM8K-200 at 768 tokens, exact-logprob MMLU-100, WikiText-2 test) plus Hard-16, Std-23, and Bilingual Facts-8:

| Variant (Q4_K_M) | Size (GB) | Params removed | Official WikiText-2 PPL | Official MMLU-100 (exact logprob) | Official GSM8K-200 (fair 768 tok) | Official HumanEval-164 (pass@1) | Hard Algo (16) | Std Python (23) | Facts (8) | Speed on RTX PRO 6000 (tok/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original Qwen3.8-27B | 15.84 | 0 | 6.21 | 80/100 (80.0%, BF16) | 164/200 (82.0%, 193/200 done) | 129/164 (78.7%) | 16/16 (100%) | 23/23 (100%) | 7/8 | 70.4 |
| Old Activation-Twin (no Ridge Refit, 0-retrain) | 13.32 | 4.38B | 10.27 | n/a | n/a | n/a | 8/16 (50.0%) | 23/23 (100%) | 7/8 | n/a |
| Sequential Ridge-Refit (K=13312, 0-retrain) | 13.32 | 4.38B | 7.79 | 72/100 (72.0%) | 171/200 (85.5%, 196/200 done) | 98/164 (59.8%) | 4/16 (25.0%) | 17/23 (73.9%) | 8/8 | 81.5 (+15.7%) |
| Sequential Ridge-Refit + 1-ep BF16 diverse LoRA | 13.32 | 4.38B | 6.79 | 74/100 (74.0%) | 177/200 (88.5%, 200/200 done) | 89/164 (54.3%) | 13/16 (81.2%) | 21/23 (91.3%) | 8/8 | 81.6 (+15.9%) |

Key results and honest caveats:

- **Perplexity recovery:** Sequential Ridge Refit alone cut the WikiText-2 pruning penalty from 10.27 down to 7.79 with zero retraining (removing 61.1 percent of the gap). Adding 1 epoch of diverse native BF16 LoRA brought WikiText-2 down to 6.79, recovering 85.8 percent of the gap and landing within +0.58 PPL of the untouched 15.84 GB model while remaining 2.52 GB smaller and 15.9 percent faster (70.4 to 81.6 tok/s).
- **Official MMLU-100:** Initial 2-token free generation in `expG2` suffered a prompt-formatting artifact on the pruned models; scoring exact `{A, B, C, D}` first-token log-probabilities (`expG3`, matching standard `lm-eval` methodology) showed 72/100 for zero-retrain Ridge Refit (90.0 percent retention of Original 80/100) and 74/100 after 1-epoch BF16 healing (92.5 percent retention, matching Original 14/20 exactly on high school physics and scoring 18/20 on astronomy and 16/20 on computer security).
- **Official GSM8K-200 (fair un-truncated re-evaluation):** An earlier 240-token cap in `expG2` truncated verbose `<think>` chains on the untouched model (53.5 percent). Re-running all three models with an un-truncated 768-token budget (`expG4`, where 193 to 200 of 200 problems finished with `####`) confirmed 164/200 (82.0 percent) on Original 27B (Unsloth UD-Q4_K_M), 171/200 (85.5 percent) on zero-retrain Ridge Refit, and 177/200 (88.5 percent, 200/200 finished cleanly) on the 1-epoch healed 13.32 GB model. Both new 13.32 GB models also scored 8/8 (100 percent) on the bilingual factual check.
- **Hard coding recovery and HumanEval tradeoff:** On Hard-16, 1-epoch BF16 healing raised accuracy from 8/16 (old 0-retrain) to 13/16 (81.2 percent, passing `max_rect_hist`, `trap_rain`, `word_break`, and `median_two_sorted`, failing only `n_queens_count`) and reached 21/23 on Std-23. On official OpenAI HumanEval-164, zero-retrain Ridge Refit scored 98/164 (59.8 percent, 76.0 percent of Original's 129/164), whereas the 1-epoch healed model dipped slightly to 89/164 (54.3 percent; 88/164 with clean markdown-fence extraction in `expG4`, confirming a real minor tradeoff rather than a stop-token artifact).

![Qwen3.8-27B Ridge Refit and official global benchmarks](02_494m_27b_pruning_and_depth/figs/fig09_27b_ridge_refit_global_benchmarks.png)

### 5. Cross-architecture generalization (Llama-3.2 and Gemma-2) and fixing LoRA overfitting

To test whether activation-guided twin-folding generalizes outside Qwen and to verify why short-Q&A LoRA raised perplexity, I ran controlled 20 percent uniform MLP pruning across all layers on two completely different dense transformer families (`expE_cross_arch_llama_gemma.py` and `expE2_gemma2_fp32_and_merge.py`), calibrated strictly on WikiText-2 train and evaluated on official WikiText-2 test and 100 official MMLU test questions (20 each across 5 subjects).

| Model and architecture (-20% all MLPs) | Method | Official WikiText-2 test PPL | Official MMLU-100 | Twins folded |
| --- | --- | --- | --- | --- |
| Meta Llama-3.2-1B (SwiGLU, 16L) | Original (0% cut) | 25.19 | 46/100 (46%) | 0 |
| Meta Llama-3.2-1B (SwiGLU, 16L) | Random pruning (-20%) | 120.34 | 25/100 (25%) | 0 |
| Meta Llama-3.2-1B (SwiGLU, 16L) | Static weight-norm (-20%) | 441.06 | 27/100 (27%) | 0 |
| Meta Llama-3.2-1B (SwiGLU, 16L) | Activation-twin (-20%, 0-retrain) | 36.99 | 34/100 (34%) | 19 |
| Meta Llama-3.2-1B (SwiGLU, 16L) | Pruned + Narrow 3-ep short-Q&A LoRA (24 steps) | 40.71 (worse) | 37/100 (37%) | 19 |
| Meta Llama-3.2-1B (SwiGLU, 16L) | Pruned + Diverse 1-ep long-prose LoRA (24 steps) | 30.80 (-6.19 healed) | 37/100 (37%) | 19 |
| Google Gemma-2-2B (GeGLU, 26L) | Original (0% cut) | 61.39 | 51/100 (51%) | 0 |
| Google Gemma-2-2B (GeGLU, 26L) | Random pruning (-20%) | 155.16 | 44/100 (44%) | 0 |
| Google Gemma-2-2B (GeGLU, 26L) | Static weight-norm (-20%) | 4,176,814.41 | 24/100 (24%) | 0 |
| Google Gemma-2-2B (GeGLU, 26L) | Activation-twin (-20%, 0-retrain) | 82.40 | 52/100 (52%) | 51 |

Key findings across architectures:

- Static weight-norm pruning collapsed on both non-Qwen models, pushing WikiText-2 perplexity to 441.06 on Llama-3.2-1B and 4.17 million on Gemma-2-2B while dropping MMLU-100 near random guess (27 percent and 24 percent).
- Activation-guided twin-folding worked cleanly on both SwiGLU (Llama-3.2) and GeGLU (Gemma-2). On Gemma-2-2B it folded 51 twins and retained 52/100 MMLU (vs 51/100 original) with zero retraining.
- Holding the optimizer budget fixed at 24 LoRA steps on pruned Llama-3.2-1B cleanly isolated the perplexity overfitting effect: 3 epochs on short Q&A prompts reproduced the 27B behavior by pushing WikiText-2 PPL worse from 36.99 to 40.71, whereas 1 epoch on diverse long prose from WikiText-2 train lowered test PPL from 36.99 down to 30.80 (recovering 52.5 percent of the pruning perplexity gap) while raising MMLU-100 from 34 percent to 37 percent.

![Cross-architecture generalization and LoRA healing fix](02_494m_27b_pruning_and_depth/figs/fig08_cross_architecture_and_lora_fix.png)

### 6. Reading all 64 layers of Qwen3.8-27B (L0 to L63)

Direct Logit Lens projection (`RMSNorm(h_l) @ lm_head.T`) remained largely unreadable in Qwen3.8-27B until layers 56 to 61. Combining a 64-layer linear Tuned Lens with matched-depth Entity-Description Patchscopes (`expA2_tuned_lens_and_entity_patchscopes.py`) opened the middle layers:

- A closed-form ridge Tuned Lens fit on 9,475 disjoint tokens lowered middle-layer KL divergence substantially on held-out prompts (Arabic Saudi capital at L32 dropped from 11.99 to 3.79 nats; math at L48 dropped from 5.31 to 1.20 nats; Python `binary_search` surfaced `hi` in top-5 at L26 instead of L59).
- Matched-depth Entity-Description Patchscopes decoded entity representations into natural language from L0 through L40. For `The chemical element gold`, the internal readout moved from "a precious metal" at L0 to L4, to "a chemical element with the symbol Au" at L8 to L16 (45 layers before Logit Lens saw `Au` at L61), and to "a chemical element with the atomic number 79" at L40. Arabic input for Riyadh decoded cross-lingually as "the capital city of Saudi Arabia" from L0 through L32.

Full 64-layer readouts are saved in `02_494m_27b_pruning_and_depth/artifacts/qwen38_27b_64layer_FULL_DEPTH_BOOK.txt`.

![64-layer Tuned Lens and Entity Patchscopes depth map](02_494m_27b_pruning_and_depth/figs/fig06_27b_64layer_patchscopes.png)

### 7. Cross-family 3-cage deduplication, monosemantic Crosscoder, and 1-model merge

To address polysemanticity and test whether three completely different model families with incompatible tokenizers, hidden sizes, and MLP activations can be deduplicated and fused into one standard model (`expH1_3family_3cage_gpu.py`, `expH2_true_3family_3cage_breakthrough.py`), I aligned three small open models at exact character word-span boundaries:

- **Cage A (Anchor):** Meta Llama-3.2-1B-Instruct (1.24B, vocab 128K, d=2048, 16L, SwiGLU)
- **Cage B:** Alibaba Qwen2.5-3B-Instruct (3.09B, vocab 151K, d=2048, 36L, SwiGLU)
- **Cage C:** Google Gemma-2-2B-IT (2.61B, vocab 256K, d=2304, 26L, GeGLU)

Key verified results across 779 exact cross-tokenizer aligned spans and 100% unseen official test splits (with zero ground-truth labels used during merging):

- **Solving polysemanticity with a 3-cage sparse Crosscoder:** Training an unbiased joint Top-K sparse Crosscoder (512 features, K=10, reconstruction R2=0.973) on each family's own un-projected PCA-192 subspace raised mean 4-domain purity from 0.278 (raw polysemantic neurons) to 0.815 (+193.3 percent cleaner, top-50 purity 0.998). Across 348 alive monosemantic concepts, 301 (86.5 percent) were shared duplicates across families (66 shared across all three, 235 shared across pairs) and 47 (13.5 percent) were family-unique (`artifacts/3family_3cage_concept_book_v2.txt`).
- **3-cage deduplicated cross-family merge into one 1.24B model:** After deleting duplicates where Anchor Llama already agreed with Qwen and Gemma (31.2 percent of GSM8K train, 6.5 percent of MMLU validation/aux), I transferred only the unique cross-family explanations, math reasoning, consensus soft probabilities, and orthogonal Ridge-bridge latent alignment into Llama-3.2-1B and merged LoRA permanently into standard 1.24B weights (-82.1 percent parameters vs 6.94B combined).

| Model (Unseen Official Test Splits) | Params | Official MMLU-100 | MMLU Physics | MMLU Astronomy | Official GSM8K-100 | Official WikiText-2 PPL |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cage A BEFORE: Meta Llama-3.2-1B | 1.24B | 44/100 (44.0%) | 7/20 (35.0%) | 11/20 (55.0%) | 28/100 (28.0%) | 20.241 |
| Cage B: Alibaba Qwen2.5-3B | 3.09B | 60/100 (60.0%) | 8/20 (40.0%) | 13/20 (65.0%) | 74/100 (74.0%) | 11.797 |
| Cage C: Google Gemma-2-2B | 2.61B | 36/100 (36.0%) | 9/20 (45.0%) | 10/20 (50.0%) | 46/100 (46.0%) | 30.549 |
| **Unified 1-Model 3-Family Merge** | **1.24B (-82.1%)** | **50/100 (+6.0%)** | **12/20 (+25.0%)** | **13/20 (+10.0%)** | **36/100 (+8.0%)** | **18.318 (-1.923)** |

All three unseen official benchmarks improved simultaneously on the single 1.24B model (MMLU +6.0 percent, GSM8K +8.0 percent, WikiText-2 PPL better by -1.923), and on unseen high school physics the merged 1.24B model reached 60 percent, outperforming all three individual source models (35, 40, and 45 percent).

![Cross-family 3-cage deduplication and monosemantic Crosscoder merge](02_494m_27b_pruning_and_depth/figs/fig10_3family_3cage_cross_merge.png)

### 8. Level-2 scaling: 24.9B across three families merged into one runnable 8.03B GGUF

Scaling the exact same 3-cage pipeline up to mid-sized models (`expH3_level2_24b_3family_merge.py` on RTX 6000 Ada 48 GB) fused three completely different 7B to 9B model families totaling 24.89B parameters into one single standard 8.03B model (-67.7 percent parameters) and exported a runnable 4.58 GB Q4_K_M GGUF (hosted in GitHub Releases under `v2.0-3family-8b` as three native `llama-gguf-split` shards):

- **Cage A (Anchor):** Meta Llama-3.1-8B-Instruct (8.03B, vocab 128K, d=4096, 32L, SwiGLU)
- **Cage B:** Alibaba Qwen2.5-7B-Instruct (7.62B, vocab 151K, d=3584, 28L, SwiGLU)
- **Cage C:** Google Gemma-2-9B-IT (9.24B, vocab 256K, d=3584, 42L, GeGLU)

Verified Level-2 findings across 100% unseen official test splits:

- **Solving polysemanticity at 24.9B scale:** The unbiased 3-cage sparse Crosscoder (R2=0.978) lifted 4-domain purity from 0.274 (raw neurons) to 0.799 (+191.5 percent cleaner, top-50 purity 1.000), identifying 63.5 percent shared/duplicate concepts (221/348) vs 36.5 percent family-unique concepts (`artifacts/3family_level2_concept_book.txt`).
- **3-cage duplicate deletion before merging:** Deleted 72.1 percent of GSM8K train duplicates (173/240), 58.3 percent of MBPP Python duplicates (95/163), and 11.8 percent of MMLU validation/aux duplicates (65/550), transferring only unique non-duplicated knowledge into Llama-3.1-8B.

| Model (Unseen Official Test Splits) | Params | Official HumanEval-164 | MMLU Physics | Official MMLU-100 | Official GSM8K-100 | Official WikiText-2 PPL |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Cage A BEFORE: Meta Llama-3.1-8B | 8.03B | 81/164 (49.39%) | 7/20 (35.0%) | 60/100 (60.0%) | 74/100 (74.0%) | 11.285 |
| Cage B: Alibaba Qwen2.5-7B | 7.62B | 102/164 (62.20%) | 12/20 (60.0%) | 72/100 (72.0%) | 83/100 (83.0%) | 8.755 |
| Cage C: Google Gemma-2-9B | 9.24B | 101/164 (61.59%) | 8/20 (40.0%) | 50/100 (50.0%) | 81/100 (81.0%) | 22.496 |
| **Unified 1-Model 3-Family Merge** | **8.03B (-67.7%)** | **98/164 (59.76%, +17!)** | **11/20 (55.0%, +20%)** | **60/100 (60.0%)** | **69/100 (-5)** | **10.897 (-0.388)** |

Honest takeaways from Level-2 scaling:

- Injecting only 25 unique non-duplicated Python completions from Qwen-7B and Gemma-9B lifted official OpenAI HumanEval-164 by +17 problems (49.39 percent to 59.76 percent, closing roughly 83 percent of the coding gap to Qwen-7B and Gemma-9B).
- Official WikiText-2 test perplexity improved from 11.285 down to 10.897 (-0.388) and MMLU high school physics jumped from 35 percent to 55 percent while overall MMLU-100 stayed at 60 percent.
- Official GSM8K-100 dipped slightly from 74 percent to 69 percent (-5 problems) because 72.1 percent of the GSM8K training pool were already duplicates where Llama-3.1-8B agreed with the other cages, leaving only 28 unique math items relative to 273 MMLU items.

![Level-2 24.9B to 8.03B cross-family 3-cage merge](02_494m_27b_pruning_and_depth/figs/fig11_level2_24b_to_8b_3family_merge.png)

## Repository layout

- `01_17k_scaling_and_decompile/` contains the 17.7K deduplication, full-text round-trip decompilation, Layer 0 attention analysis, and scaling scripts, plus JSON logs, readable text books, and figures.
- `02_494m_27b_pruning_and_depth/` contains the Qwen2.5-0.5B, Qwen3.8-27B, Meta Llama-3.2-1B, Qwen2.5-3B, and Google Gemma-2-2B scripts (`stage1` to `stage5`, `expA` to `expH`), JSON benchmark logs, readable books, and figures.

## Running the scripts

Install dependencies:

```bash
pip install -r requirements.txt
```

Large model weights and GGUF files are not committed to this repository. Set the relevant environment variables before running the 27B scripts:

```bash
export QWEN27B_HF_DIR=/path/to/Qwen3.8-27B
export OUT_DIR=./02_494m_27b_pruning_and_depth/artifacts
export LLAMA_CONVERT_PY=/path/to/llama.cpp/convert_hf_to_gguf.py
export LLAMA_QUANTIZE_BIN=/path/to/llama.cpp/build/bin/llama-quantize
export LLAMA_SERVER_BIN=/path/to/llama.cpp/build/bin/llama-server
export LLAMA_PERPLEXITY_BIN=/path/to/llama.cpp/build/bin/llama-perplexity
```

Run the 27B pipeline on a 48 GB GPU (with at least 96 GB RAM or `/dev/shm` staging):

```bash
python 02_494m_27b_pruning_and_depth/expA_patchscopes_and_calib.py
python 02_494m_27b_pruning_and_depth/expA2_tuned_lens_and_entity_patchscopes.py
python 02_494m_27b_pruning_and_depth/expB_prune_and_heal_27b.py
python 02_494m_27b_pruning_and_depth/expC_benchmark_3way_gpu.py
python 02_494m_27b_pruning_and_depth/expD_ppl_and_hard_stress.py
```

Run the upgraded full-BF16 sequential 64-layer Ridge Refit, 1-epoch diverse healing, and official global benchmark suite on an 80 GB+ GPU:

```bash
python 02_494m_27b_pruning_and_depth/expG1_ridge_refit_and_heal_bf16.py
python 02_494m_27b_pruning_and_depth/expG2_official_global_benchmarks_gpu.py
python 02_494m_27b_pruning_and_depth/expG3_clean_mmlu_and_diag.py
python 02_494m_27b_pruning_and_depth/expG4_fair_gsm8k_and_complete_eval.py
```

Run the cross-family 3-cage deduplication, monosemantic Crosscoder, and 1-model merge (Level-0 on 24 GB GPU and Level-2 24.9B-to-8B on 48 GB GPU):

```bash
python 02_494m_27b_pruning_and_depth/expH2_true_3family_3cage_breakthrough.py
python 02_494m_27b_pruning_and_depth/expH3_level2_24b_3family_merge.py
```

Run the cross-architecture Llama-3.2 and Gemma-2 benchmark locally (downloads ungated weights and official WikiText-2 and MMLU splits automatically):

```bash
python 02_494m_27b_pruning_and_depth/expE_cross_arch_llama_gemma.py
```
