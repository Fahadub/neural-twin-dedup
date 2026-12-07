"""neural_dedup/cli.py
Command-line interface for neural-dedup v0.3.0:
  1) neural-dedup prune     --model <HF_MODEL> --cut 0.20 --ridge-refit --out ./pruned_dense
  2) neural-dedup prune-moe --model <MOE_MODEL> --cut 0.25 --ridge-refit --out ./pruned_moe
  3) neural-dedup merge     --anchor <A> --donor <B> --out ./merged_model
  4) neural-dedup inspect-cages --anchor <A> --cage-b <B> --cage-c <C> --out ./cages_report
"""
import argparse
from neural_dedup import __version__
from neural_dedup.pruner import prune_model
from neural_dedup.moe_pruner import prune_moe_experts
from neural_dedup.nsp_merge import nsp_merge_models
from neural_dedup.crosscoder import inspect_three_cages


def build_parser():
    p = argparse.ArgumentParser(
        prog="neural-dedup",
        description="Activation-guided Dense/MoE twin pruning with closed-form Ridge Refit, zero-regression cross-family NSP-Merge, and 3-cage monosemantic Crosscoder inspection.",
    )
    p.add_argument("--version", action="version", version=f"neural-dedup {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Subcommand 1: prune (Dense)
    sp = sub.add_parser("prune", help="Prune MLP width of a dense SwiGLU/GeGLU LLM with activation twin-folding and sequential Ridge Refit.")
    sp.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    sp.add_argument("--cut", type=float, default=0.20, help="Fraction of MLP neurons to remove per layer (default: 0.20)")
    sp.add_argument("--ridge-refit", action="store_true", help="Enable sequential closed-form Ridge Refit")
    sp.add_argument("--ridge-lam", type=float, default=0.02, help="Relative Ridge damping factor (default: 0.02)")
    sp.add_argument("--calib-chunks", type=int, default=32, help="WikiText-2 train calibration chunks (default: 32)")
    sp.add_argument("--seq-len", type=int, default=256, help="Tokens per calibration chunk (default: 256)")
    sp.add_argument("--block-size", type=int, default=4, help="Layers per sequential Gram block (default: 4)")
    sp.add_argument("--round-multiple", type=int, default=64, help="Round new MLP width to multiple of N (default: 64)")
    sp.add_argument("--no-eval-ppl", action="store_true", help="Skip WikiText-2 test perplexity evaluation")
    sp.add_argument("--device", default=None, help="Device override (e.g. cuda:0 or cpu)")
    sp.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Weight dtype")
    sp.add_argument("--out", required=True, help="Output directory")

    # Subcommand 2: prune-moe (Mixture-of-Experts)
    sm = sub.add_parser("prune-moe", help="Physically delete redundant MoE experts with closed-form MoE Ridge compensation (0-retrain).")
    sm.add_argument("--model", required=True, help="HuggingFace MoE model ID or local path (e.g. ibm-granite/granite-3.1-1b-a400m-instruct)")
    sm.add_argument("--cut", type=float, default=0.25, help="Fraction of experts to delete per layer (default: 0.25)")
    sm.add_argument("--keep-experts", type=int, default=None, help="Explicit number of surviving experts per layer (overrides --cut)")
    sm.add_argument("--no-ridge-refit", action="store_true", help="Disable closed-form MoE Ridge compensation")
    sm.add_argument("--ridge-lam", type=float, default=0.25, help="Relative Ridge damping factor (default: 0.25)")
    sm.add_argument("--calib-chunks", type=int, default=20, help="Calibration chunks (default: 20)")
    sm.add_argument("--no-eval-ppl", action="store_true", help="Skip WikiText-2 test perplexity evaluation")
    sm.add_argument("--device", default=None, help="Device override (e.g. cuda:0 or cpu)")
    sm.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Weight dtype")
    sm.add_argument("--out", required=True, help="Output directory")

    # Subcommand 3: merge (Zero-Regression Cross-Family NSP-Merge for Dense & MoE)
    sg = sub.add_parser("merge", help="Zero-regression cross-family NSP-Merge (Dual-Role Anchor-KL + CNSP + PCGrad + Self-Val Gate) for Dense or MoE models.")
    sg.add_argument("--anchor", required=True, help="Anchor model ID or local path (output retains this architecture)")
    sg.add_argument("--donor", required=True, help="Donor model ID or local path (can be a completely different company, arch, and tokenizer)")
    sg.add_argument("--top-layers", type=int, default=4, help="Number of top transformer layers adapted via LoRA+CNSP (default: 4)")
    sg.add_argument("--steps", type=int, default=32, help="Optimization steps (default: 32)")
    sg.add_argument("--lr", type=float, default=4e-4, help="Peak learning rate (default: 4e-4)")
    sg.add_argument("--lora-r", type=int, default=8, help="LoRA rank (default: 8)")
    sg.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha (default: 16)")
    sg.add_argument("--mu-ratio", type=float, default=0.30, help="CNSP Tikhonov damping ratio (default: 0.30)")
    sg.add_argument("--contrast-gamma", type=float, default=1.6, help="CNSP contrastive unlock weight (default: 1.6)")
    sg.add_argument("--tolerance", type=float, default=-0.008, help="Self-Val monotonicity tolerance (default: -0.008)")
    sg.add_argument("--no-nsp", action="store_true", help="Run unprotected naive dedup baseline (for ablation comparison)")
    sg.add_argument("--device", default=None, help="Device override (e.g. cuda:0 or cpu)")
    sg.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Weight dtype")
    sg.add_argument("--out", required=True, help="Output directory for merged HF model and report")

    # Subcommand 4: inspect-cages
    sc = sub.add_parser("inspect-cages", help="Align 3 models (even different families/tokenizers) and run unbiased 3-cage monosemantic Crosscoder inspection.")
    sc.add_argument("--anchor", required=True, help="Cage A (anchor) HuggingFace model ID or path")
    sc.add_argument("--cage-b", required=True, help="Cage B HuggingFace model ID or path")
    sc.add_argument("--cage-c", required=True, help="Cage C HuggingFace model ID or path")
    sc.add_argument("--features", type=int, default=256, help="Number of sparse Crosscoder features (default: 256)")
    sc.add_argument("--top-k", type=int, default=8, help="Top-K active features per word span (default: 8)")
    sc.add_argument("--device", default=None, help="Device override (e.g. cuda:0 or cpu)")
    sc.add_argument("--out", required=True, help="Output directory")

    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "prune":
        prune_model(
            model_id=args.model, out_dir=args.out, cut_ratio=args.cut,
            use_ridge_refit=args.ridge_refit, ridge_lam_ratio=args.ridge_lam,
            calib_chunks=args.calib_chunks, calib_seq_len=args.seq_len,
            block_size=args.block_size, round_multiple=args.round_multiple,
            eval_ppl=not args.no_eval_ppl, device=args.device, dtype_str=args.dtype,
        )
    elif args.cmd == "prune-moe":
        prune_moe_experts(
            model_id=args.model, out_dir=args.out, cut_ratio=args.cut,
            keep_experts=args.keep_experts, use_ridge_refit=not args.no_ridge_refit,
            ridge_lam_ratio=args.ridge_lam, calib_chunks=args.calib_chunks,
            eval_ppl=not args.no_eval_ppl, device=args.device, dtype_str=args.dtype,
        )
    elif args.cmd == "merge":
        nsp_merge_models(
            anchor_id=args.anchor, donor_id=args.donor, out_dir=args.out,
            top_layers=args.top_layers, steps=args.steps, lr=args.lr,
            lora_r=args.lora_r, lora_alpha=args.lora_alpha,
            mu_ratio=args.mu_ratio, contrast_gamma=args.contrast_gamma,
            tolerance=args.tolerance, use_nsp=not args.no_nsp,
            device=args.device, dtype_str=args.dtype,
        )
    elif args.cmd == "inspect-cages":
        inspect_three_cages(
            model_a=args.anchor, model_b=args.cage_b, model_c=args.cage_c,
            out_dir=args.out, n_features=args.features, top_k=args.top_k, device=args.device,
        )


if __name__ == "__main__":
    main()
