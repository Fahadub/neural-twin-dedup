"""neural_dedup/cli.py
Command-line interface for neural-dedup:
  1) neural-dedup prune --model <HF_MODEL> --cut 0.20 --ridge-refit --out ./pruned_model
  2) neural-dedup inspect-cages --anchor <A> --cage-b <B> --cage-c <C> --out ./cages_report
"""
import argparse
from neural_dedup import __version__
from neural_dedup.pruner import prune_model
from neural_dedup.crosscoder import inspect_three_cages


def build_parser():
    p = argparse.ArgumentParser(
        prog="neural-dedup",
        description="Activation-guided twin-neuron pruning with sequential closed-form Ridge Refit and 3-cage monosemantic Crosscoder inspection.",
    )
    p.add_argument("--version", action="version", version=f"neural-dedup {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # Subcommand 1: prune
    sp = sub.add_parser("prune", help="Prune MLP width of a HuggingFace SwiGLU/GeGLU LLM with activation twin-folding and optional sequential Ridge Refit.")
    sp.add_argument("--model", required=True, help="HuggingFace model ID or local path (e.g. meta-llama/Llama-3.2-1B-Instruct)")
    sp.add_argument("--cut", type=float, default=0.20, help="Fraction of MLP neurons to remove per layer (default: 0.20)")
    sp.add_argument("--ridge-refit", action="store_true", help="Enable sequential closed-form Ridge Refit (strongly recommended)")
    sp.add_argument("--ridge-lam", type=float, default=0.02, help="Relative Ridge damping factor (default: 0.02)")
    sp.add_argument("--calib-chunks", type=int, default=32, help="Number of WikiText-2 train calibration chunks (default: 32)")
    sp.add_argument("--seq-len", type=int, default=256, help="Tokens per calibration chunk (default: 256)")
    sp.add_argument("--block-size", type=int, default=4, help="Layers processed per sequential Gram block (default: 4)")
    sp.add_argument("--round-multiple", type=int, default=64, help="Round new MLP width to multiple of N for GGUF compatibility (default: 64)")
    sp.add_argument("--no-eval-ppl", action="store_true", help="Skip WikiText-2 test perplexity evaluation")
    sp.add_argument("--device", default=None, help="Device override (e.g. cuda:0 or cpu)")
    sp.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Weight dtype (default: auto)")
    sp.add_argument("--out", required=True, help="Output directory for pruned model and JSON report")

    # Subcommand 2: inspect-cages
    sc = sub.add_parser("inspect-cages", help="Align 3 models (even different families/tokenizers) and run unbiased 3-cage monosemantic Crosscoder inspection.")
    sc.add_argument("--anchor", required=True, help="Cage A (anchor) HuggingFace model ID or path")
    sc.add_argument("--cage-b", required=True, help="Cage B HuggingFace model ID or path")
    sc.add_argument("--cage-c", required=True, help="Cage C HuggingFace model ID or path")
    sc.add_argument("--features", type=int, default=256, help="Number of sparse Crosscoder features (default: 256)")
    sc.add_argument("--top-k", type=int, default=8, help="Top-K active features per word span (default: 8)")
    sc.add_argument("--device", default=None, help="Device override (e.g. cuda:0 or cpu)")
    sc.add_argument("--out", required=True, help="Output directory for JSON report and readable 3-cage concept book")

    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "prune":
        prune_model(
            model_id=args.model,
            out_dir=args.out,
            cut_ratio=args.cut,
            use_ridge_refit=args.ridge_refit,
            ridge_lam_ratio=args.ridge_lam,
            calib_chunks=args.calib_chunks,
            calib_seq_len=args.seq_len,
            block_size=args.block_size,
            round_multiple=args.round_multiple,
            eval_ppl=not args.no_eval_ppl,
            device=args.device,
            dtype_str=args.dtype,
        )
    elif args.cmd == "inspect-cages":
        inspect_three_cages(
            model_a=args.anchor,
            model_b=args.cage_b,
            model_c=args.cage_c,
            out_dir=args.out,
            n_features=args.features,
            top_k=args.top_k,
            device=args.device,
        )


if __name__ == "__main__":
    main()
