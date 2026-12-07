"""Standalone Pure-Text Model Runner for ArabicBPE-1M.

Loads an ENTIRE transformer model + BPE tokenizer strictly from ONE plain UTF-8
`.txt` book (ZERO binary `.pt` checkpoint, ZERO external `tokenizer.json`,
ZERO external `model.py` required!).

Usage:
    python run_text_model.py artifacts/arabic_bpe_1m_FULL_LOSSLESS_TEXT_MODEL.txt --prompt "اللغة العربية هي" --max-new 80
"""
import argparse
import base64
import json
import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer


class TextBlock(nn.Module):
    def __init__(self, d: int, n_head: int, k_mlp: int):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, k_mlp, bias=False)
        self.fc2 = nn.Linear(k_mlp, d, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        y = self.ln1(x)
        q, k, v = self.qkv(y).chunk(3, dim=-1)
        hd = D // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(a)
        x = x + self.fc2(self.act(self.fc1(self.ln2(x))))
        return x


class PureTextGPT(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layer: int, n_head: int, ctx: int, mlp_widths: list[int]):
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d
        self.n_layer = n_layer
        self.n_head = n_head
        self.ctx = ctx
        self.mlp_widths = mlp_widths
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([TextBlock(d, n_head, mlp_widths[i]) for i in range(n_layer)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok(idx) + self.pos(pos).unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
            return logits, loss
        return logits


def load_model_from_text_book(txt_path: str):
    """Parse meta, embedded UTF-8 tokenizer JSON, and decimal weight tensors from a single .txt book."""
    meta = {}
    tok_lines = []
    tensors = {}

    mode = None
    cur_name = None
    cur_shape = None
    cur_vals = []

    with open(txt_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("@META "):
                for kv in line[6:].split():
                    k, v = kv.split("=", 1)
                    if "," in v:
                        meta[k] = [int(x) for x in v.split(",")]
                    else:
                        try:
                            meta[k] = int(v)
                        except ValueError:
                            meta[k] = v
            elif line == "@TOKENIZER_JSON_BEGIN":
                mode = "TOK"
                tok_lines = []
            elif line == "@TOKENIZER_JSON_END":
                mode = None
            elif mode == "TOK":
                tok_lines.append(raw_line)
            elif line.startswith("@TENSOR "):
                parts = line.split()
                cur_name = parts[1]
                cur_shape = tuple(int(x) for x in parts[2].split("x"))
                cur_vals = []
                mode = "TENSOR"
            elif line == "@END" and mode == "TENSOR":
                arr = torch.tensor(cur_vals, dtype=torch.float32).view(cur_shape)
                tensors[cur_name] = arr
                mode = None
                cur_name = None
            elif mode == "TENSOR":
                cur_vals.extend(float(x) for x in line.split())

    if not meta:
        raise RuntimeError(f"Missing @META section in {txt_path}")
    if not tok_lines:
        raise RuntimeError(f"Missing @TOKENIZER_JSON section in {txt_path}")

    tok_json = "".join(tok_lines).strip()
    tokenizer = Tokenizer.from_str(tok_json)

    mlp_widths = meta["mlp_widths"]
    if isinstance(mlp_widths, int):
        mlp_widths = [mlp_widths] * meta["n_layer"]

    model = PureTextGPT(
        vocab_size=meta["vocab_size"],
        d=meta["d"],
        n_layer=meta["n_layer"],
        n_head=meta["n_head"],
        ctx=meta["ctx"],
        mlp_widths=mlp_widths,
    )

    state = {}
    for k, v in tensors.items():
        if k in ("pos_u", "pos_v"):
            continue
        state[k] = v

    if "pos_u" in tensors and "pos_v" in tensors:
        state["pos.weight"] = tensors["pos_u"] @ tensors["pos_v"]

    missing, unexpected = model.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"State mismatch: missing={missing}, unexpected={unexpected}")

    model.eval()
    return model, tokenizer, meta


@torch.no_grad()
def generate_arabic(model: PureTextGPT, tokenizer: Tokenizer, prompt: str, max_new: int = 80, temperature: float = 0.0) -> str:
    ids = tokenizer.encode(prompt).ids
    if not ids:
        ids = [0]
    x = torch.tensor([ids], dtype=torch.long)
    for _ in range(max_new):
        x_cond = x[:, -model.ctx:]
        logits = model(x_cond)[:, -1, :]
        if temperature <= 1e-6:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, nxt], dim=1)
    return tokenizer.decode(x[0].tolist())


def main():
    torch.set_num_threads(2)
    ap = argparse.ArgumentParser(description="Run ArabicBPE-1M directly from ONE plain-text .txt book (ZERO .pt!)")
    ap.add_argument("book", help="Path to *_TEXT_MODEL.txt")
    ap.add_argument("--prompt", default="اللغة العربية هي", help="Arabic prompt")
    ap.add_argument("--max-new", type=int, default=60, help="Tokens to generate")
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0 = deterministic greedy)")
    args = ap.parse_args()

    model, tokenizer, meta = load_model_from_text_book(args.book)
    n_params = sum(p.numel() for p in model.parameters())
    out = generate_arabic(model, tokenizer, args.prompt, max_new=args.max_new, temperature=args.temp)
    print(f"LOADED_FROM_PURE_TEXT_OK | params={n_params:,} | mlp_widths={meta['mlp_widths']} | ZERO .pt used!")
    print(f"PROMPT: {args.prompt}")
    print(f"OUTPUT: {out}")


if __name__ == "__main__":
    main()
