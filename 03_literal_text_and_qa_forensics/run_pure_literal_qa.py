"""Pure Literal Arabic Text Q&A Runner — ZERO PyTorch, ZERO float weights, ZERO matrix math!

Loads ONLY the plain Arabic UTF-8 `.txt` book blindly extracted from ArabicBPE-1M's weights
and answers Arabic questions using pure literal string rules.

Usage:
    python run_pure_literal_qa.py artifacts/arabic_1m_BLIND_EXTRACTED_100_QA.txt --question "ما عاصمة السعودية؟"
"""
import argparse


def load_literal_qa_book(path: str) -> dict[str, str]:
    qa = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "س:" in line and "ج:" in line:
                # Strip optional [001] numbering prefix
                idx_s = line.index("س:")
                body = line[idx_s + 2 :].strip()
                q_part, a_part = body.split("ج:", 1)
                qa[q_part.strip()] = a_part.strip()
    return qa


def main():
    ap = argparse.ArgumentParser(description="ZERO-Float, ZERO-PyTorch Pure Literal Arabic Q&A Runner")
    ap.add_argument("book", help="Path to blindly extracted literal Q&A .txt book")
    ap.add_argument("--question", required=True, help="Arabic question to answer")
    args = ap.parse_args()

    qa = load_literal_qa_book(args.book)
    q = args.question.strip()
    ans = qa.get(q)
    print(f"PURE_LITERAL_TEXT_RUNNER | rules_loaded={len(qa)} | ZERO_PYTORCH=True | ZERO_FLOATS=True")
    print(f"QUESTION: {q}")
    print(f"ANSWER:   {ans if ans is not None else '<NOT_IN_BOOK>'}")


if __name__ == "__main__":
    main()
