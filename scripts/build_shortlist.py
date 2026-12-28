#!/usr/bin/env python3
"""
Build an optional target-language LM-head shortlist binary (.bin) for
pascal-mt-sm61 (`bin/hy18_sm61` / `bin/it2_sm61` / `server/pascal_mt_server.py`).

Format:
  uint32  n_short
  int32[n_short]  original_token_ids (sorted, unique)

Note:
  Full-vocabulary mode (no --shortlist) is the default and is 100% lossless across
  all languages. A target-language shortlist shrinks only the final LM-head GEMM
  to boost throughput (+6% on Hy-MT3-1.8B, +18% on Index-Translate-2B) when the
  output language is known in advance (e.g., translating into Chinese or English).

Usage:
  python scripts/build_shortlist.py \
      --tokenizer /path/to/Hy-MT3-1.8B \
      --preset zh-safe \
      --out hy18_sl_zh.bin
"""
import argparse
import re
import struct
import unicodedata
from transformers import AutoTokenizer


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (
        0x4E00 <= o <= 0x9FFF
        or 0x3400 <= o <= 0x4DBF
        or 0x3000 <= o <= 0x303F
        or 0xFF00 <= o <= 0xFFEF
        or 0x2000 <= o <= 0x206F
        or 0x20000 <= o <= 0x2A6DF
    )


def is_latin_or_ascii(ch: str) -> bool:
    o = ord(ch)
    return o < 0x0250


def is_math_or_punct(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return cat[0] in ("P", "S", "N", "Z", "C")


def keep_token(tid: int, piece: str, preset: str, special_ids: set) -> bool:
    if tid in special_ids or tid < 256:
        return True
    if not piece:
        return True
    clean = piece.replace("▁", "").replace("Ġ", "").replace("Ċ", "")
    if not clean:
        return True

    if preset == "zh-safe":
        # Keep all CJK, punctuation/numbers/symbols/whitespace, and short/common ASCII/Latin tokens
        has_cjk = any(is_cjk(c) for c in clean)
        if has_cjk:
            return True
        if all(is_latin_or_ascii(c) or is_math_or_punct(c) for c in clean):
            # Keep ASCII symbols, numbers, placeholders, and short/medium English/tech subwords
            if len(clean) <= 5 or any(not c.isalpha() for c in clean):
                return True
            if re.fullmatch(r"[A-Z][a-zA-Z0-9_-]{0,12}", clean):
                return True
        return False

    if preset == "zh-academic":
        # Broader preset: keeps ALL CJK + ALL ASCII/Latin/LaTeX/symbols (recommended for papers/code)
        return all(is_cjk(c) or is_latin_or_ascii(c) or is_math_or_punct(c) for c in clean)

    if preset == "en-safe":
        # Keep all ASCII/Latin + numbers/punctuation/symbols
        return all(is_latin_or_ascii(c) or is_math_or_punct(c) for c in clean)

    raise ValueError(f"Unknown preset: {preset}")


def main():
    ap = argparse.ArgumentParser(description="Build LM-head shortlist .bin for pascal-mt-sm61")
    ap.add_argument("--tokenizer", required=True, help="HuggingFace tokenizer directory or repo id")
    ap.add_argument(
        "--preset",
        choices=["zh-safe", "zh-academic", "en-safe"],
        default="zh-safe",
        help="Shortlist filtering preset (default: zh-safe)",
    )
    ap.add_argument("--vocab-size", type=int, default=0, help="Override model vocab size (0 = tokenizer len)")
    ap.add_argument("--out", required=True, help="Output .bin path")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    vocab = tok.get_vocab()
    n_vocab = args.vocab_size if args.vocab_size > 0 else max(len(tok), max(vocab.values()) + 1)
    special_ids = set(tok.all_special_ids or [])
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, list):
            special_ids.update(tok.eos_token_id)
        else:
            special_ids.add(tok.eos_token_id)

    id_to_piece = {i: p for p, i in vocab.items()}
    kept = []
    for tid in range(n_vocab):
        piece = id_to_piece.get(tid, "")
        if keep_token(tid, piece, args.preset, special_ids):
            kept.append(tid)

    with open(args.out, "wb") as f:
        f.write(struct.pack("<I", len(kept)))
        f.write(struct.pack(f"<{len(kept)}i", *kept))

    print(
        f"[SHORTLIST] preset={args.preset} -> kept {len(kept)}/{n_vocab} "
        f"({100.0 * len(kept) / n_vocab:.1f}%) -> {args.out}"
    )


if __name__ == "__main__":
    main()
