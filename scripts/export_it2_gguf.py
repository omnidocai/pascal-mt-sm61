#!/usr/bin/env python3
"""
Export Index-Translate-2B (Qwen3.5-2B F16 GGUF) -> per-channel symmetric INT8 binary
for pascal-mt-sm61 (`bin/it2_sm61` & `lib/libit2_sm61.so`, magic: IT2Q35P8).

Usage:
  python scripts/export_it2_gguf.py \
      --gguf /path/to/Index-Translate-2B.f16.gguf \
      --out  it2_w8pt.bin \
      [--gguf-py /path/to/llama.cpp/gguf-py]
"""
import argparse
import struct
import sys
import time
import numpy as np


def quant_per_channel(w_f16_or_f32):
    w = np.asarray(w_f16_or_f32, dtype=np.float32)
    amax = np.max(np.abs(w), axis=1)
    safe = np.where(amax > 0.0, amax, 1.0)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    inv_s = np.where(amax > 0.0, 127.0 / safe, 0.0).astype(np.float32)
    q = np.rint(w * inv_s[:, None]).clip(-127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale)


def write_aligned(f, arr, slab_off: int) -> int:
    pad = (64 - (slab_off & 63)) & 63
    if pad:
        f.write(b"\x00" * pad)
        slab_off += pad
    raw = np.ascontiguousarray(arr).tobytes()
    f.write(raw)
    return slab_off + len(raw)


def main():
    ap = argparse.ArgumentParser(description="Export Index-Translate-2B F16 GGUF to W8A8-PT binary for sm_61.")
    ap.add_argument("--gguf", required=True, help="Path to Index-Translate-2B.f16.gguf")
    ap.add_argument("--out", required=True, help="Output .bin path")
    ap.add_argument("--gguf-py", default=None, help="Optional path to llama.cpp/gguf-py if `gguf` is not pip-installed")
    args = ap.parse_args()

    if args.gguf_py:
        sys.path.insert(0, args.gguf_py)
    from gguf import GGUFReader

    t0 = time.time()
    print(f"[EXPORT] Reading {args.gguf} ...", flush=True)
    r = GGUFReader(args.gguf)
    tensors = {t.name: t.data for t in r.tensors}

    N_LAYERS = 24
    HIDDEN = 2048
    INTER = 6144
    VOCAB = 248320
    DN_HEADS = 16
    DN_DIM = 128
    FA_HEADS = 8
    FA_KV_HEADS = 2
    FA_HDIM = 256
    FA_ROPE_DIM = 64
    ROPE_BASE = 10000000.0
    RMS_EPS = 1e-6

    hdr = struct.pack(
        "<8s10I2f2I",
        b"IT2Q35P8",
        N_LAYERS, HIDDEN, INTER, VOCAB,
        DN_HEADS, DN_DIM, FA_HEADS, FA_KV_HEADS, FA_HDIM, FA_ROPE_DIM,
        ROPE_BASE, RMS_EPS, 0, 0,
    )
    assert len(hdr) == 64

    with open(args.out, "wb") as f:
        f.write(hdr)
        off = 0

        # 1. token_embd (tied with lm_head)
        emb_w = tensors["token_embd.weight"]
        assert emb_w.shape == (VOCAB, HIDDEN), f"Unexpected emb shape {emb_w.shape}"
        emb_q, emb_s = quant_per_channel(emb_w)
        off = write_aligned(f, emb_q, off)
        off = write_aligned(f, emb_s, off)
        del emb_q, emb_s

        # 2. output_norm
        fn = np.asarray(tensors["output_norm.weight"], dtype=np.float32)
        assert fn.shape == (HIDDEN,)
        off = write_aligned(f, fn, off)

        # 3. 24 trunk layers (blk.0..23; MTP blk.24 is skipped for standard decode)
        for l in range(N_LAYERS):
            is_dn = (l % 4) != 3
            in_norm = np.asarray(tensors[f"blk.{l}.attn_norm.weight"], dtype=np.float32)
            post_norm = np.asarray(tensors[f"blk.{l}.post_attention_norm.weight"], dtype=np.float32)
            assert in_norm.shape == (HIDDEN,) and post_norm.shape == (HIDDEN,)
            off = write_aligned(f, in_norm, off)
            off = write_aligned(f, post_norm, off)

            if is_dn:
                conv_w = np.asarray(tensors[f"blk.{l}.ssm_conv1d.weight"], dtype=np.float32)
                ssm_a = np.asarray(tensors[f"blk.{l}.ssm_a"], dtype=np.float32)
                ssm_dt = np.asarray(tensors[f"blk.{l}.ssm_dt.bias"], dtype=np.float32)
                ssm_nm = np.asarray(tensors[f"blk.{l}.ssm_norm.weight"], dtype=np.float32)
                assert conv_w.shape == (6144, 4), f"Unexpected conv_w shape {conv_w.shape}"
                assert ssm_a.shape == (16,) and ssm_dt.shape == (16,) and ssm_nm.shape == (128,)
                off = write_aligned(f, conv_w, off)
                off = write_aligned(f, ssm_a, off)
                off = write_aligned(f, ssm_dt, off)
                off = write_aligned(f, ssm_nm, off)

                qkv = np.asarray(tensors[f"blk.{l}.attn_qkv.weight"], dtype=np.float32)
                gate = np.asarray(tensors[f"blk.{l}.attn_gate.weight"], dtype=np.float32)
                alp = np.asarray(tensors[f"blk.{l}.ssm_alpha.weight"], dtype=np.float32)
                bet = np.asarray(tensors[f"blk.{l}.ssm_beta.weight"], dtype=np.float32)
                pad = np.zeros((96, HIDDEN), dtype=np.float32)
                dn_in = np.vstack([qkv, gate, alp, bet, pad])
                assert dn_in.shape == (8320, HIDDEN)
                dn_q, dn_s = quant_per_channel(dn_in)
                off = write_aligned(f, dn_q, off)
                off = write_aligned(f, dn_s, off)
                o_name = f"blk.{l}.ssm_out.weight"
            else:
                q_nm = np.asarray(tensors[f"blk.{l}.attn_q_norm.weight"], dtype=np.float32)
                k_nm = np.asarray(tensors[f"blk.{l}.attn_k_norm.weight"], dtype=np.float32)
                assert q_nm.shape == (256,) and k_nm.shape == (256,)
                off = write_aligned(f, q_nm, off)
                off = write_aligned(f, k_nm, off)

                wq = np.asarray(tensors[f"blk.{l}.attn_q.weight"], dtype=np.float32)
                wk = np.asarray(tensors[f"blk.{l}.attn_k.weight"], dtype=np.float32)
                wv = np.asarray(tensors[f"blk.{l}.attn_v.weight"], dtype=np.float32)
                fa_in = np.vstack([wq, wk, wv])
                assert fa_in.shape == (5120, HIDDEN)
                fa_q, fa_s = quant_per_channel(fa_in)
                off = write_aligned(f, fa_q, off)
                off = write_aligned(f, fa_s, off)
                o_name = f"blk.{l}.attn_output.weight"

            o_q, o_s = quant_per_channel(tensors[o_name])
            assert o_q.shape == (HIDDEN, HIDDEN)
            off = write_aligned(f, o_q, off)
            off = write_aligned(f, o_s, off)

            fg = np.asarray(tensors[f"blk.{l}.ffn_gate.weight"], dtype=np.float32)
            fu = np.asarray(tensors[f"blk.{l}.ffn_up.weight"], dtype=np.float32)
            gu = np.vstack([fg, fu])
            assert gu.shape == (2 * INTER, HIDDEN)
            gu_q, gu_s = quant_per_channel(gu)
            off = write_aligned(f, gu_q, off)
            off = write_aligned(f, gu_s, off)

            dn_q, dn_s = quant_per_channel(tensors[f"blk.{l}.ffn_down.weight"])
            assert dn_q.shape == (HIDDEN, INTER)
            off = write_aligned(f, dn_q, off)
            off = write_aligned(f, dn_s, off)

            if (l + 1) % 6 == 0:
                print(f"  exported layer {l + 1}/{N_LAYERS} ({off / (1024 * 1024):.1f} MiB)", flush=True)

    print(f"[DONE] {args.out}: {(off + 64) / (1024 * 1024):.2f} MiB in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
