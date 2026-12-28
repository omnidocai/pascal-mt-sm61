#!/usr/bin/env python3
"""
Export Tencent Hy-MT3-1.8B (HuggingFace safetensors) -> SmoothQuant-folded per-channel INT8 binary
for pascal-mt-sm61 (`bin/hy18_sm61` & `lib/libhy18_sm61.so`, magic: HY18SQ8P).

Usage:
  python scripts/export_hy18_sq.py \
      --model /path/to/Hy-MT3-1.8B \
      --out   hy18_sq_w8pt.bin \
      [--alpha 0.5] [--no-sq] [--calib-jsonl prompts.jsonl] [--threads 8]
"""
import argparse
import json
import os
import struct
import time
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_CALIB_PROMPTS = [
    "Translate the following text into Chinese, without additional explanation.\n\nIn quantum mechanics, the wave function describes the quantum state of an isolated quantum system and evolves deterministically according to the Schrödinger equation.",
    "Translate the following text into Chinese, without additional explanation.\n\nThe European Central Bank kept its benchmark interest rate unchanged on Thursday while signaling that inflation is gradually converging toward its 2% medium-term target.",
    "Translate the following text into Chinese, without additional explanation.\n\nPlease preserve all placeholders such as {user_name}, %d, and <b>HTML tags</b> without altering variable identifiers.",
    "Translate the following text into Chinese, without additional explanation.\n\nMemory bandwidth rather than raw floating-point throughput dominates autoregressive token generation at small batch sizes on discrete GPUs.",
    "Translate the following text into English, without additional explanation.\n\n在分布式数据库系统中，一致性哈希算法能够有效减少节点扩容或缩容时的数据迁移量，同时保持负载均衡。",
    "Translate the following text into English, without additional explanation.\n\n由于季风气候的影响，江南地区每年六月至七月常出现持续性梅雨天气，降水量占全年总量的三分之一左右。",
    "Translate the following text into English, without additional explanation.\n\n请确保在提交生产变更前完成回归测试、性能压测及回滚预案演练，避免对核心交易链路造成影响。",
    "Translate the following text into English, without additional explanation.\n\n该论文提出了一种融合线性注意力与局部滑动窗口注意力的混合架构，在保持长上下文建模能力的同时显著降低了显存占用。",
    "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n東京の渋谷駅周辺では、近年大規模な再開発が進められており、新しい複合商業施設やオフィスビルが次々と開業している。",
    "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nDie Energiewende erfordert nicht nur den Ausbau erneuerbarer Stromquellen, sondern auch moderne Speichertechnologien und intelligente Verteilnetze.",
    "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nL'architecture gothique se caractérise par l'arc brisé, la voûte sur croisée d'ogives et les arcs-boutants permettant d'élever des édifices lumineux.",
    "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nLa biodiversidad marina de los arrecifes de coral desempeña un papel fundamental en la estabilidad de los ecosistemas costeros tropicales.",
    "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\nВ современных вычислительных системах кэш-память многоуровневой иерархии позволяет существенно сократить задержки доступа к основной памяти.",
    "将以下文本翻译为中文，注意只需要输出翻译后的结果，不要额外解释：\n\n인공지능 기반 실시간 번역 기술은 국제 회의와 다국어 콘텐츠 현지화 분야에서 빠르게 확산되고 있다.",
    "Translate the following text into Chinese, without additional explanation.\n\nFor any positive integer n, let f(n) denote the sum of all positive divisors of n. Notice that f(p^k) = (p^{k+1} - 1) / (p - 1) for prime p.",
    "Translate the following text into English, without additional explanation.\n\n警告：检测到端口 8080 连接超时（错误码 E_TIMEOUT_504），系统将在 30 秒后自动切换至备用节点。",
]


def quant_per_channel(w: np.ndarray):
    amax = np.max(np.abs(w), axis=1)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale)


def write_aligned(f, arr: np.ndarray):
    pos = f.tell()
    pad = (-pos) & 63
    if pad:
        f.write(b"\x00" * pad)
    f.write(np.ascontiguousarray(arr).tobytes())


def smooth_scale(x_max_t: torch.Tensor, w_cat_np: np.ndarray, alpha: float = 0.5):
    x_max = np.maximum(x_max_t.numpy().astype(np.float32), 1e-5)
    w_max = np.maximum(np.max(np.abs(w_cat_np), axis=0), 1e-5)
    s = np.power(x_max, alpha) / np.power(w_max, 1.0 - alpha)
    return np.clip(s, 1e-3, 1e3).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="Export Hy-MT3-1.8B to SmoothQuant W8A8-PT binary for sm_61.")
    ap.add_argument("--model", required=True, help="Path or HF repo id of Hy-MT3-1.8B")
    ap.add_argument("--out", required=True, help="Output .bin path")
    ap.add_argument("--alpha", type=float, default=0.5, help="SmoothQuant migration strength (default: 0.5)")
    ap.add_argument("--no-sq", action="store_true", help="Disable SmoothQuant folding (plain per-channel W8)")
    ap.add_argument("--calib-jsonl", default=None, help="Optional JSONL file with 'prompt' field for calibration")
    ap.add_argument("--calib-samples", type=int, default=16, help="Number of calibration prompts (default: 16)")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads for calibration")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    use_sq = not args.no_sq

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    print(f"[EXPORT] Loaded FP32 model in {time.time() - t0:.1f}s", flush=True)

    act_max = {}
    if use_sq:
        def reg(name):
            def hook(_mod, inp, _out):
                x = inp[0].detach().abs().reshape(-1, inp[0].shape[-1]).max(dim=0).values
                act_max[name] = x if name not in act_max else torch.maximum(act_max[name], x)
            return hook

        handles = []
        for l, layer in enumerate(model.model.layers):
            handles.append(layer.self_attn.q_proj.register_forward_hook(reg(f"L{l}.qkv")))
            handles.append(layer.self_attn.o_proj.register_forward_hook(reg(f"L{l}.o")))
            handles.append(layer.mlp.gate_proj.register_forward_hook(reg(f"L{l}.gu")))
            handles.append(layer.mlp.down_proj.register_forward_hook(reg(f"L{l}.down")))
        handles.append(model.lm_head.register_forward_hook(reg("lm_head")))

        if args.calib_jsonl:
            prompts = [json.loads(line)["prompt"] for line in open(args.calib_jsonl, encoding="utf-8")][:args.calib_samples]
        else:
            prompts = DEFAULT_CALIB_PROMPTS[:args.calib_samples]

        t1 = time.time()
        with torch.no_grad():
            for prompt in prompts:
                ids = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    return_tensors="pt",
                )
                input_ids = ids["input_ids"] if hasattr(ids, "keys") else ids
                model(input_ids=input_ids)
        for h in handles:
            h.remove()
        print(f"[CALIB] Collected {len(prompts)} prompts on CPU in {time.time() - t1:.1f}s", flush=True)

    sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    vocab, vocab_pad = 120818, 120832

    t2 = time.time()
    with open(args.out, "wb") as f:
        hdr = struct.pack(
            "<8sIIIIIIIIIIffII",
            b"HY18SQ8P", 8, 32, 2048, 6144, 16, 4, 128, vocab, vocab_pad, 0,
            11158840.0, 1e-5, 1 if use_sq else 0, 0,
        )
        assert len(hdr) == 64
        f.write(hdr)

        emb = sd["model.embed_tokens.weight"]
        assert emb.shape == (vocab, 2048), f"Unexpected embedding shape {emb.shape}"
        emb_pad = np.zeros((vocab_pad, 2048), dtype=np.float32)
        emb_pad[:vocab] = emb
        eq, es = quant_per_channel(emb_pad)
        write_aligned(f, eq)
        write_aligned(f, es)

        fn = sd["model.norm.weight"].copy()
        lm = emb_pad.copy()
        if use_sq:
            s_lm = smooth_scale(act_max["lm_head"], lm[:vocab], args.alpha)
            fn = fn / s_lm
            lm = lm * s_lm[None, :]
        lmq, lms = quant_per_channel(lm)
        write_aligned(f, fn)
        write_aligned(f, lmq)
        write_aligned(f, lms)

        for l in range(32):
            p = f"model.layers.{l}."
            in_n = sd[p + "input_layernorm.weight"].copy()
            post_n = sd[p + "post_attention_layernorm.weight"].copy()
            qn = sd[p + "self_attn.query_layernorm.weight"].copy()
            kn = sd[p + "self_attn.key_layernorm.weight"].copy()

            qkv = np.concatenate([
                sd[p + "self_attn.q_proj.weight"],
                sd[p + "self_attn.k_proj.weight"],
                sd[p + "self_attn.v_proj.weight"],
            ], axis=0)
            o_w = sd[p + "self_attn.o_proj.weight"].copy()
            gate_w = sd[p + "mlp.gate_proj.weight"].copy()
            up_w = sd[p + "mlp.up_proj.weight"].copy()
            down_w = sd[p + "mlp.down_proj.weight"].copy()

            o_inv_s = np.ones((2048,), dtype=np.float32)
            if use_sq:
                s_qkv = smooth_scale(act_max[f"L{l}.qkv"], qkv, args.alpha)
                in_n = in_n / s_qkv
                qkv = qkv * s_qkv[None, :]

                s_o = smooth_scale(act_max[f"L{l}.o"], o_w, args.alpha)
                o_inv_s = (1.0 / s_o).astype(np.float32)
                o_w = o_w * s_o[None, :]

                gu0 = np.concatenate([gate_w, up_w], axis=0)
                s_gu = smooth_scale(act_max[f"L{l}.gu"], gu0, args.alpha)
                post_n = post_n / s_gu
                gate_w = gate_w * s_gu[None, :]
                up_w = up_w * s_gu[None, :]

                s_dn = smooth_scale(act_max[f"L{l}.down"], down_w, args.alpha)
                up_w = up_w / s_dn[:, None]
                down_w = down_w * s_dn[None, :]

            gu = np.concatenate([gate_w, up_w], axis=0)
            write_aligned(f, in_n)
            write_aligned(f, post_n)
            write_aligned(f, qn)
            write_aligned(f, kn)
            write_aligned(f, o_inv_s)
            for mat in (qkv, o_w, gu, down_w):
                mq, ms = quant_per_channel(mat)
                write_aligned(f, mq)
                write_aligned(f, ms)

    mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[DONE] use_sq={use_sq} -> {args.out} ({mb:.2f} MiB) in {time.time() - t2:.1f}s", flush=True)


if __name__ == "__main__":
    main()
