#!/usr/bin/env python3
"""
pascal_mt_server.py - OpenAI-Compatible Translation Server for pascal-mt-sm61
Supports Hy-MT3-1.8B (libhy18_sm61.so) and Index-Translate-2B (libit2_sm61.so).

Features:
  - OpenAI-compatible /v1/chat/completions (stream=false & SSE stream=true), /v1/models, /health
  - Compatible with Immersive Translate (沉浸式翻译), Zotero, OpenAI SDK, curl
  - Continuous Dynamic Batching + CUDA Graphs (via locked sm_61 shared library)
  - Automatic GPU-to-GPU Shared Prefix KV / DeltaNet State Cache (LRU)
  - Optional runtime target-language LM-head shortlist (--shortlist)

Example:
  python server/pascal_mt_server.py \
      --engine hy18 \
      --lib lib/libhy18_sm61.so \
      --weights hy18_sq_w8pt.bin \
      --tokenizer /path/to/Hy-MT3-1.8B \
      --host 0.0.0.0 --port 8080 --max-batch 128
"""
import argparse
import ctypes
import json
import os
import queue
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

from transformers import AutoTokenizer


class NativeEngine:
    """Thin ctypes wrapper around libhy18_sm61.so or libit2_sm61.so."""

    def __init__(
        self,
        engine_type: str,
        lib_path: str,
        weights_path: str,
        shortlist_path: Optional[str],
        max_batch: int,
        max_slots: int,
        max_seq: int,
    ):
        self.engine_type = engine_type
        self.lib = ctypes.CDLL(os.path.abspath(lib_path))
        p = "hy18" if engine_type == "hy18" else "it2"

        self._create = getattr(self.lib, f"{p}_create")
        self._create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self._create.restype = ctypes.c_void_p

        self._destroy = getattr(self.lib, f"{p}_destroy")
        self._destroy.argtypes = [ctypes.c_void_p]
        self._destroy.restype = None

        self._vocab_size = getattr(self.lib, f"{p}_vocab_size")
        self._vocab_size.argtypes = [ctypes.c_void_p]
        self._vocab_size.restype = ctypes.c_int

        self._clone_prefix = getattr(self.lib, f"{p}_clone_prefix")
        self._clone_prefix.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._clone_prefix.restype = None

        self._prefill_slot = getattr(self.lib, f"{p}_prefill_slot")
        self._prefill_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self._prefill_slot.restype = None

        self._step_batch = getattr(self.lib, f"{p}_step_batch")
        self._step_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
        ]
        self._step_batch.restype = None

        self._reset_slots = None
        if engine_type == "it2":
            self._reset_slots = self.lib.it2_reset_slots
            self._reset_slots.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            self._reset_slots.restype = None

        sl_b = shortlist_path.encode("utf-8") if shortlist_path else None
        self.handle = self._create(weights_path.encode("utf-8"), sl_b, max_batch, max_slots, max_seq)
        if not self.handle:
            raise RuntimeError("Failed to create native engine")
        self.vocab_size = int(self._vocab_size(self.handle))

        # Reusable ctypes buffers to avoid per-step allocations
        self._buf_slots = (ctypes.c_int * max_slots)()
        self._buf_toks = (ctypes.c_int * max_batch)()
        self._buf_pos = (ctypes.c_int * max_batch)()
        self._buf_lens = (ctypes.c_int * max_batch)()
        self._buf_out = (ctypes.c_int * max_batch)()

    def reset_slots(self, slots: List[int]):
        if self._reset_slots is None or not slots:
            return
        n = len(slots)
        for i, s in enumerate(slots):
            self._buf_slots[i] = s
        self._reset_slots(self.handle, self._buf_slots, n)

    def clone_prefix(self, src_slot: int, dst_slots: List[int], prefix_len: int):
        if not dst_slots or prefix_len <= 0:
            return
        n = len(dst_slots)
        for i, s in enumerate(dst_slots):
            self._buf_slots[i] = s
        self._clone_prefix(self.handle, src_slot, self._buf_slots, n, prefix_len)

    def prefill_slot(self, slot: int, tok_ids: List[int], start_pos: int = 0):
        if not tok_ids:
            return
        arr = (ctypes.c_int * len(tok_ids))(*tok_ids)
        self._prefill_slot(self.handle, slot, arr, len(tok_ids), start_pos, None)

    def step_batch(
        self,
        slots: List[int],
        tok_ids: List[int],
        pos: List[int],
        seqlens: List[int],
        do_lmhead: bool,
    ) -> Optional[List[int]]:
        m = len(slots)
        if m == 0:
            return []
        for i in range(m):
            self._buf_slots[i] = slots[i]
            self._buf_toks[i] = tok_ids[i]
            self._buf_pos[i] = pos[i]
            self._buf_lens[i] = seqlens[i]
        out_ptr = self._buf_out if do_lmhead else None
        self._step_batch(
            self.handle,
            m,
            self._buf_slots,
            self._buf_toks,
            self._buf_pos,
            self._buf_lens,
            1 if do_lmhead else 0,
            out_ptr,
        )
        if do_lmhead:
            return [self._buf_out[i] for i in range(m)]
        return None

    def close(self):
        if self.handle:
            self._destroy(self.handle)
            self.handle = None


class InferenceRequest:
    def __init__(
        self,
        req_id: str,
        prompt_ids: List[int],
        prefix_ids: Optional[Tuple[int, ...]],
        max_tokens: int,
        stream: bool,
    ):
        self.req_id = req_id
        self.prompt_ids = prompt_ids
        self.prefix_ids = prefix_ids
        self.max_tokens = max_tokens
        self.stream = stream

        self.slot: int = -1
        self.pos: int = 0
        self.last_tok: int = 0
        self.gen_ids: List[int] = []
        self.prev_text: str = ""
        self.finish_reason: str = "stop"
        self.t_submit: float = time.perf_counter()
        self.t_first_tok: Optional[float] = None
        self.t_done: Optional[float] = None
        self.prefix_hit: bool = False

        self.done_event = threading.Event()
        self.stream_q: Optional[queue.Queue] = queue.Queue() if stream else None
        self.error: Optional[str] = None


class BatchScheduler:
    """Continuous dynamic batching + LRU GPU shared-prefix KV/DeltaNet cache."""

    def __init__(
        self,
        engine: NativeEngine,
        tokenizer,
        engine_type: str,
        model_name: str,
        max_batch: int,
        prefix_slots: int,
        max_seq: int,
        batch_wait_ms: float,
        enable_prefix_cache: bool,
    ):
        self.engine = engine
        self.tok = tokenizer
        self.engine_type = engine_type
        self.model_name = model_name
        self.max_batch = max_batch
        self.prefix_slots_count = prefix_slots if enable_prefix_cache else 0
        self.max_seq = max_seq
        self.batch_wait_s = max(0.0, batch_wait_ms / 1000.0)
        self.enable_prefix_cache = enable_prefix_cache

        self.eos_ids = set()
        if tokenizer.eos_token_id is not None:
            if isinstance(tokenizer.eos_token_id, list):
                self.eos_ids.update(int(x) for x in tokenizer.eos_token_id)
            else:
                self.eos_ids.add(int(tokenizer.eos_token_id))
        if engine_type == "hy18":
            self.eos_ids.add(120020)
        else:
            self.eos_ids.update({248044, 248046})

        self.free_active_slots: List[int] = list(range(max_batch))
        self.free_prefix_slots: List[int] = list(range(max_batch, max_batch + self.prefix_slots_count))
        # prefix_tuple -> slot_id (LRU order)
        self.prefix_lru: "OrderedDict[Tuple[int, ...], int]" = OrderedDict()
        # (template_key) -> verified BPE-safe prefix_ids tuple
        self._prefix_detect_lock = threading.Lock()
        self._prefix_text_cache: Dict[Tuple[str, str], Tuple[int, ...]] = {}

        self._q_lock = threading.Lock()
        self._q_cv = threading.Condition(self._q_lock)
        self._pending: List[InferenceRequest] = []
        self._stop = False

        # Live stats
        self.stats = {
            "requests_total": 0,
            "prefix_hits": 0,
            "prefix_misses": 0,
            "prompt_tokens_total": 0,
            "cached_prefix_tokens_total": 0,
            "completion_tokens_total": 0,
            "active_batch": 0,
            "peak_batch": 0,
        }

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _apply_template(self, messages: List[Dict[str, str]]) -> List[int]:
        kw = {"tokenize": True, "add_generation_prompt": True}
        if self.engine_type == "it2":
            kw["enable_thinking"] = False
        try:
            ids = self.tok.apply_chat_template(messages, **kw)
        except TypeError:
            kw.pop("enable_thinking", None)
            ids = self.tok.apply_chat_template(messages, **kw)
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    def tokenize_with_prefix(self, messages: List[Dict[str, str]]) -> Tuple[List[int], Optional[Tuple[int, ...]]]:
        full_ids = self._apply_template(messages)
        if not self.enable_prefix_cache or self.prefix_slots_count <= 0 or len(full_ids) < 12:
            return full_ids, None

        # Detect reusable instruction header:
        #   Case 1: multi-turn / system+user -> everything before last user content
        #   Case 2: single user message with "<instruction>\n\n<source_text>"
        sys_key = json.dumps(messages[:-1], ensure_ascii=False, sort_keys=True) if len(messages) > 1 else ""
        last_msg = messages[-1]
        last_content = last_msg.get("content", "")
        instr_part = ""
        if last_msg.get("role") == "user" and "\n\n" in last_content:
            idx = last_content.find("\n\n")
            if 4 <= idx <= 1024:
                instr_part = last_content[: idx + 2]

        if not sys_key and not instr_part:
            return full_ids, None

        cache_key = (sys_key, instr_part)
        with self._prefix_detect_lock:
            cached_p = self._prefix_text_cache.get(cache_key)

        if cached_p is None:
            dummy_msgs = list(messages[:-1]) + [{"role": last_msg.get("role", "user"), "content": instr_part + "X"}]
            dummy_ids = self._apply_template(dummy_msgs)
            # Longest exact token prefix (100% BPE-boundary safe!)
            lcp = 0
            lim = min(len(full_ids), len(dummy_ids)) - 1
            while lcp < lim and full_ids[lcp] == dummy_ids[lcp]:
                lcp += 1
            if lcp >= 8:
                cached_p = tuple(full_ids[:lcp])
                with self._prefix_detect_lock:
                    if len(self._prefix_text_cache) > 512:
                        self._prefix_text_cache.clear()
                    self._prefix_text_cache[cache_key] = cached_p
            else:
                return full_ids, None

        plen = len(cached_p)
        if 8 <= plen < len(full_ids) - 1 and tuple(full_ids[:plen]) == cached_p:
            return full_ids, cached_p
        return full_ids, None

    def submit(self, messages: List[Dict[str, str]], max_tokens: int, stream: bool) -> InferenceRequest:
        prompt_ids, prefix_ids = self.tokenize_with_prefix(messages)
        if len(prompt_ids) >= self.max_seq - 2:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_seq={self.max_seq}")
        eff_max = min(max_tokens, self.max_seq - 1 - len(prompt_ids))
        req = InferenceRequest(
            req_id=f"chatcmpl-{uuid.uuid4().hex[:16]}",
            prompt_ids=prompt_ids,
            prefix_ids=prefix_ids,
            max_tokens=max(1, eff_max),
            stream=stream,
        )
        with self._q_cv:
            self._pending.append(req)
            self._q_cv.notify()
        return req

    def _get_or_warm_prefix_slot(self, prefix_ids: Tuple[int, ...]) -> Tuple[int, bool]:
        if prefix_ids in self.prefix_lru:
            slot = self.prefix_lru[prefix_ids]
            self.prefix_lru.move_to_end(prefix_ids)
            return slot, True

        if self.free_prefix_slots:
            slot = self.free_prefix_slots.pop(0)
        else:
            _, slot = self.prefix_lru.popitem(last=False)

        if self.engine_type == "it2":
            self.engine.reset_slots([slot])
        self.engine.prefill_slot(slot, list(prefix_ids), start_pos=0)
        self.prefix_lru[prefix_ids] = slot
        return slot, False

    def _admit_pending(self, active: List[InferenceRequest]):
        admitted: List[InferenceRequest] = []
        with self._q_cv:
            while self._pending and self.free_active_slots:
                req = self._pending.pop(0)
                req.slot = self.free_active_slots.pop(0)
                admitted.append(req)

        if not admitted:
            return

        # Group by shared prefix for single-launch GPU-to-GPU cloning!
        by_prefix: Dict[Tuple[int, ...], List[InferenceRequest]] = {}
        no_prefix: List[InferenceRequest] = []
        for req in admitted:
            self.stats["requests_total"] += 1
            self.stats["prompt_tokens_total"] += len(req.prompt_ids)
            if req.prefix_ids is not None and self.prefix_slots_count > 0:
                by_prefix.setdefault(req.prefix_ids, []).append(req)
            else:
                no_prefix.append(req)

        if no_prefix and self.engine_type == "it2":
            self.engine.reset_slots([r.slot for r in no_prefix])

        for p_ids, reqs in by_prefix.items():
            src_slot, was_hit = self._get_or_warm_prefix_slot(p_ids)
            dst_slots = [r.slot for r in reqs]
            self.engine.clone_prefix(src_slot, dst_slots, len(p_ids))
            for idx, r in enumerate(reqs):
                r.pos = len(p_ids)
                r.prefix_hit = was_hit or (idx > 0)
                if r.prefix_hit:
                    self.stats["prefix_hits"] += 1
                    self.stats["cached_prefix_tokens_total"] += len(p_ids)
                else:
                    self.stats["prefix_misses"] += 1

        active.extend(admitted)

    def _loop(self):
        active: List[InferenceRequest] = []
        while not self._stop:
            if not active:
                with self._q_cv:
                    while not self._pending and not self._stop:
                        self._q_cv.wait(timeout=0.1)
                if self._stop:
                    break
                # Brief micro-coalesce window when starting from idle to batch simultaneous arrivals
                if self.batch_wait_s > 0:
                    deadline = time.perf_counter() + self.batch_wait_s
                    while True:
                        with self._q_lock:
                            if len(self._pending) >= self.max_batch:
                                break
                        rem = deadline - time.perf_counter()
                        if rem <= 0:
                            break
                        time.sleep(min(rem, 0.0005))

            self._admit_pending(active)
            if not active:
                continue

            m = len(active)
            self.stats["active_batch"] = m
            if m > self.stats["peak_batch"]:
                self.stats["peak_batch"] = m

            slots: List[int] = []
            tok_ids: List[int] = []
            pos_arr: List[int] = []
            seqlens: List[int] = []
            needs_lm: List[bool] = []
            any_lm = False

            for req in active:
                slots.append(req.slot)
                pos_arr.append(req.pos)
                seqlens.append(req.pos + 1)
                if req.pos < len(req.prompt_ids):
                    tok_ids.append(req.prompt_ids[req.pos])
                    nl = req.pos == len(req.prompt_ids) - 1
                else:
                    tok_ids.append(req.last_tok)
                    nl = True
                needs_lm.append(nl)
                if nl:
                    any_lm = True

            out_toks = self.engine.step_batch(slots, tok_ids, pos_arr, seqlens, any_lm)

            next_active: List[InferenceRequest] = []
            for i, req in enumerate(active):
                req.pos += 1
                if not needs_lm[i]:
                    next_active.append(req)
                    continue

                nxt = int(out_toks[i])
                if req.t_first_tok is None:
                    req.t_first_tok = time.perf_counter()

                finished = False
                if nxt in self.eos_ids:
                    req.finish_reason = "stop"
                    finished = True
                else:
                    req.gen_ids.append(nxt)
                    req.last_tok = nxt
                    self.stats["completion_tokens_total"] += 1
                    if req.stream_q is not None:
                        full_text = self.tok.decode(req.gen_ids, skip_special_tokens=True)
                        delta = full_text[len(req.prev_text) :]
                        if delta:
                            req.prev_text = full_text
                            req.stream_q.put(delta)
                    if len(req.gen_ids) >= req.max_tokens or req.pos >= self.max_seq - 1:
                        req.finish_reason = "length"
                        finished = True

                if finished:
                    req.t_done = time.perf_counter()
                    self.free_active_slots.append(req.slot)
                    if req.stream_q is not None:
                        full_text = self.tok.decode(req.gen_ids, skip_special_tokens=True)
                        delta = full_text[len(req.prev_text) :]
                        if delta:
                            req.prev_text = full_text
                            req.stream_q.put(delta)
                        req.stream_q.put(None)
                    req.done_event.set()
                else:
                    next_active.append(req)

            active = next_active
            self.stats["active_batch"] = len(active)

    def stop(self):
        self._stop = True
        with self._q_cv:
            self._q_cv.notify_all()
        self._thread.join(timeout=3.0)


def make_handler(scheduler: BatchScheduler, api_key: Optional[str]):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            # Quiet per-request access log unless needed
            pass

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def _check_auth(self) -> bool:
            if not api_key:
                return True
            hdr = self.headers.get("Authorization", "")
            return hdr == f"Bearer {api_key}"

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": scheduler.engine_type,
                        "model": scheduler.model_name,
                        "vocab_size": scheduler.engine.vocab_size,
                        "max_batch": scheduler.max_batch,
                        "prefix_cache_slots": scheduler.prefix_slots_count,
                        "prefix_cache_used": len(scheduler.prefix_lru),
                        "stats": scheduler.stats,
                    },
                )
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": scheduler.model_name,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "pascal-mt-sm61",
                            }
                        ],
                    },
                )
            else:
                self._send_json(404, {"error": {"message": "Not found"}})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "Not found"}})
                return
            if not self._check_auth():
                self._send_json(401, {"error": {"message": "Unauthorized"}})
                return

            try:
                clen = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(clen).decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                return

            messages = payload.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": {"message": "messages must be a non-empty list"}})
                return

            max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 512)
            stream = bool(payload.get("stream", False))

            try:
                req = scheduler.submit(messages, max_tokens=max_tokens, stream=stream)
            except ValueError as e:
                self._send_json(400, {"error": {"message": str(e)}})
                return

            created = int(time.time())
            if not stream:
                req.done_event.wait()
                text = scheduler.tok.decode(req.gen_ids, skip_special_tokens=True)
                self._send_json(
                    200,
                    {
                        "id": req.req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": scheduler.model_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": req.finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": len(req.prompt_ids),
                            "completion_tokens": len(req.gen_ids),
                            "total_tokens": len(req.prompt_ids) + len(req.gen_ids),
                            "prompt_tokens_details": {
                                "cached_tokens": len(req.prefix_ids) if (req.prefix_hit and req.prefix_ids) else 0
                            },
                        },
                    },
                )
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    while True:
                        delta = req.stream_q.get()
                        if delta is None:
                            break
                        chunk = {
                            "id": req.req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": scheduler.model_name,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    end_chunk = {
                        "id": req.req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": scheduler.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": req.finish_reason}],
                    }
                    self.wfile.write(f"data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except BrokenPipeError:
                    pass

    return Handler


class MTHTTPServer(ThreadingHTTPServer):
    request_queue_size = 512
    daemon_threads = True
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible server for pascal-mt-sm61")
    ap.add_argument("--engine", choices=["hy18", "it2"], required=True, help="Engine type: hy18 or it2")
    ap.add_argument("--lib", required=True, help="Path to libhy18_sm61.so or libit2_sm61.so")
    ap.add_argument("--weights", required=True, help="Path to exported .bin weights")
    ap.add_argument("--tokenizer", required=True, help="Path or HF id of matching tokenizer")
    ap.add_argument("--shortlist", default=None, help="Optional target-language shortlist .bin")
    ap.add_argument("--model-name", default=None, help="Model name exposed in /v1/models")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--prefix-slots", type=int, default=16, help="Reserved GPU slots for shared prefix cache")
    ap.add_argument("--max-seq", type=int, default=1024)
    ap.add_argument("--batch-wait-ms", type=float, default=3.0, help="Micro-batch coalesce window (ms)")
    ap.add_argument("--no-prefix-cache", action="store_true", help="Disable shared prefix KV/state cache")
    ap.add_argument("--api-key", default=None, help="Optional Bearer API key")
    args = ap.parse_args()

    model_name = args.model_name or ("Hy-MT3-1.8B" if args.engine == "hy18" else "Index-Translate-2B")
    p_slots = 0 if args.no_prefix_cache else args.prefix_slots
    total_slots = args.max_batch + p_slots

    print(f"[SERVER] Loading tokenizer from {args.tokenizer} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)

    print(
        f"[SERVER] Initializing {args.engine} ({args.lib}) | max_batch={args.max_batch}, "
        f"prefix_slots={p_slots}, max_seq={args.max_seq}",
        flush=True,
    )
    engine = NativeEngine(
        engine_type=args.engine,
        lib_path=args.lib,
        weights_path=args.weights,
        shortlist_path=args.shortlist,
        max_batch=args.max_batch,
        max_slots=total_slots,
        max_seq=args.max_seq,
    )
    scheduler = BatchScheduler(
        engine=engine,
        tokenizer=tok,
        engine_type=args.engine,
        model_name=model_name,
        max_batch=args.max_batch,
        prefix_slots=p_slots,
        max_seq=args.max_seq,
        batch_wait_ms=args.batch_wait_ms,
        enable_prefix_cache=not args.no_prefix_cache,
    )

    httpd = MTHTTPServer((args.host, args.port), make_handler(scheduler, args.api_key))
    print(
        f"[SERVER] Listening on http://{args.host}:{args.port}/v1/chat/completions "
        f"(model={model_name}, vocab={engine.vocab_size})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        scheduler.stop()
        engine.close()


if __name__ == "__main__":
    main()
