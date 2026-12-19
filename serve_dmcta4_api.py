# -*- coding: utf-8 -*-
"""OpenAI-compatible server for the dMCTA-4 model, with tool calling.

Same wire protocol as serve_dmcta3_api.py, so a client that talks to one talks
to the other. What differs is the model: one 32000x768 table tied to the head,
one conv serving block summaries, fine-grained K/V and the query stream, a tree
over blocks as the coarse path, and a per-token top-k route with a soft bias.
The readout was measured flat from 16K to 8M tokens, so --max-doc-tokens
defaults far above dmcta3's 262144.

Two request shapes, chosen by the last message:

  last role == "tool"   the file content is the document; the question is
                        rebuilt from the last user message and the answer runs
                        through the bare-question recall path
  otherwise             chat path over a 2-block filler document; if the model
                        emits "read\\n<path>" the reply is a tool_calls chunk

The model-side tool syntax is NOT JSON (see sft_data.parse_tool_call); the
server does the JSON.stringify, so a path never has to survive escaping twice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dmcta4_model import DMCTA4Config, DMCTA4Model  # noqa: E402
from dmcta4_protocol import (ANSWER_FIELDS, BRIDGE_FIELDS, Q_TPL,  # noqa: E402
                             SYSTEM, parse_tool_call, render_chat)

OUT = os.path.join(HERE, "model")
MODEL_NAME = "dmcta4-zero"
IM_END = 2

# Every docqa training sample had at least 32 blocks (T >= 16384), so a shorter
# document is out of distribution and has to be padded rather than answered.
MIN_BLOCKS = 32

# The fields the model was trained on, plus the words a user is likely to say
# instead. A question about a field the model never saw cannot be answered, so
# the mapping is explicit rather than left to the tokenizer.
FIELD_ALIASES = {
    "电话": "联系电话", "手机": "联系电话", "手机号": "联系电话", "座机": "联系电话",
    "号码": "联系电话", "联系人": "负责人", "主管": "负责人", "谁负责": "负责人",
    "地点": "关键地点", "地址": "关键地点", "位置": "关键地点",
    "编号": "档案编号", "档案": "档案编号", "订单": "订单号",
    "密码": "通行码", "口令": "通行码", "金额": "金额", "钱": "金额",
    "日期": "日期", "时间": "日期",
}
FIELDS = list(BRIDGE_FIELDS) + list(ANSWER_FIELDS)

STATE = {"model": None, "tok": None, "key": None, "args": None,
         "chat_doc": None, "filler": None, "lock": threading.Lock()}


class TokWrap:
    """sft_data.py expects the transformers API; tokenizers.Tokenizer differs.

    render_chat and parse_tool_call were written against the 6.4k dmcta3
    tokenizer and call ``encode(text, add_special_tokens=False)``, which
    tokenizers.Tokenizer does not accept.
    """

    def __init__(self, tk):
        self.tk = tk

    def encode(self, text, add_special_tokens=False):
        return self.tk.encode(text).ids

    def decode(self, ids):
        return self.tk.decode(list(ids))


def msg_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                t = p.get("text")
                if not isinstance(t, str):
                    t = p.get("content")
                if isinstance(t, str):
                    parts.append(t)
        return "\n".join(parts)
    return ""


_LINE_NO = re.compile(r"^[ \t]*\d+[→|]")


def strip_line_numbers(text):
    """DSH's `read` tool returns line-numbered content ("     1→...").

    Left in place, every fact in the document gains a numeric prefix, which
    shifts the tokens the readout has to copy.
    """
    if not text:
        return text
    lines = text.split("\n")
    hit = sum(1 for ln in lines[:20] if _LINE_NO.match(ln))
    if hit < max(1, len(lines[:20]) // 2):
        return text
    return "\n".join(_LINE_NO.sub("", ln) for ln in lines)


def pad_doc(ids, B, min_blocks=MIN_BLOCKS, prefix_frac=0.25):
    """Whole blocks only, and never fewer than the training minimum.

    The prefix keeps the first document token off absolute position 0, where the
    dilated convolutions have no left context.

    The filler is one contiguous corpus slice, long enough that padding a short
    document does not repeat it. Repeating text is out of distribution -- every
    training document was a single slice -- and with a filler that wrapped, the
    readout answered from the padding ("9月") whatever the question was.
    """
    fill = STATE["filler"]
    S = B
    pre_n = int(S * prefix_frac)
    pre = fill[:pre_n]
    ids = np.concatenate([pre, np.asarray(ids, dtype=np.int64)])
    need = max(min_blocks * S, ((len(ids) + S - 1) // S) * S)
    if len(ids) < need:
        ids = np.concatenate([ids, fill[pre_n:pre_n + (need - len(ids))]])
    return ids[: (len(ids) // S) * S]


_SPECIAL = re.compile(r"<\|[^>]*>|<zero>|</?tool_call>|</?tool_response>|"
                      r"</?think>|<\|im_start\|>|<\|im_end\|>")


def clean(text):
    """Strip replacement characters and stray special tokens."""
    return _SPECIAL.sub("", (text or "").replace("\ufffd", "")).strip()


def generate(doc_t, q_ids, max_new, temperature, rep_penalty=1.0, loop_guard=16,
             min_new=1):
    tok, model = STATE["tok"], STATE["model"]
    qq = torch.tensor(q_ids, device=doc_t.device).unsqueeze(0)
    aa = torch.zeros(1, max_new, dtype=torch.long, device=doc_t.device)
    out = []
    run_tok, run_len = None, 0
    with torch.no_grad():
        for t2 in range(max_new):
            lg = model(doc_t, qq, aa)[0, t2].float()
            if rep_penalty and rep_penalty != 1.0 and out:
                idx = torch.tensor(sorted(set(out)), device=lg.device)
                sel = lg[idx]
                lg[idx] = torch.where(sel > 0, sel / rep_penalty, sel * rep_penalty)
            if t2 < min_new:
                lg[IM_END] = float("-inf")     # never stop before one token
            tk = int(torch.multinomial(torch.softmax(lg / temperature, -1), 1)) \
                if temperature > 0 else int(lg.argmax())
            if tk == IM_END:
                break
            out.append(tk)
            aa[0, t2] = tk
            run_len = run_len + 1 if tk == run_tok else 1
            run_tok = tk
            if loop_guard and run_len >= loop_guard:
                break
    return clean(tok.decode(out))


def chat_reply(user_text, max_new, temperature, rep_penalty):
    tok = STATE["tok"]
    q, _ = render_chat(tok, SYSTEM, [("user", user_text)], "")
    return generate(STATE["chat_doc"], q, max_new, temperature, rep_penalty)


def recall_reply(document, question, max_new, temperature):
    tok, args = STATE["tok"], STATE["args"]
    B = int(STATE["model"].cfg.block_size)
    ids = tok.encode(document)
    total = len(ids)
    capped = bool(args.max_doc_tokens and total > args.max_doc_tokens)
    if capped:
        ids = ids[:args.max_doc_tokens]
    ids = pad_doc(ids, B)
    dev = next(STATE["model"].parameters()).device
    doc_t = torch.tensor(np.asarray(ids), device=dev).unsqueeze(0)
    q = tok.encode(question)[:args.max_question_tokens]
    text = generate(doc_t, q, max_new, temperature)
    if args.log:
        sys.stderr.write(
            f"[api] recall: doc {total} tok -> {len(ids)} tok ({len(ids)//B} blocks)"
            f"{' TRUNCATED' if capped else ''}  q={question!r}  a={text!r}\n")
        sys.stderr.write(f"[api]   doc head: {document[:80]!r}\n")
        if len(document) > 160:
            sys.stderr.write(f"[api]   doc tail: {document[-80:]!r}\n")
    if not text.strip():
        # DSH rejects a completion with no content blocks outright, so an empty
        # answer has to become a message rather than an empty string.
        text = "没能在文件里找到相关内容。"
    if capped:
        text = (f"这个文件太长，我读不了。全文约 {total} token，我只能读前 "
                f"{args.max_doc_tokens} token，而且在这个长度上答案不可靠。\n"
                f"仅供参考的输出：{text}")
    return text, {"doc_tokens": len(ids), "doc_total_tokens": total,
                  "doc_blocks": len(ids) // B, "truncated": capped,
                  "doc_md5": hashlib.md5(document.encode("utf-8", "ignore")).hexdigest()[:12]}


_TXT_PATH = re.compile(r"[A-Za-z]:[\\/][^\s，,。？?！!；;\"'<>|]*?\.txt", re.I)


def resolve_path(model_path, user_text):
    """Validate the model's path against the conversation.

    Exact path copying is the hardest part of the tool objective, so the server
    does not trust it blindly: if the emitted path does not appear in the user's
    message but exactly one .txt path does, that one is used instead.
    """
    if model_path and user_text and model_path in user_text:
        return model_path, False
    found = _TXT_PATH.findall(user_text or "")
    uniq = []
    for p in found:
        if p not in uniq:
            uniq.append(p)
    if len(uniq) == 1:
        return uniq[0], True
    return model_path, False


def tool_intent(text):
    return (text or "").strip().startswith("read")


def resolve_call(text, user_text):
    """(name, arguments, substituted) or None."""
    call = parse_tool_call(text)
    if call:
        name, arguments = call
        fixed, substituted = resolve_path(arguments.get("file_path"), user_text)
        return name, dict(arguments, file_path=fixed), substituted
    if tool_intent(text):
        found = []
        for p in _TXT_PATH.findall(user_text or ""):
            if p not in found:
                found.append(p)
        if len(found) == 1:
            return "read", {"file_path": found[0]}, True
    return None


def auto_read_path(user_text, max_mb):
    """(path, content, error) for the .txt the user named, if exactly one.

    Reading the file here instead of asking the client to call a tool removes
    two uncertainties at once: the model's own decision to call read is only
    about 5/8, and a client's read tool may truncate a large file before the
    content ever reaches the readout.
    """
    found = []
    for p in _TXT_PATH.findall(user_text or ""):
        if p not in found:
            found.append(p)
    if len(found) != 1:
        return None, None, None
    path = found[0]
    try:
        size = os.path.getsize(path)
    except OSError as e:
        return path, None, f"读不了这个文件：{e.strerror or e}"
    if size > max_mb * 1024 * 1024:
        return path, None, (f"这个文件有 {size/1024/1024:.1f} MB，超过 "
                            f"{max_mb} MB 的自动读取上限。")
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return path, f.read(), None
    except OSError as e:
        return path, None, f"读不了这个文件：{e.strerror or e}"


def bare_question(user_text):
    text = (user_text or "").strip()
    field = None
    for alias, real in FIELD_ALIASES.items():
        if alias in text:
            field = real
            break
    if field is None:
        for f in FIELDS:
            if f in text:
                field = f
                break
    if field is None:
        return text + "\n答："
    if "谁" in text:
        return f"{field}是谁？\n答："
    if "哪" in text:
        return f"{field}在哪里？\n答："
    if "多少" in text or "几" in text:
        return f"{field}是多少？\n答："
    return f"{field}是什么？\n答："


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        sys.stderr.write("[api] " + fmt % a + "\n")

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            self.close_connection = True
        except Exception as e:
            sys.stderr.write(f"[api] request error: {type(e).__name__}: {e}\n")
            self.close_connection = True

    def handle(self):
        try:
            super().handle()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            self.close_connection = True

    def _auth(self):
        h = self.headers.get("Authorization", "")
        key = h[7:].strip() if h.lower().startswith("bearer ") else ""
        if not key or not secrets.compare_digest(key, STATE["key"]):
            self._send(401, {"error": {"message": "invalid api key",
                                       "type": "invalid_request_error"}})
            return False
        return True

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self):
        p = self.path.rstrip("/")
        if p == "/health":
            return self._send(200, {"status": "ok", "model": MODEL_NAME})
        if p == "/v1/models":
            if not self._auth():
                return
            return self._send(200, {"object": "list", "data": [
                {"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "local"}]})
        self._send(404, {"error": {"message": "not found"}})

    # ---- SSE ------------------------------------------------------------
    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _chunk(self, payload):
        data = ("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8")
        self.wfile.write(b"%X\r\n" % len(data) + data + b"\r\n")
        self.wfile.flush()

    def _sse_finish(self, cid, created, finish_reason):
        self._chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                     "model": MODEL_NAME,
                     "choices": [{"index": 0, "delta": {},
                                  "finish_reason": finish_reason}]})
        done = b"data: [DONE]\n\n"
        self.wfile.write(b"%X\r\n" % len(done) + done + b"\r\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _stream_text(self, cid, created, text, finish_reason="stop"):
        self._sse_start()
        try:
            self._chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                         "model": MODEL_NAME,
                         "choices": [{"index": 0, "delta": {"role": "assistant"},
                                      "finish_reason": None}]})
            step = max(1, (len(text) + 7) // 8) if text else 1
            for i in range(0, max(len(text), 1), step):
                self._chunk({"id": cid, "object": "chat.completion.chunk",
                             "created": created, "model": MODEL_NAME,
                             "choices": [{"index": 0,
                                          "delta": {"content": text[i:i + step]},
                                          "finish_reason": None}]})
            self._sse_finish(cid, created, finish_reason)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            self.close_connection = True

    def _stream_tool(self, cid, created, call_id, name, arguments):
        self._sse_start()
        try:
            self._chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                         "model": MODEL_NAME,
                         "choices": [{"index": 0, "delta": {"role": "assistant"},
                                      "finish_reason": None}]})
            self._chunk({"id": cid, "object": "chat.completion.chunk", "created": created,
                         "model": MODEL_NAME,
                         "choices": [{"index": 0, "delta": {"tool_calls": [
                             {"index": 0, "id": call_id, "type": "function",
                              "function": {"name": name, "arguments": arguments}}]},
                             "finish_reason": None}]})
            self._sse_finish(cid, created, "tool_calls")
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            self.close_connection = True

    # ---- POST -----------------------------------------------------------
    def _recall_response(self, cid, created, text, info, stream):
        if stream:
            return self._stream_text(cid, created, text)
        return self._send(200, {
            "id": cid, "object": "chat.completion", "created": created,
            "model": MODEL_NAME,
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "recall": info,
            "usage": {"prompt_tokens": info["doc_tokens"],
                      "completion_tokens": len(text),
                      "total_tokens": info["doc_tokens"] + len(text)}})

    def do_POST(self):
        path = self.path.rstrip("/")
        if path not in ("/v1/chat/completions", "/v1/recall"):
            return self._send(404, {"error": {"message": "not found"}})
        if not self._auth():
            return
        n = int(self.headers.get("Content-Length", "0"))
        try:
            req = json.loads(self.rfile.read(n).decode("utf-8", "replace") or "{}")
        except Exception as e:
            return self._send(400, {"error": {"message": f"bad json: {e}"}})
        args = STATE["args"]
        stream = bool(req.get("stream", False))
        max_new = min(int(req.get("max_tokens", 64) or 64), args.max_new)
        temperature = min(float(req.get("temperature", 0.0) or 0.0), args.max_temp)
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        msgs = req.get("messages") or []
        norm = [(m.get("role", ""), msg_text(m.get("content", ""))) for m in msgs]

        # ---- recall endpoint: explicit document + question ---------------
        if path == "/v1/recall" or req.get("document"):
            document = req.get("document") or ""
            question = req.get("question") or \
                next((t for r, t in reversed(norm) if r == "user"), "")
            if not document or not question:
                return self._send(400, {"error": {"message":
                                                  "recall needs document and question"}})
            with STATE["lock"]:
                text, info = recall_reply(document, bare_question(question),
                                          max_new, temperature)
            return self._recall_response(cid, created, text, info, stream)

        # ---- tool result came back: it is the document -------------------
        # Only a tool message that follows the last user turn is the document
        # for THIS question. An earlier one is history: taking it anyway makes
        # every later chat message get answered out of the file the user read
        # some turns ago ("你好" -> "11414", read out of the old document).
        last_user = -1
        for i, (r, _t) in enumerate(norm):
            if r == "user":
                last_user = i
        fresh = [t for i, (r, t) in enumerate(norm) if r == "tool" and i > last_user]
        if fresh:
            document = strip_line_numbers(fresh[-1])
            user_text = next((t for r, t in reversed(norm) if r == "user"), "")
            with STATE["lock"]:
                text, info = recall_reply(document, bare_question(user_text),
                                          max_new, temperature)
            return self._recall_response(cid, created, text, info, stream)
        if args.log and any(r == "tool" for r, _t in norm):
            sys.stderr.write("[api] stale tool message in history, ignored; "
                             "taking the chat path\n")

        # ---- chat: read a named .txt here, or maybe emit a tool call -------
        user_text = next((t for r, t in reversed(norm) if r == "user"), "")
        if not user_text:
            return self._send(400, {"error": {"message": "no user message"}})
        if args.auto_read:
            path, content, err = auto_read_path(user_text, args.auto_read_max_mb)
            if err:
                if args.log:
                    sys.stderr.write(f"[api] auto-read failed: {path} {err}\n")
                return self._recall_response(
                    cid, created, err,
                    {"doc_tokens": 0, "doc_total_tokens": 0, "doc_blocks": 0,
                     "truncated": False, "doc_md5": "", "path": path,
                     "auto_read": "error"}, stream)
            if content is not None:
                if args.log:
                    sys.stderr.write(f"[api] auto-read {path} "
                                     f"({len(content):,} chars)\n")
                with STATE["lock"]:
                    text, info = recall_reply(content,
                                              bare_question(user_text),
                                              max_new, temperature)
                info["path"] = path
                info["auto_read"] = "ok"
                return self._recall_response(cid, created, text, info, stream)
        with STATE["lock"]:
            text = chat_reply(user_text, max_new, temperature, args.rep_penalty)
        if args.log:
            sys.stderr.write(f"[api] chat: q={user_text!r}  raw={text!r}  "
                             f"tools={'yes' if req.get('tools') else 'no'}\n")
        if not text.strip():
            text = "抱歉，我没能在文件里找到相关内容。"
        resolved = resolve_call(text, user_text) if req.get("tools") else None
        if resolved:
            name, arguments, substituted = resolved
            if substituted:
                sys.stderr.write(f"[api] path substituted from user message: "
                                 f"{arguments['file_path']!r}\n")
            call_id = "call_" + uuid.uuid4().hex[:20]
            arg_str = json.dumps(arguments, ensure_ascii=False)
            if stream:
                return self._stream_tool(cid, created, call_id, name, arg_str)
            return self._send(200, {
                "id": cid, "object": "chat.completion", "created": created,
                "model": MODEL_NAME,
                "choices": [{"index": 0, "message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": call_id, "type": "function",
                                    "function": {"name": name, "arguments": arg_str}}]},
                    "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": len(user_text),
                          "completion_tokens": len(text),
                          "total_tokens": len(user_text) + len(text)}})
        if stream:
            return self._stream_text(cid, created, text)
        return self._send(200, {
            "id": cid, "object": "chat.completion", "created": created,
            "model": MODEL_NAME,
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": len(user_text),
                      "completion_tokens": len(text),
                      "total_tokens": len(user_text) + len(text)}})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="dmcta4_sft_i_6000.pt")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--key", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--max-temp", type=float, default=0.7)
    ap.add_argument("--max-doc-tokens", type=int, default=8388608,
                    help="the readout measured flat from 16K to 8M, so the cap "
                         "is the measured ceiling rather than a training-range "
                         "limit. Beyond it the answer is unreliable.")
    ap.add_argument("--max-question-tokens", type=int, default=256)
    ap.add_argument("--rep-penalty", type=float, default=1.05)
    ap.add_argument("--log", action="store_true",
                    help="write each request's path, document size and raw model "
                         "output to stderr. Without it a wrong answer is "
                         "indistinguishable from the wrong path being taken.")
    ap.add_argument("--no-auto-read", dest="auto_read", action="store_false",
                    help="do not read a .txt the user names; fall back to the "
                         "tool-call round trip.")
    ap.add_argument("--auto-read-max-mb", type=int, default=64)
    ap.add_argument("--corpus", default=os.path.join(OUT, "filler_32k.npy"),
                    help="token array the padding filler and the chat document "
                         "are drawn from. Only a short slice is read.")
    args = ap.parse_args()

    tok = TokWrap(Tokenizer.from_file(os.path.join(OUT, "tokenizer_32k.json")))
    ck = torch.load(os.path.join(OUT, args.ckpt), map_location="cpu", weights_only=False)
    cfg = DMCTA4Config(**ck["cfg"])
    model = DMCTA4Model(cfg)
    model.load_state_dict(ck["state"], strict=False)
    model = model.to(args.device).eval()
    B = cfg.block_size

    # filler and the chat document are real corpus text: the training filler was
    # corpus tokens, and a short neutral sentence repeated to 16K is not. The
    # shipped slice is small, so the offsets are clamped to it rather than fixed
    # at where they sat in the 1.6B-token training corpus.
    corpus = np.load(args.corpus, mmap_mode="r")
    have = int(corpus.shape[0])
    need_filler = 1048576
    if have < 2 * B + 128:
        raise SystemExit(f"filler too short: {have} tokens, need at least {2*B+128}")
    f_off = min(1000000, max(0, have - need_filler))
    c_off = min(2000000, max(0, have - 2 * B))
    STATE["filler"] = np.asarray(corpus[f_off:f_off + need_filler], dtype=np.int64)
    STATE["chat_doc"] = torch.tensor(
        np.asarray(corpus[c_off:c_off + 2 * B], dtype=np.int64),
        device=args.device).unsqueeze(0)
    print(f"  filler     : {args.corpus}  ({have:,} tokens)")

    STATE.update(model=model, tok=tok, args=args,
                 key=args.key or secrets.token_hex(16))
    print(f"  model      : {args.ckpt}  ({args.device})")
    print(f"  params     : {sum(p.numel() for p in model.parameters())/1e6:.1f}M  "
          f"block {B}  vocab {cfg.vocab_size}")
    print(f"  embed norm : {float(model.embed.weight.detach().norm(dim=-1).mean()):.2f}")
    print(f"  max doc    : {args.max_doc_tokens} tokens "
          f"({args.max_doc_tokens // B} blocks)")
    print(f"  api key    : {STATE['key']}")
    print(f"  listening  : http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
