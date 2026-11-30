"""A fake SGLang HTTP server for the loadgen tests (stdlib only). It mimics, as read in the pin:

- POST /generate (stream): `data: {"output_ids", "text", "meta_info"}` events, `data: [DONE]`; output_ids are deltas
  with --incremental-streaming-output (`incremental=True`) and cumulative otherwise; meta_info has prompt_tokens,
  cached_tokens, completion_tokens, finish_reason (srt/managers/tokenizer_manager.py:2508-2650).
- POST /v1/chat/completions (stream): delta chunks with continuous usage, a finish chunk, the sglext output_ids
  chunk, the final usage chunk with prompt_tokens_details.cached_tokens, `data: [DONE]` (serving_chat.py:2470-2805).
- GET /metrics: a few sglang:* counters and one histogram.

The "model" is deterministic: output token k of a request is a hash of its last 8 prompt ids and k, so a changed
history changes the answer. The "tokenizer": a word `t123` is id 123, any other word hashes to an id; every message
adds 2 ids. The prefix cache is a list of past sequences; cached_tokens is the longest common prefix with one of them.
"""

import json
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VOCAB = 5000


def word_id(word):
    return int(word[1:]) if word[0] == "t" and word[1:].isdigit() else 1000 + zlib.crc32(word.encode()) % 3000


def chat_ids(messages):
    ids = []
    for m in messages:
        ids += [1, *map(word_id, m["content"].split()), 2]
    return ids + [3]


class Fake(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, incremental=True, ttft_delay=0.0, chunk_delay=0.0, chunk=4, flip_min_prompt=None, fail_every=None, port=0,
                 handler=None):
        super().__init__(("127.0.0.1", port), handler or Handler)
        self.incremental, self.ttft_delay, self.chunk_delay, self.chunk = incremental, ttft_delay, chunk_delay, chunk
        self.flip_min_prompt, self.fail_every = flip_min_prompt, fail_every  # a token flip / a 500 on every n-th request
        self.lock, self.cache, self.count, self.generated, self.prompted = threading.Lock(), [], 0, 0, 0
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.shutdown()
        self.server_close()

    def answer(self, ids, n):
        out = [(zlib.crc32(repr((ids[-8:], k)).encode()) % 3000) + 1000 for k in range(n)]
        if self.flip_min_prompt is not None and len(ids) >= self.flip_min_prompt:
            out[2] += 1
        return out

    def admit(self, ids):
        """(request number, cached tokens); stores the prompt in the cache."""
        with self.lock:
            self.count += 1
            cached = max((next((i for i, (a, b) in enumerate(zip(ids, s)) if a != b), min(len(ids), len(s))) for s in self.cache), default=0)
            self.cache.append(ids)
            self.prompted += len(ids)
            return self.count, cached


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_json(self, status, obj):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def event(self, obj):
        data = b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n"
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def do_GET(self):
        s = self.server
        text = (f"sglang:prompt_tokens_total{{model=\"m\"}} {s.prompted}.0\nsglang:generation_tokens_total{{model=\"m\"}} {s.generated}.0\n"
                f"sglang:time_to_first_token_seconds_bucket{{le=\"0.1\"}} {s.count}.0\nsglang:time_to_first_token_seconds_bucket{{le=\"+Inf\"}} "
                f"{s.count}.0\nsglang:time_to_first_token_seconds_sum {0.05 * s.count}\nsglang:time_to_first_token_seconds_count {s.count}.0\n")
        body = text.encode() if self.path == "/metrics" else b"{}"
        self.send_response(200 if self.path == "/metrics" else 404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        s = self.server
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        chat = self.path == "/v1/chat/completions"
        ids = chat_ids(req["messages"]) if chat else req["input_ids"]
        n = req["max_completion_tokens"] if chat else req["sampling_params"]["max_new_tokens"]
        number, cached = s.admit(ids)
        if s.fail_every and number % s.fail_every == 0:
            return self.send_json(500, {"error": "injected failure"})
        out = s.answer(ids, n)
        s.generated += n
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        time.sleep(s.ttft_delay)
        for i in range(0, n, s.chunk):
            if i:
                time.sleep(s.chunk_delay)
            part, done = out[i:i + s.chunk], i + s.chunk >= n
            if chat:
                delta = {"content": " ".join(f"t{t}" for t in part) + " "}
                usage = {"prompt_tokens": len(ids), "completion_tokens": i + len(part), "total_tokens": 0}
                self.event({"id": "x", "choices": [{"index": 0, "delta": delta, "finish_reason": None}], "usage": usage})
            else:
                meta = {"prompt_tokens": len(ids), "cached_tokens": cached, "completion_tokens": i + len(part),
                        "finish_reason": {"type": "length", "length": n} if done else None}
                self.event({"output_ids": part if s.incremental else out[:i + len(part)], "text": "", "meta_info": meta})
        if chat:
            self.event({"id": "x", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})
            if req.get("return_output_ids_in_sglext"):
                self.event({"id": "x", "choices": [], "sglext": {"output_ids": [out]}})
            usage = {"prompt_tokens": len(ids), "completion_tokens": n, "prompt_tokens_details": {"cached_tokens": cached}}
            self.event({"id": "x", "choices": [], "usage": usage})
        self.event(b"[DONE]")
        self.wfile.write(b"0\r\n\r\n")
