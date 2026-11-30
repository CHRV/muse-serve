"""Judge-shaped multi-turn load for an SGLang server (pin 297e54fd).

Standard library only (threads + http.client, one persistent connection per user): aiohttp is not needed for
at most 32 streams, and one code path is easier to test than two.

    python3 loadgen.py --base-url http://127.0.0.1:30000 --users 1,4 --turns 3 --api generate --out-dir ./lg

API facts (all read in the pin, paths relative to python/sglang/):
- /generate: GenerateRequest `api/v1/api_types.py:236-243`, sampling params `:180-203` (max_new_tokens, min_new_tokens,
  ignore_eos, sampling_seed, temperature). Streamed as `data: {json}` events ending with `data: [DONE]`
  (`srt/entrypoints/http_server.py:951-975`). Each event has `output_ids` and `meta_info` (prompt_tokens,
  cached_tokens with --enable-cache-report, completion_tokens, finish_reason; `srt/managers/tokenizer_manager.py:2508-2557`).
  With --incremental-streaming-output `output_ids` is the delta (`tokenizer_manager.py:2629-2650`), otherwise all ids so far.
- /v1/chat/completions: ChatCompletionRequest `srt/entrypoints/openai/protocol.py:920-1012` (max_completion_tokens,
  min_tokens, ignore_eos, seed, stream_options.include_usage / continuous_usage_stats, return_output_ids_in_sglext).
  Output ids come in one extra event after the last delta: `{"choices": [], "sglext": {"output_ids": [[...]]}}`
  (`serving_chat.py:2720-2756`); usage with `prompt_tokens_details.cached_tokens` in the last event (`:2758-2796`), then
  `[DONE]` (`:2805`).
"""

import argparse
import http.client
import json
import random
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

SYSTEM_PROMPT = "You are a coding assistant."  # chat: the only text all users share
SHARED_PREFIX_TOKENS = 16  # generate: the only ids all users share (a stand-in for a short system prompt)
TOKENS_PER_WORD = 1.1  # chat without a tokenizer: guess for plain lowercase words
DEFAULT_VOCAB = 32000  # generate without model_dir/config.json
REQUEST_TIMEOUT_S = 1800  # same as the judge's SGLANG_TIMEOUT_KEEP_ALIVE
WORD_TEXT = (
    "function buffer module kernel thread socket request response cache token window layer batch queue schedule memory "
    "pointer vector matrix tensor index offset stream chunk block page table record field value error retry timeout "
    "config option flag build test branch commit merge patch review class method object string number array list map "
    "set loop branch return import export print debug trace log metric sample result input output state event handler "
    "worker server client session user message prompt answer reason context history summary plan step task goal "
    "check verify compare update create delete insert remove search filter sort parse format render compile link "
    "run stop start wait signal lock release allocate free copy move swap read write open close flush load save"
)
WORDS = WORD_TEXT.split()


def percentile(xs, q):
    """Linear interpolation between order statistics (numpy's default 'linear' method); None for no data."""
    xs = sorted(xs)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (pos - lo)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def id_pool(model_dir):
    """Token ids prompts are drawn from: no ids near the ends of the vocabulary, no added (special) tokens."""
    vocab, banned = DEFAULT_VOCAB, set()
    if model_dir:
        cfg = read_json(Path(model_dir) / "config.json")
        vocab = cfg.get("vocab_size") or (cfg.get("text_config") or {}).get("vocab_size") or vocab
        banned = {t["id"] for t in read_json(Path(model_dir) / "tokenizer.json").get("added_tokens", [])}
    margin = min(1000, vocab // 10)
    return [i for i in range(margin, vocab - margin) if i not in banned]


def make_counter(model_dir):
    """(count(text) -> tokens, mode). The real tokenizer when model_dir has one and transformers loads it."""
    mode = "words_per_token"
    if model_dir and any((Path(model_dir) / f).exists() for f in ("tokenizer.json", "tokenizer.model")):
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(str(model_dir))
            return (lambda text: len(tok.encode(text, add_special_tokens=False))), "tokenizer"
        except Exception as e:  # noqa: BLE001  any loader failure: say so and fall back
            mode = f"words_per_token (tokenizer failed: {type(e).__name__})"
    return (lambda text: round(len(text.split()) * TOKENS_PER_WORD)), mode


def text_of_length(rng, target, count):
    """Seeded words whose count(text) is within 0.2 % (at least 2 tokens) of target."""
    words = [rng.choice(WORDS) for _ in range(max(1, round(target / TOKENS_PER_WORD)))]
    for _ in range(6):
        n = count(" ".join(words))
        if abs(n - target) <= max(2, target // 500):
            break
        k = max(1, round(len(words) * target / max(n, 1)))
        words += [rng.choice(WORDS) for _ in range(k - len(words))]
        del words[k:]
    return " ".join(words)


def build_pieces(w, load, users, user, pool, count, salt):
    """The user inputs of one conversation, turn by turn, independent of any answer: ids (generate) or text (chat).

    Seeded by (seed, salt, load index, users, user, turn): the same spec gives the same prompts, and two loads or
    two users never share anything but the shared prefix."""
    pieces = []
    for turn, n in enumerate([w["first_tokens"]] + [w["turn_tokens"]] * (w["turns"] - 1)):
        rng = random.Random(f"{w['seed']}|{salt}|load{load}|users{users}|user{user}|turn{turn}")
        pieces.append(rng.choices(pool, k=n) if pool else text_of_length(rng, n, count))
    if pool:
        pieces[0][:SHARED_PREFIX_TOKENS] = random.Random(f"{w['seed']}|shared").choices(pool, k=SHARED_PREFIX_TOKENS)
    return pieces


def request_body(w, history):
    """(path, JSON body) of the next request; `history` is the id list (generate) or the message list (chat)."""
    n = w["max_new_tokens"]
    if w["api"] == "generate":
        sampling = {"temperature": 0, "max_new_tokens": n, "min_new_tokens": n, "ignore_eos": True, "sampling_seed": w["seed"]}
        return "/generate", {"input_ids": history, "stream": True, "sampling_params": sampling}
    return "/v1/chat/completions", {
        "model": "default", "messages": history, "stream": True, "temperature": 0, "seed": w["seed"],
        "max_completion_tokens": n, "min_tokens": n, "ignore_eos": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},  # per-chunk completion_tokens
        "return_output_ids_in_sglext": True,  # the only way to get output ids from this API
    }


class Client:
    """One persistent HTTP/1.1 connection (the judge sets a long keep-alive, so connections are reused)."""

    def __init__(self, base_url):
        u = urlsplit(base_url)
        self.host, self.port, self.conn = u.hostname, u.port or 80, None

    def post(self, path, body):
        if self.conn is None:
            self.conn = http.client.HTTPConnection(self.host, self.port, timeout=REQUEST_TIMEOUT_S)
        self.conn.request("POST", path, body, {"Content-Type": "application/json"})
        return self.conn.getresponse()

    def close(self):
        if self.conn:
            self.conn.close()
        self.conn = None


def on_generate(obj, t, rec):
    meta, ids, have = obj.get("meta_info") or {}, obj.get("output_ids") or [], rec["output_ids"]
    total = meta.get("completion_tokens")
    # delta (--incremental-streaming-output) or everything so far: after the first chunk only the latter has len == total
    new = ids[len(have):] if have and len(ids) == total else ids
    rec["prompt_tokens"], rec["cached_tokens"] = meta.get("prompt_tokens"), meta.get("cached_tokens")
    if meta.get("finish_reason"):
        rec["finish_reason"] = meta["finish_reason"].get("type")
    if new:
        have.extend(new)
        rec["chunks"].append([t, len(have)])


def on_chat(obj, t, rec):
    usage, choices = obj.get("usage"), obj.get("choices") or []
    ext = obj.get("sglext") or {}
    if ext.get("output_ids"):
        rec["output_ids"] = ext["output_ids"][0]
    delta = choices[0].get("delta") or {} if choices else {}
    piece = delta.get("content") or delta.get("reasoning_content") or ""
    if choices and choices[0].get("finish_reason"):
        rec["finish_reason"] = choices[0]["finish_reason"]
    if piece:
        rec["text"] += piece
        rec["chunks"].append([t, (usage or {}).get("completion_tokens")])
    if usage:
        rec["prompt_tokens"] = usage.get("prompt_tokens")
        rec["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        rec["usage_completion_tokens"] = usage.get("completion_tokens")


def one_request(client, w, history, user, turn, clock):
    """Send one request, stream the answer, record everything. Never raises."""
    rec = {"user": user, "turn": turn, "prompt_tokens": None, "cached_tokens": None, "output_ids": [], "text": "",
           "chunks": [], "finish_reason": None, "status": None, "error": None, "expected_tokens": w["max_new_tokens"]}
    path, body = request_body(w, history)
    data = json.dumps(body).encode()  # serialised before the clock starts
    handler, done = (on_generate if w["api"] == "generate" else on_chat), False
    t0 = time.perf_counter()
    rec["start_s"] = t0 - clock["t0"]  # from the load start
    try:
        resp = client.post(path, data)
        rec["status"] = resp.status
        if resp.status != 200:
            raise RuntimeError(resp.read(500).decode(errors="replace"))
        for raw in iter(resp.readline, b""):
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                done = True
                break
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError(json.dumps(event["error"]))
            handler(event, time.perf_counter() - t0, rec)
        resp.read()
        if not done:
            raise RuntimeError("stream ended without [DONE]")
    except Exception as e:  # noqa: BLE001  a failed request is recorded, never raised
        rec["error"] = f"{type(e).__name__}: {e}"[:500]
        client.close()
    rec["total_s"] = time.perf_counter() - t0
    n = len(rec["output_ids"]) or rec.get("usage_completion_tokens") or 0
    rec["output_tokens"] = n
    rec["length_ok"] = n == rec["expected_tokens"]
    rec["ttft_s"] = rec["chunks"][0][0] if rec["chunks"] else None
    rec["chunk_t"] = [c[0] for c in rec["chunks"]]  # time of each streamed chunk from the request start
    rec["chunk_tokens"] = [c[1] for c in rec["chunks"]]  # output tokens so far at that chunk (None if unknown)
    del rec["chunks"]
    return rec


def converse(base_url, w, pieces, user, clock, go, out):
    """One user: all turns in order, no think time. The answer (ids or text) joins the history of the next turn."""
    client, history, generate = Client(base_url), [], w["api"] == "generate"
    if not generate:
        history = [{"role": "system", "content": SYSTEM_PROMPT}]
    go.wait()
    for turn, piece in enumerate(pieces, 1):
        if generate:
            history = history + piece
        else:
            history = history + [{"role": "user", "content": piece}]
        rec = one_request(client, w, history, user, turn, clock)
        out.append(rec)
        if generate:
            history = history + rec["output_ids"]
        else:
            history = history + [{"role": "assistant", "content": rec["text"] or "(no answer)"}]
    client.close()


def stats(xs):
    return {"n": len(xs), "p50": percentile(xs, 50), "p90": percentile(xs, 90), "max": max(xs, default=None)}


def summarize(users, wall, recs):
    first = [r["ttft_s"] for r in recs if r["turn"] == 1 and r["ttft_s"] is not None]
    later = [r for r in recs if r["turn"] > 1]
    speeds = []
    for r in recs:  # tokens after the first chunk / time after the first chunk
        if len(r["chunk_t"]) > 1 and r["chunk_t"][-1] > r["chunk_t"][0]:
            speeds.append((r["output_tokens"] - (r["chunk_tokens"][0] or 1)) / (r["chunk_t"][-1] - r["chunk_t"][0]))
    prompt = sum(r["prompt_tokens"] or 0 for r in later)
    out_tokens = sum(r["output_tokens"] for r in recs)
    return {"users": users, "wall_s": wall, "requests": len(recs), "output_tokens": out_tokens,
            "output_tokens_per_s": out_tokens / wall if wall else None,
            "ttft_first_turns_s": stats(first), "ttft_later_turns_s": stats([r["ttft_s"] for r in later if r["ttft_s"] is not None]),
            "cache_hit_rate_later_turns": sum(r["cached_tokens"] or 0 for r in later) / prompt if prompt else None,
            "decode_tokens_per_s_per_request": stats(speeds), "errors": sum(1 for r in recs if r["error"]),
            "wrong_length": sum(1 for r in recs if not r["length_ok"])}


def run(base_url, workload, model_dir, out_dir):
    w = dict(workload)
    salt = w.get("salt", "")
    model_dir = Path(model_dir) if model_dir else None
    count, mode = make_counter(model_dir) if w["api"] == "chat" else (None, "not used (token ids)")
    pool = id_pool(model_dir) if w["api"] == "generate" else None
    choices = {
        "client": "stdlib http.client, one thread and one persistent connection per user; all users start together",
        "turns": "a user sends the next turn as soon as the previous answer is complete (no think time)",
        "turn_tokens": "each later turn adds turn_tokens NEW user tokens on top of the whole history (prompts and answers); "
                       "if the judge's +753 includes the answer, pass turn_tokens = 753 - max_new_tokens",
        "output": "temperature 0, ignore_eos, min_new_tokens = max_new_tokens = exactly max_new_tokens tokens (the judge's ~220 is an average)",
        "prompt_text": "random ids" if pool else f"seeded words from a fixed {len(WORDS)}-word list; prompt length counted by: " + mode,
        "shared_prefix": f"{SHARED_PREFIX_TOKENS} ids shared by all users" if pool else f"system prompt {SYSTEM_PROMPT!r} shared by all users",
        "cache": "every load uses fresh conversations (seed, salt, load index and users in the prompt seed): a load never "
                 "reuses an earlier load's prefix; the server cache is not flushed between loads",
        "salt": salt, "percentile": "linear interpolation", "ttft": "request sent (body already serialised) to the first chunk with a token",
        "output_ids": "output_ids of each streamed event (generate)" if pool else "sglext.output_ids (return_output_ids_in_sglext)",
    }
    loads = []
    for load, users in enumerate(w["users"]):
        pieces = [build_pieces(w, load, users, u, pool, count, salt) for u in range(users)]  # built before the clock starts
        go, clock, outs = threading.Event(), {}, [[] for _ in range(users)]
        threads = [threading.Thread(target=converse, args=(base_url, w, pieces[u], u, clock, go, outs[u])) for u in range(users)]
        for th in threads:
            th.start()
        t0 = clock["t0"] = time.perf_counter()
        go.set()
        for th in threads:
            th.join()
        wall = time.perf_counter() - t0
        recs = [r for o in outs for r in o]
        loads.append({"users": users, "summary": summarize(users, wall, recs), "requests": recs})
        print(f"load {load}: {users} users, {wall:.1f} s, {loads[-1]['summary']['errors']} errors", file=sys.stderr)
    result = {"workload": workload, "choices": choices, "loads": loads}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "loadgen.json").write_text(json.dumps(result))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p.add_argument("--users", default="1")
    p.add_argument("--turns", type=int, default=3)
    p.add_argument("--first-tokens", type=int, default=74160)
    p.add_argument("--turn-tokens", type=int, default=753)
    p.add_argument("--max-new-tokens", type=int, default=220)
    p.add_argument("--api", choices=("chat", "generate"), default="chat")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--salt", default="")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--out-dir", default=".")
    a = p.parse_args()
    w = {"users": [int(u) for u in a.users.split(",")], "turns": a.turns, "first_tokens": a.first_tokens, "turn_tokens": a.turn_tokens,
         "max_new_tokens": a.max_new_tokens, "api": a.api, "seed": a.seed}
    if a.salt:
        w["salt"] = a.salt
    for load in run(a.base_url, w, a.model_dir, a.out_dir)["loads"]:
        print(json.dumps(load["summary"]))


if __name__ == "__main__":
    main()
