"""TTFT checks for PLAN.md M3 against an OpenAI-compatible server (llama-server or q4e), thinking off:
  short: a ~30-token prompt, median TTFT of 5 (after one warm-up): warm = the same prompt (prefix cache), cold = a new
         nonce first each time (nothing cached);
  turn2: a ~10K-token chat (turn 1, 16 tokens), then the same chat + that answer + a short question (turn 2): the
         second TTFT must be < 1 s, because the server reuses the cached prefix.

usage: python -I tools/ttft.py BASE_URL
Prints one JSON line.
"""
import json
import random
import statistics
import sys
import time
import urllib.request

BASE = sys.argv[1].rstrip("/")
WORDS = ("river bridge garden window market teacher engine harbor letter mountain lantern forest kitchen station "
         "library meadow captain silver orchard village thunder pencil compass blanket ladder canyon whistle").split()


def ttft(messages, max_tokens):
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, text, usage = None, [], None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            chunk = json.loads(line[5:])
            usage = chunk.get("usage") or usage
            for c in chunk.get("choices") or []:
                if (c.get("delta") or {}).get("content"):
                    first = first or time.perf_counter()
                    text.append(c["delta"]["content"])
    return (first - t0) if first else None, "".join(text), usage or {}


res = {"base": BASE}
short = [{"role": "user", "content": "Name three primary colours and say which two make green. Answer in one short sentence."}]
ttft(short, 4)
runs = [ttft(short, 4) for _ in range(5)]
res["short_prompt_tokens"] = runs[0][2].get("prompt_tokens")
res["short_ttft_median"] = round(statistics.median(r[0] for r in runs), 4)
cold = [ttft([{"role": "user", "content": f"[{k * 7919 % 9973}] " + short[0]["content"]}], 4) for k in range(1, 6)]
res["short_cold_prompt_tokens"] = cold[0][2].get("prompt_tokens")
res["short_cold_ttft_median"] = round(statistics.median(r[0] for r in cold), 4)

rng = random.Random(7)
nonce = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(16))
items = "\n".join(f"Item {i}: " + " ".join(rng.choice(WORDS) for _ in range(11)) + "." for i in range(700))
chat = [{"role": "user", "content": f"Run {nonce}. Here is a list of items.\n\n{items}\n\nWhich item numbers mention a rocket? Say none if none."}]
t1, a1, u1 = ttft(chat, 16)
chat2 = chat + [{"role": "assistant", "content": a1}, {"role": "user", "content": "Now name the first item's third word."}]
t2, a2, u2 = ttft(chat2, 16)
res["turn1"] = {"prompt_tokens": u1.get("prompt_tokens"), "ttft": round(t1, 3), "answer": a1[:60]}
res["turn2"] = {"prompt_tokens": u2.get("prompt_tokens"), "cached": (u2.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "ttft": round(t2, 3), "answer": a2[:60], "pass": t2 < 1.0}
print(json.dumps(res))
