"""Speed and sanity test for an OpenAI-compatible server (q4e or llama-server).

usage: python -I bench.py BASE_URL OUT.json
  12 prompts, greedy, 512-token answers, thinking off -> decode tok/s (first to last token);
  2 long prompts (~2.3K and ~9.4K tokens, a fresh nonce each) -> prompt read tok/s (prompt tokens / time to first token);
  6 sanity checks (arithmetic, date, logic, code trace, units, two parallel tool calls).
"""
import json
import random
import statistics
import sys
import time
import urllib.request

BASE, OUT = sys.argv[1].rstrip("/"), sys.argv[2]
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}

PROMPTS = [
    "Explain how a hash table handles collisions. Describe two methods and when each is better.",
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and three asserts.",
    "Summarize the main causes of the 1929 stock market crash in five bullet points.",
    "Write a polite email to a landlord asking them to fix a leaking kitchen tap this week.",
    "Compare TCP and UDP for a video call app. Which parts should use which, and why?",
    "Plan a three-day trip to Kyoto for a first-time visitor who likes temples and food.",
    "Explain the difference between a process and a thread, with one example of each.",
    "Write a SQL query that finds the top 5 customers by total order value, then explain each clause.",
    "Explain how photosynthesis works to a 12-year-old.",
    "Give a step-by-step guide to create SSH keys on Windows and use them with GitHub.",
    "Write the opening of a short story, about 150 words, about an old lighthouse keeper.",
    "List the pros and cons of microservices compared with a monolith for a team of five developers.",
]

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "get_time", "description": "Current local time in a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
]

SANITY = [
    ("arithmetic", "What is 17 * 23 + 144 / 12? Answer with the number only.", lambda t: "403" in t),
    ("date", "What day of the week was 1 January 2026? Answer with the day name only.", lambda t: "thursday" in t.lower()),
    ("logic", "Alice is older than Bob. Bob is older than Carol. Who is the youngest? Answer with the name only.",
     lambda t: "carol" in t.lower()),
    ("code trace", "What does this Python code print? Answer with the output only.\n\nx = [1, 2, 3]\ny = x\ny.append(4)\nprint(len(x), sum(x))",
     lambda t: "4 10" in t),
    ("units", "How many seconds are in 2.5 hours? Answer with the number only.", lambda t: "9000" in t.replace(",", "")),
]

WORDS = ("river bridge garden window market teacher engine harbor letter mountain lantern forest kitchen station "
         "library meadow captain silver orchard village thunder pencil compass blanket ladder canyon whistle "
         "harvest carpet rocket violin marble bakery tunnel island feather castle pocket saddle tower anchor").split()


def stream(body):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    text, calls, usage, finish = [], {}, None, None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            for c in chunk.get("choices") or []:
                d = c.get("delta") or {}
                got = False
                if d.get("content"):
                    text.append(d["content"])
                    got = True
                if d.get("reasoning_content"):
                    got = True
                for tc in d.get("tool_calls") or []:
                    e = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    f = tc.get("function") or {}
                    e["name"] += f.get("name") or ""
                    e["arguments"] += f.get("arguments") or ""
                    got = True
                if got:
                    last = time.perf_counter()
                    first = first or last
                finish = c.get("finish_reason") or finish
    return {"ttft": (first - t0) if first else None, "span": (last - first) if first else None,
            "text": "".join(text), "calls": list(calls.values()), "usage": usage, "finish": finish}


def chat(content, **extra):
    return stream({"messages": [{"role": "user", "content": content}], "temperature": 0, **NO_THINK, **extra})


def long_prompt(words, seed):
    rng = random.Random(seed)
    lines = [f"Item {i}: " + " ".join(rng.choice(WORDS) for _ in range(11)) + "." for i in range(words // 12)]
    nonce = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(16))
    return f"Run {nonce}. Below is a list of items.\n\n" + "\n".join(lines) + "\n\nHow many items are in the list? Answer with one number."


def main():
    res = {"base": BASE, "decode": [], "prefill": [], "sanity": []}
    chat("Say hello in one word.", max_tokens=8)                                     # warm-up, not counted
    for i, p in enumerate(PROMPTS):
        r = chat(p, max_tokens=512)
        n = (r["usage"] or {}).get("completion_tokens", 0)
        rate = (n - 1) / r["span"] if r["span"] and n > 1 else None
        res["decode"].append({"i": i, "tokens": n, "tok_s": rate, "ttft": r["ttft"], "finish": r["finish"], "head": r["text"][:160]})
        print(f"decode {i:2d}: {n:4d} tokens  {rate or 0:6.1f} tok/s  ttft {r['ttft']:.2f} s", flush=True)
    for words, seed in ((1750, 1), (7200, 2), (1750, 3), (7200, 4)):
        r = chat(long_prompt(words, seed), max_tokens=8)
        pt = (r["usage"] or {}).get("prompt_tokens", 0)
        res["prefill"].append({"prompt_tokens": pt, "ttft": r["ttft"], "tok_s": pt / r["ttft"] if r["ttft"] else None, "answer": r["text"][:40]})
        print(f"prefill: {pt:5d} tokens in {r['ttft']:.2f} s = {pt / r['ttft']:7.1f} tok/s", flush=True)
    for name, q, ok in SANITY:
        r = chat(q, max_tokens=64)
        res["sanity"].append({"name": name, "ok": bool(ok(r["text"])), "answer": r["text"][:80]})
    r = chat("What is the weather in Paris and the local time in Tokyo? Use the tools, both at once.", max_tokens=256, tools=TOOLS)
    names = sorted(c["name"] for c in r["calls"])
    try:
        cities = sorted(json.loads(c["arguments"]).get("city", "") for c in r["calls"])
    except ValueError:
        cities = []
    res["sanity"].append({"name": "2 tool calls", "ok": names == ["get_time", "get_weather"] and cities == ["Paris", "Tokyo"],
                          "answer": json.dumps(r["calls"])[:160]})
    for s in res["sanity"]:
        print(f"sanity {s['name']:12s} {'PASS' if s['ok'] else 'FAIL'}  {s['answer']!r}", flush=True)
    rates = [d["tok_s"] for d in res["decode"] if d["tok_s"]]
    res["summary"] = {"decode_median": statistics.median(rates), "decode_min": min(rates), "decode_max": max(rates),
                      "prefill": [(p["prompt_tokens"], round(p["tok_s"], 1)) for p in res["prefill"]],
                      "sanity_pass": sum(s["ok"] for s in res["sanity"]), "sanity_total": len(res["sanity"])}
    print("SUMMARY", json.dumps(res["summary"]), flush=True)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
