"""Context-end test (PLAN.md 4.4) against a running server: a greedy count that fills the context to the last cell must
end with finish_reason "length" after exactly n_ctx - prompt tokens; and max_tokens 1..7 must give exactly that many.
usage: python -I -X utf8 tools/ctxend.py BASE_URL [--left N]   (N: tokens left for generation, default 64)
Prints one JSON line with the counts and a hash of each text (two servers, or MTP on and off, must match).
"""
import hashlib
import json
import sys
import urllib.request

base = sys.argv[1]
left = int(sys.argv[sys.argv.index("--left") + 1]) if "--left" in sys.argv else 64


def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=7200))


def count(n):
    return "Counting: " + ", ".join(str(i) for i in range(1, n + 1)) + ","


def ntok(text):
    return len(post("/tokenize", {"content": text, "add_special": True})["tokens"])


n_ctx = json.load(urllib.request.urlopen(base + "/props", timeout=60))["default_generation_settings"]["n_ctx"]
lo, hi = 1, 1
while ntok(count(hi)) < n_ctx - left:
    lo, hi = hi, hi * 2
while lo < hi:  # the largest count whose prompt leaves at least `left` cells
    mid = (lo + hi + 1) // 2
    lo, hi = (mid, hi) if ntok(count(mid)) <= n_ctx - left else (lo, mid - 1)
prompt = count(lo)
np_ = ntok(prompt)
res = {"n_ctx": n_ctx, "prompt_tokens": np_}
r = post("/v1/completions", {"prompt": prompt, "max_tokens": 100000, "temperature": 0, "cache_prompt": False})
c = r["choices"][0]
res["end"] = {"finish": c["finish_reason"], "tokens": r["usage"]["completion_tokens"], "want": n_ctx - np_,
              "sha": hashlib.sha256(c["text"].encode()).hexdigest()[:16], "tail": c["text"][-40:]}
res["max_tokens"] = []
for m in range(1, 8):
    r = post("/v1/completions", {"prompt": count(40), "max_tokens": m, "temperature": 0})
    res["max_tokens"].append([m, r["usage"]["completion_tokens"], r["choices"][0]["finish_reason"],
                              hashlib.sha256(r["choices"][0]["text"].encode()).hexdigest()[:8]])
res["pass"] = (res["end"]["finish"] == "length" and res["end"]["tokens"] == res["end"]["want"]
               and all(m == n and f == "length" for m, n, f, _ in res["max_tokens"]))
print(json.dumps(res))
