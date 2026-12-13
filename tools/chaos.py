"""Chaos tests (PLAN.md 4.5, M4) against a running server on alvin-desktop: client disconnect mid-stream, 2 concurrent
requests, a prompt longer than the context (400), malformed JSON (400), a 4 MiB body nested 100,000 levels deep (400,
no crash), then MINUTES of random load (chat, completion, stream, tools, disconnects) with the server's commit and the
GPU's used memory sampled every 30 s. After each test /health must answer 200 and a short request must work.
usage: python -I -X utf8 tools/chaos.py BASE_URL PID [MINUTES]   (PID: the server process, for its commit; default 20)
Prints one JSON line; "pass" is false if any test failed or commit / VRAM grew by more than 256 MiB under load.
"""
import http.client
import json
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

base, pid = sys.argv[1].rstrip("/"), int(sys.argv[2])
minutes = float(sys.argv[3]) if len(sys.argv) > 3 else 20
host, port = base.split("//")[1].split(":")
port = int(port)
res = {}


def post(path, body, raw=None, timeout=1800):
    data = raw if raw is not None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:300].decode("utf-8", "replace")


def chat(text, n=16, **kw):
    return post("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0,
                                         "chat_template_kwargs": {"enable_thinking": False}, **kw})


def alive():
    try:
        ok = urllib.request.urlopen(base + "/health", timeout=30).status == 200
        s, r = chat("Say hi.", 4)
        return ok and s == 200 and r["usage"]["completion_tokens"] > 0
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def stream_cut(n_lines, text="Write a long story about a fox."):  # read n_lines SSE lines, then drop the connection
    c = http.client.HTTPConnection(host, port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": 2000,
                                                          "stream": True, "chat_template_kwargs": {"enable_thinking": False}}),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    got = 0
    while got < n_lines:
        ln = r.fp.readline()
        if not ln:  # the stream ended first
            break
        got += ln.startswith(b"data:")
    c.sock.close()
    return got


def commit_mib():
    ps = f"[math]::Round((Get-Process -Id {pid}).PagedMemorySize64 / 1MB)"
    o = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout.split()
    return int(o[0]) if o else None


def vram_mib():
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
    return int(o[0]) if o else None


# 1. disconnect mid-stream
t = time.time()
res["disconnect"] = {"lines": stream_cut(5), "alive": alive(), "s": round(time.time() - t, 1)}
# 2. two concurrent requests (the second waits in the queue)
out = [None, None]
th = [threading.Thread(target=lambda k=k: out.__setitem__(k, chat(f"Count from 1 to {20 + k}.", 96))) for k in range(2)]
[x.start() for x in th]
[x.join() for x in th]
res["concurrent"] = {"status": [o[0] for o in out], "tokens": [o[1]["usage"]["completion_tokens"] if o[0] == 200 else None for o in out],
                     "alive": alive()}
# 3. a prompt longer than the context
n_ctx = json.load(urllib.request.urlopen(base + "/props", timeout=60))["default_generation_settings"]["n_ctx"]
s, r = chat("word " * (n_ctx + 1000), 4)
res["too_long"] = {"status": s, "body": str(r)[:120], "alive": alive()}
# 4. malformed JSON
s, r = post("/v1/chat/completions", None, raw=b'{"messages": [{"role": "user", "content": "hi"}')
res["bad_json"] = {"status": s, "alive": alive()}
# 5. 4 MiB body nested 100,000 levels deep
deep = b'{"messages": ' + b"[" * 100000 + b"]" * 100000 + b"}"
deep += b" " * (4 * 1024 * 1024 - len(deep))
s, r = post("/v1/chat/completions", None, raw=deep)
res["deep"] = {"status": s, "bytes": len(deep), "alive": alive()}
# 6. random load
rng = random.Random(7)
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
samples, counts, errors = [], {}, []
t_end, t_next = time.time() + 60 * minutes, 0
while time.time() < t_end:
    if time.time() >= t_next:
        samples.append((round(time.time()), commit_mib(), vram_mib()))
        t_next = time.time() + 30
    kind = rng.choice(["chat", "chat", "completion", "stream", "cut", "tools", "think"])
    counts[kind] = counts.get(kind, 0) + 1
    try:
        if kind == "chat":
            s, _ = chat(rng.choice(["Explain TCP slow start.", "Name 5 rivers.", "Translate 'good morning' to French."]), rng.randint(1, 300))
        elif kind == "completion":
            s, _ = post("/v1/completions", {"prompt": "The history of the bicycle", "max_tokens": rng.randint(1, 200), "temperature": 0.8})
        elif kind == "stream":
            s = 200 if stream_cut(rng.randint(1, 40)) else 0
        elif kind == "cut":
            s = 200 if stream_cut(rng.randint(1, 3)) else 0
        elif kind == "tools":
            s, _ = chat("What's the weather in " + rng.choice(["Oslo", "Lima", "Hanoi"]) + "?", 200, tools=tools, temperature=1.0)
        else:
            s, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Is 391 prime?"}], "max_tokens": rng.randint(50, 800)})
        if s != 200:
            errors.append([kind, s])
    except Exception as e:
        errors.append([kind, f"{type(e).__name__}: {e}"[:120]])
samples.append((round(time.time()), commit_mib(), vram_mib()))
warm = samples[min(2, len(samples) - 1):]  # after the first minute
grow_c = max(x[1] for x in warm) - warm[0][1]
grow_v = max(x[2] for x in warm) - warm[0][2]
res["load"] = {"minutes": minutes, "requests": counts, "errors": errors[:10], "n_errors": len(errors), "commit_mib": [warm[0][1], max(x[1] for x in warm)],
               "vram_mib": [warm[0][2], max(x[2] for x in warm)], "alive": alive()}
ok = all(v.get("alive") is True for v in res.values())
ok = ok and res["disconnect"]["lines"] == 5 and res["concurrent"]["status"] == [200, 200] and res["too_long"]["status"] == 400
ok = ok and res["bad_json"]["status"] == 400 and res["deep"]["status"] == 400 and not errors and grow_c <= 256 and grow_v <= 256
res["pass"] = ok
print(json.dumps(res))
