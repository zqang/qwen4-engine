"""Server check with the GPU-free mock engine (PLAN.md 4.5): routes, status codes, stream order, prompt reuse.
Run on alvin-desktop (needs the model file for the tokenizer; no GPU, no hold):
  python -I -X utf8 tests/server_check.py build/q4e.exe MODEL.gguf
"""
import http.client
import json
import subprocess
import sys
import time

exe, model = sys.argv[1], sys.argv[2]
PORT = 25192
fails = 0


def check(cond, what):
    global fails
    if not cond:
        fails += 1
        print("FAIL", what)


def req(method, path, body=None, raw=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    data = raw.encode() if raw is not None else (json.dumps(body).encode() if body is not None else None)
    c.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
    r = c.getresponse()
    text = r.read().decode("utf-8")
    if (r.getheader("Content-Type") or "").startswith("text/event-stream"):
        return r.status, [ln[5:].strip() for ln in text.split("\n") if ln.startswith("data:")]
    try:
        return r.status, json.loads(text)
    except ValueError:
        return r.status, text


srv = subprocess.Popen([exe, "-m", model, "--port", str(PORT), "-c", "4096", "--mock", "--alias", "q4e-mock", "--jinja", "-ngl", "99"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                       env={"Q4E_TEST_LOAD_DELAY_MS": "1500", **__import__("os").environ})
try:
    t0 = time.time()
    saw503 = False
    while time.time() - t0 < 60:
        try:
            st, b = req("GET", "/health")
            saw503 |= st == 503
            if st == 200:
                break
            st2, b2 = req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]})
            check(st2 == 503 and b2["error"]["message"] == "Loading model", f"chat while loading: {st2} {b2}")
        except OSError:
            pass
        time.sleep(0.1)
    check(saw503, "/health answered 503 while loading")
    check(b == {"status": "ok"}, f"/health body {b}")
    st, b = req("GET", "/v1/models")
    check(st == 200 and b["data"][0]["id"] == "q4e-mock", f"/v1/models {b}")
    U = [{"role": "user", "content": "Hi"}]
    # thinking on (default): reasoning then content
    st, b = req("POST", "/v1/chat/completions", {"messages": U, "max_tokens": 64})
    m = b["choices"][0]["message"]
    check(st == 200 and m.get("reasoning_content") == "Mock reasoning." and m["content"] == "Hello from the q4e mock engine.", f"chat: {b}")
    check(b["choices"][0]["finish_reason"] == "stop" and b["object"] == "chat.completion", f"chat finish/object: {b}")
    check(b["usage"]["prompt_tokens"] > 0 and b["usage"]["completion_tokens"] > 0, f"usage {b['usage']}")
    # thinking off
    st, b = req("POST", "/v1/chat/completions", {"messages": U, "chat_template_kwargs": {"enable_thinking": False}})
    m = b["choices"][0]["message"]
    check(m["content"] == "Hello from the q4e mock engine." and "reasoning_content" not in m, f"chat think off: {b}")
    # a second identical request reuses the saved prompt state
    st, b = req("POST", "/v1/chat/completions", {"messages": U, "chat_template_kwargs": {"enable_thinking": False}})
    check(b["usage"]["prompt_tokens_details"]["cached_tokens"] == b["usage"]["prompt_tokens"] - 1, f"prompt reuse: {b['usage']}")
    # length
    st, b = req("POST", "/v1/chat/completions", {"messages": U, "max_tokens": 2, "chat_template_kwargs": {"enable_thinking": False}})
    check(b["choices"][0]["finish_reason"] == "length" and b["usage"]["completion_tokens"] == 2, f"length: {b}")
    # stop string
    st, b = req("POST", "/v1/chat/completions", {"messages": U, "stop": ["q4e"], "chat_template_kwargs": {"enable_thinking": False}})
    check(b["choices"][0]["message"]["content"] == "Hello from the ", f"stop: {b['choices'][0]}")
    # stream with usage
    st, ev = req("POST", "/v1/chat/completions", {"messages": U, "stream": True, "stream_options": {"include_usage": True}})
    check(st == 200 and ev[-1] == "[DONE]", f"stream end {ev[-2:]}")
    js = [json.loads(e) for e in ev[:-1]]
    check(js[0]["choices"][0]["delta"].get("role") == "assistant", f"first chunk {js[0]}")
    rc = "".join(j["choices"][0]["delta"].get("reasoning_content", "") for j in js if j["choices"])
    ct = "".join(j["choices"][0]["delta"].get("content") or "" for j in js if j["choices"])
    check(rc == "Mock reasoning." and ct == "Hello from the q4e mock engine.", f"stream text {rc!r} {ct!r}")
    check(js[-2]["choices"][0]["finish_reason"] == "stop", f"finish chunk {js[-2]}")
    check(js[-1]["choices"] == [] and "usage" in js[-1], f"usage chunk {js[-1]}")
    # stream with a stop string: nothing past it is sent
    st, ev = req("POST", "/v1/chat/completions", {"messages": U, "stream": True, "stop": "mock", "chat_template_kwargs": {"enable_thinking": False}})
    ct = "".join(json.loads(e)["choices"][0]["delta"].get("content") or "" for e in ev[:-1] if json.loads(e)["choices"])
    check(ct == "Hello from the q4e ", f"stream stop {ct!r}")
    # completions
    st, b = req("POST", "/v1/completions", {"prompt": "Hello", "max_tokens": 4})
    check(st == 200 and b["object"] == "text_completion" and isinstance(b["choices"][0]["text"], str), f"completions {b}")
    # tokenize / detokenize / apply-template
    st, b = req("POST", "/tokenize", {"content": "Hello <|im_start|>"})
    check(st == 200 and b["tokens"][-1] == 248045, f"tokenize {b}")
    st, d = req("POST", "/detokenize", {"tokens": b["tokens"]})
    check(d.get("content") == "Hello <|im_start|>", f"detokenize {d}")
    st, b = req("POST", "/apply-template", {"messages": U})
    check(b.get("prompt", "").endswith("<|im_start|>assistant\n<think>"), f"apply-template {b}")
    # errors
    st, b = req("POST", "/v1/chat/completions", raw="{not json")
    check(st == 400, f"bad json {st} {b}")
    st, b = req("POST", "/v1/chat/completions", {"max_tokens": 3})
    check(st == 400 and "messages" in b["error"]["message"], f"no messages {st} {b}")
    st, b = req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "word " * 5000}]})
    check(st == 400 and b["error"]["type"] == "exceed_context_size_error", f"too long {st} {b}")
    st, b = req("GET", "/nope")
    check(st == 404, f"404 {st}")
finally:
    srv.terminate()
    out = srv.communicate(timeout=30)[0]
print(out[-1500:])
print("server_check:", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
