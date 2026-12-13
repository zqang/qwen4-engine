"""HTTP API goldens from llama-server b13171 (PLAN.md 3.9, 4.5): raw responses of every route q4e serves, for the
response shapes, status codes and error bodies. Greedy (temperature 0) and short, so a CPU-only server is enough. Starts
the server on side port 25191 itself; run on alvin-desktop inside tools/hold.sh:
  python -I -X utf8 tools/api_goldens.py tests/golden/api.json
Each case: method, path, request body (or raw text), status, headers that matter, and the body: JSON, or for a
stream the list of SSE "data:" payloads.
"""
import http.client
import json
import os
import subprocess
import sys
import time

LLAMA = "C:/llama/b13171/llama-server.exe"
MODEL = "C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
PORT = 25191
out = sys.argv[1]

U = [{"role": "user", "content": "Say hello in five words."}]
OFF = {"chat_template_kwargs": {"enable_thinking": False}}
G = {"temperature": 0, "max_tokens": 12}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                                                          "required": ["city"]}}}]
W = [{"role": "user", "content": "What is the weather in Paris for 3 days? Use the tool."}]
CASES = [
    ("GET", "/health", None),
    ("GET", "/v1/models", None),
    ("GET", "/models", None),
    ("GET", "/props", None),
    ("GET", "/nope", None),
    ("POST", "/v1/chat/completions", {"messages": U, **G}),
    ("POST", "/v1/chat/completions", {"messages": U, **G, **OFF}),
    ("POST", "/v1/chat/completions", {"messages": U, **G, **OFF, "stream": True}),
    ("POST", "/v1/chat/completions", {"messages": U, **G, "stream": True, "stream_options": {"include_usage": True}}),
    ("POST", "/v1/chat/completions", {"messages": U, **G, **OFF, "stop": ["hello", "Hello"]}),
    ("POST", "/v1/chat/completions", {"messages": U, **G, **OFF, "stop": "Hello", "stream": True}),
    ("POST", "/v1/chat/completions", {"messages": U, "temperature": 0, "max_tokens": 1, **OFF}),
    ("POST", "/v1/chat/completions", {"messages": W, "temperature": 0, "max_tokens": 60, "tools": TOOLS, "tool_choice": "required", **OFF}),
    ("POST", "/v1/chat/completions", {"messages": W, "temperature": 0, "max_tokens": 60, "tools": TOOLS, "tool_choice": "required", **OFF,
                                      "stream": True, "stream_options": {"include_usage": True}}),
    ("POST", "/v1/chat/completions", {"messages": W, "temperature": 0, "max_tokens": 8, "tools": TOOLS, "tool_choice": "none", **OFF}),
    ("POST", "/v1/chat/completions", {"messages": U, **G, "model": "anything", "seed": 5, "top_k": 1, "n": 1, **OFF}),
    ("POST", "/v1/chat/completions", {"messages": U, **G, "n": 2}),
    ("POST", "/v1/chat/completions", {"messages": U, **G, "logprobs": True, **OFF}),
    ("POST", "/v1/chat/completions", {"messages": U, **G, "response_format": {"type": "json_object"}, **OFF}),
    ("POST", "/v1/chat/completions", {"messages": U, "temperature": 0, "max_tokens": 100000, **OFF}),
    ("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "word " * 5000}], **G}),
    ("POST", "/v1/chat/completions", {**G}),
    ("POST", "/v1/chat/completions", "{not json"),
    ("POST", "/v1/chat/completions", {"messages": U, "max_tokens": 0, **OFF}),
    ("POST", "/v1/chat/completions", {"messages": U, "max_completion_tokens": 3, "temperature": 0, **OFF}),
    ("POST", "/v1/completions", {"prompt": "The capital of France is", "temperature": 0, "max_tokens": 6}),
    ("POST", "/v1/completions", {"prompt": "The capital of France is", "temperature": 0, "max_tokens": 6, "stream": True}),
    ("POST", "/v1/completions", {"prompt": "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>", "temperature": 0, "max_tokens": 6}),
    ("POST", "/v1/embeddings", {"input": "hello"}),
    ("POST", "/tokenize", {"content": "Hello <|im_start|> world 東京"}),
    ("POST", "/tokenize", {"content": "Hello <|im_start|> world", "add_special": True, "parse_special": False}),
    ("POST", "/tokenize", {"content": "Hi 東", "with_pieces": True}),
    ("POST", "/detokenize", {"tokens": [9707, 248045, 1879]}),
    ("POST", "/apply-template", {"messages": U}),
]


def request(method, path, body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    data = None if body is None else (body if isinstance(body, str) else json.dumps(body)).encode()
    c.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
    r = c.getresponse()
    raw = r.read().decode("utf-8", "replace")
    rec = {"status": r.status, "content_type": r.getheader("Content-Type")}
    if rec["content_type"] and rec["content_type"].startswith("text/event-stream"):
        rec["events"] = [ln[5:].strip() for ln in raw.split("\n") if ln.startswith("data:")]
        rec["other_lines"] = [ln for ln in raw.split("\n") if ln and not ln.startswith("data:")]
    else:
        try:
            rec["body"] = json.loads(raw)
        except ValueError:
            rec["text"] = raw
    return rec


log = open(out + ".server.log", "w")
srv = subprocess.Popen([LLAMA, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--no-webui", "-c", "8192", "-np", "1",
                        "-t", "6", "-dev", "none", "-ngl", "0", "--jinja", "--alias", "qwen4-golden"],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), stdout=log, stderr=subprocess.STDOUT)
try:
    t0 = time.time()
    loading = None
    while time.time() - t0 < 600:
        try:
            r = request("GET", "/health", None)
            if loading is None and r["status"] == 503:
                loading = r
            if r["status"] == 200:
                break
        except OSError:
            pass
        if srv.poll() is not None:
            sys.exit(f"llama-server exited {srv.returncode}")
        time.sleep(0.2)
    res = {"loading_health": loading, "cases": []}
    for method, path, body in CASES:
        t = time.time()
        rec = request(method, path, body)
        res["cases"].append({"method": method, "path": path, "request": body, **rec})
        print(f"{method:4s} {path:22s} {rec['status']} {time.time() - t:6.1f}s "
              f"{json.dumps(rec.get('body', rec.get('events', rec.get('text'))), ensure_ascii=False)[:110]}")
finally:
    srv.terminate()
    srv.wait(30)
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", out, len(res["cases"]), "cases")
