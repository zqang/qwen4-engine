"""Chat-shaped token corpora (PLAN.md 4.1), CPU only: a CPU-only llama-server on a side port renders and tokenizes them
exactly as the live server would (/apply-template, then /tokenize with parse_special).
  chat4-*.i32     the 4 trace tasks with their greedy answers (prompt + output)
  tools.i32       3 user turns with tool calls, canned tool results and thinking; the assistant turns are generated
  code30k.i32, prose30k.i32, toolchat30k.i32   ~30K-token prompts (Rust code, prose, a long read_file chat)
Writes data/corpora/*.i32 (int32 ids) and data/corpora/corpora.json (messages, prompt lengths). Needs
data/corpora/machine/ (a git archive of the machine repo) and data/corpora/prose.txt (tools/corpora.sh). Run on alvin-desktop:
    python -I -X utf8 tools/chat_corpora.py
"""
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from trace_tasks import TASKS  # noqa: E402

LLAMA = "C:/llama/b13171"
MODEL = "C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
PORT = 25191
OUT = os.path.join("data", "corpora")
LOW = 0x00004000  # BELOW_NORMAL_PRIORITY_CLASS
TOOLS = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": {p: {"type": "string"}}, "required": [p]}}} for n, d, p in [
    ("get_weather", "Current weather and today's forecast for a city.", "city"),
    ("get_time", "Current local time in a city.", "city"),
    ("search_web", "Search the web and return the top results.", "query"),
    ("read_file", "Read a text file from the user's workspace.", "path")]]
CANNED = {
    "get_weather": lambda a: {"city": a.get("city"), "now": "14 C, light rain", "today": "rain until 15:00, then cloudy, 11-16 C"},
    "get_time": lambda a: {"city": a.get("city"), "local_time": "2026-04-14T21:05:00+09:00"},
    "search_web": lambda a: {"results": [{"title": "Musee du Louvre - Hours", "snippet": "Open 9:00-18:00, Wednesday and Friday "
                                          "until 21:00. Closed Tuesdays."}, {"title": "Louvre tickets", "snippet": "Timed entry, 22 EUR."}]},
    "read_file": lambda a: {"path": a.get("path"), "content": "# Paris trip\n\n- Day 1: arrive 10:00, hotel near Bastille\n"
                                                                "- Day 2: Orsay 10:00, Seine walk\n- Day 3: free\n"},
}
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))


def render(messages, tools=None, gen_prompt=True):
    body = {"messages": messages, "add_generation_prompt": gen_prompt, "chat_template_kwargs": {"enable_thinking": True}}
    if tools:
        body["tools"] = tools
    text = post("/apply-template", body)["prompt"]
    return post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]


def save(name, toks, meta, manifest):
    np.array(toks, dtype=np.int32).tofile(os.path.join(OUT, name + ".i32"))
    manifest[name] = dict(meta, n_tokens=len(toks))
    print(f"{name:12s} {len(toks):6d} tokens", flush=True)


def chat4(manifest):
    for name, prompt, think in TASKS:
        msgs = [{"role": "user", "content": prompt}]
        text = post("/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": think}})["prompt"]
        ptoks = post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
        r = post("/completion", {"prompt": ptoks, "n_predict": 1000, "temperature": 0, "cache_prompt": False,
                                 "return_tokens": True, "samplers": ["top_k"], "top_k": 1})
        save("chat4-" + name, ptoks + r["tokens"], {"prompt_tokens": len(ptoks), "thinking": think}, manifest)


def tools_chat(manifest):
    turns = ["What's the weather in Paris and the local time in Tokyo right now?",
             "Find the Louvre's opening hours and tell me whether it will rain this afternoon while I'm there.",
             "Read notes/trip.md and add a Louvre visit to the plan on the best day."]
    msgs = [{"role": "system", "content": "You are a careful travel assistant. Use the tools when they help."}]
    for t in turns:
        msgs.append({"role": "user", "content": t})
        for _ in range(4):
            r = post("/v1/chat/completions", {"messages": msgs, "tools": TOOLS, "temperature": 0, "max_tokens": 1200,
                                              "chat_template_kwargs": {"enable_thinking": True}})
            m = r["choices"][0]["message"]
            msg = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                msg["reasoning_content"] = m["reasoning_content"]
            if m.get("tool_calls"):
                msg["tool_calls"] = m["tool_calls"]
            msgs.append(msg)
            if not m.get("tool_calls"):
                break
            for tc in m["tool_calls"]:
                f = tc["function"]
                args = json.loads(f.get("arguments") or "{}")
                res = CANNED.get(f["name"], lambda a: {"error": "unknown tool"})(args)
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": json.dumps(res)})
    toks = render(msgs, TOOLS, gen_prompt=False)
    save("tools", toks, {"messages": msgs}, manifest)


def grow(name, head, pieces, wrap, manifest, target=30000):
    """Adds pieces until the rendered prompt has >= target tokens; wrap(list of pieces) -> messages."""
    used, toks = [], []
    step = 8
    i = 0
    while i < len(pieces):
        used.extend(pieces[i:i + step])
        i += step
        toks = render(wrap(used))
        if len(toks) >= target:
            break
        step = max(1, min(8, int(step * (target - len(toks)) / max(1, len(toks)) + 1)))
    save(name, toks, {"head": head, "pieces": len(used)}, manifest)


def main():
    os.makedirs(OUT, exist_ok=True)
    log = open(os.path.join(OUT, "server.log"), "w")
    srv = subprocess.Popen([f"{LLAMA}/llama-server.exe", "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
                            "-c", "8192", "-np", "1", "-t", "4", "-dev", "none", "-ngl", "0", "--jinja"],
                           env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=LOW)
    manifest = {}
    try:
        for _ in range(600):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status == 200:
                    break
            except Exception:
                pass
            if srv.poll() is not None:
                sys.exit(f"llama-server exited {srv.returncode}; see {OUT}/server.log")
            time.sleep(1)
        t0 = time.time()
        # the three long prompts first: no generation
        rs = sorted(glob.glob(os.path.join(OUT, "machine", "crates", "*", "src", "**", "*.rs"), recursive=True))
        code = [f"// file: {os.path.relpath(p, os.path.join(OUT, 'machine'))}\n{open(p, encoding='utf-8').read()}" for p in rs]
        head = "Review this Rust code. List real bugs with file and line, most severe first.\n\n"
        grow("code30k", head, code, lambda u: [{"role": "user", "content": head + "\n\n".join(u)}], manifest)
        prose = open(os.path.join(OUT, "prose.txt"), encoding="utf-8").read().split("\n \n")
        head = "Summarise each of the following articles in two sentences.\n\n"
        grow("prose30k", head, prose, lambda u: [{"role": "user", "content": head + "\n \n".join(u)}], manifest)
        docs = []
        for p in ["docs/ARCHITECTURE.md", "docs/gateway.md", "docs/windows.md"]:
            s = open(os.path.join(OUT, "machine", p), encoding="utf-8").read()
            docs += [(p, k, s[k:k + 6000]) for k in range(0, len(s), 6000)]

        def toolchat(u):
            m = [{"role": "system", "content": "You are a coding agent with file tools."},
                 {"role": "user", "content": "Read the design docs and explain how the gateway routes a request to a service."}]
            for j, (p, k, s) in enumerate(u):
                m.append({"role": "assistant", "content": f"Reading {p} from offset {k}.",
                          "tool_calls": [{"id": f"call_{j}", "type": "function",
                                          "function": {"name": "read_file", "arguments": json.dumps({"path": f"{p}@{k}"})}}]})
                m.append({"role": "tool", "tool_call_id": f"call_{j}", "content": s})
            return m
        grow("toolchat30k", "read_file chat", docs, lambda u: toolchat(u), manifest)
        print(f"long prompts done in {time.time() - t0:.0f} s", flush=True)
        tools_chat(manifest)
        print(f"tools done in {time.time() - t0:.0f} s", flush=True)
        chat4(manifest)
        print(f"chat4 done in {time.time() - t0:.0f} s", flush=True)
    finally:
        srv.terminate()
        srv.wait(30)
        json.dump(manifest, open(os.path.join(OUT, "corpora.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    log.close()


if __name__ == "__main__":
    main()
