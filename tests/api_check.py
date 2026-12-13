"""Replay tests/golden/api.json (llama-server b13171's answers, tools/api_goldens.py) against q4e --mock and compare.
Run on alvin-desktop (the model file is read for the tokenizer only; no GPU):
  python -I -X utf8 tests/api_check.py build/q4e.exe MODEL.gguf
Equal in full: status, content type, error bodies, /tokenize, /detokenize, /apply-template. Generation responses
(the mock's text differs): the same keys in the same order with the same value types, recursively; for streams the
first event, the last two before [DONE], and [DONE] itself. Cases the mock cannot imitate are listed in SKIP.
"""
import http.client
import json
import os
import subprocess
import sys
import time

exe, model = sys.argv[1], sys.argv[2]
PORT = 25193
G = json.load(open(os.path.join(os.path.dirname(__file__), "golden", "api.json"), encoding="utf-8"))
# documented v1 differences (PLAN.md 3.9): q4e answers 400 here, llama-server generates
SKIP = {"logprobs", "response_format"}
diffs = 0


def shape(v):
    if isinstance(v, dict):
        return {"{}": [(k, shape(x)) for k, x in v.items()]}
    if isinstance(v, list):
        return {"[]": shape(v[0]) if v else None}
    if isinstance(v, bool) or v is None:
        return type(v).__name__
    return "num" if isinstance(v, (int, float)) else type(v).__name__


def cmp(want, got, path, out):
    if isinstance(want, dict) and isinstance(got, dict) and "{}" in want and "{}" in got:
        wk, gk = [k for k, _ in want["{}"]], [k for k, _ in got["{}"]]
        for k in wk:
            if k not in gk:
                out.append(f"{path}.{k}: missing")
        for k in gk:
            if k not in wk:
                out.append(f"{path}.{k}: extra")
        common = [k for k in wk if k in gk]
        if common != [k for k in gk if k in wk]:
            out.append(f"{path}: key order {[k for k in gk if k in wk]} != {common}")
        wd, gd = dict(want["{}"]), dict(got["{}"])
        for k in common:
            cmp(wd[k], gd[k], f"{path}.{k}", out)
    elif isinstance(want, dict) and isinstance(got, dict) and "[]" in want and "[]" in got:
        if want["[]"] is not None and got["[]"] is not None:
            cmp(want["[]"], got["[]"], path + "[0]", out)
    elif want != got:
        out.append(f"{path}: {json.dumps(want)[:80]} != {json.dumps(got)[:80]}")


def req(method, path, body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
    data = None if body is None else (body.encode() if isinstance(body, str) else json.dumps(body).encode())
    c.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
    r = c.getresponse()
    ct, text = r.getheader("Content-Type") or "", r.read().decode("utf-8")
    if ct.startswith("text/event-stream"):
        return r.status, ct, [ln[5:].strip() for ln in text.split("\n") if ln.startswith("data:")]
    try:
        return r.status, ct, json.loads(text)
    except ValueError:
        return r.status, ct, text


def name_of(c):
    r = c["request"] if isinstance(c["request"], dict) else {}
    for k in ("logprobs", "response_format", "n", "tools", "stream", "stop", "max_tokens"):
        if k in r:
            return k
    return c["path"]


srv = subprocess.Popen([exe, "-m", model, "--port", str(PORT), "-c", "8192", "--mock", "--alias", "qwen4-golden", "--jinja"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                       env={"Q4E_TEST_LOAD_DELAY_MS": "1500", **os.environ})
try:
    t0, load = time.time(), None
    while time.time() - t0 < 60:
        try:
            st, ct, b = req("GET", "/health", None)
            if st == 503 and load is None:
                load = (st, ct, b)
            if st == 200:
                break
        except OSError:
            pass
        time.sleep(0.05)
    w = G["loading_health"]
    if load is None or [load[0], load[1], load[2]] != [w["status"], w["content_type"], w["body"]]:
        diffs += 1
        print(f"DIFF loading /health: want {w} got {load}")
    for i, c in enumerate(G["cases"]):
        tag = f"#{i} {c['method']} {c['path']} ({name_of(c)})"
        if isinstance(c["request"], dict) and SKIP & set(c["request"]):
            print(f"skip {tag}: documented v1 difference")
            continue
        st, ct, got = req(c["method"], c["path"], c["request"])
        want = c.get("body", c.get("events"))
        out = []
        if st != c["status"]:
            out.append(f"status {st} != {c['status']}")
        if ct != c["content_type"]:
            out.append(f"content type {ct!r} != {c['content_type']!r}")
        exact = c["status"] >= 400 or c["path"] in ("/tokenize", "/detokenize", "/apply-template", "/health")
        if exact:
            if got != want:
                out.append(f"body {json.dumps(got, ensure_ascii=False)[:200]} != {json.dumps(want, ensure_ascii=False)[:200]}")
        elif isinstance(want, list) and isinstance(got, list):
            if not got or got[-1] != "[DONE]":
                out.append("stream does not end with [DONE]")
            wj = [json.loads(e) for e in want if e != "[DONE]"]
            gj = [json.loads(e) for e in got if e != "[DONE]"]
            for label, wi, gi in (("first", 0, 0), ("last-1", -2, -2), ("last", -1, -1)):
                if len(wj) >= 2 and len(gj) >= 2:
                    cmp(shape(wj[wi]), shape(gj[gi]), f"event {label}", out)
        else:
            cmp(shape(want), shape(got), "body", out)
        # values that come from the model file or the template, not from the run
        if c["path"] in ("/v1/models", "/models") and isinstance(got, dict):
            for k in ("vocab_type", "n_vocab", "n_ctx", "n_ctx_train", "n_embd", "n_params", "size", "ftype"):
                if got.get("data", [{}])[0].get("meta", {}).get(k) != want["data"][0]["meta"][k]:
                    out.append(f"meta.{k}: {got.get('data', [{}])[0].get('meta', {}).get(k)} != {want['data'][0]['meta'][k]}")
        if c["path"] == "/props" and isinstance(got, dict):
            for k in ("model_ftype", "chat_template", "chat_template_caps", "bos_token", "eos_token", "total_slots"):
                if got.get(k) != want[k]:
                    out.append(f"{k}: {json.dumps(got.get(k))[:80]} != {json.dumps(want[k])[:80]}")
            if got.get("default_generation_settings") != want["default_generation_settings"]:
                out.append("default_generation_settings values differ")
        if out:
            diffs += 1
            print(f"DIFF {tag}:\n  " + "\n  ".join(out))
finally:
    srv.terminate()
    srv.wait(10)
print(f"api_check: {diffs} cases differ" if diffs else "api_check: PASS")
sys.exit(1 if diffs else 0)
