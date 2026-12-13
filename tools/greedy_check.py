"""refdump check, CPU only: a CPU-only llama-server on a side port generates greedy tokens for the 4 trace prompts; refdump
teacher-forces prompt + output twice. "server order" (--prefill: the prompt split as the server splits it, then one token
at a time) must equal every generated token. "one batch" is only reported: in b13171 a different batch split moves this
model's log-probs by up to a few nats (DESIGN.md 10), so near-ties flip. Both sides run with CUDA hidden, so nothing touches the GPU or the
live service. Run on alvin-desktop from the project folder:
    python -I tools/greedy_check.py [N_PREDICT]
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import trace_tasks  # noqa: E402

LLAMA = "C:/llama/b13171"
MODEL = "C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
PORT = 25191
N_PREDICT = int(sys.argv[1]) if len(sys.argv) > 1 else 32
OUT = os.path.join("data", "greedy")
TASKS = trace_tasks.TASKS
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
LOW = 0x00004000  # BELOW_NORMAL_PRIORITY_CLASS


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


os.makedirs(OUT, exist_ok=True)
log = open(os.path.join(OUT, "server.log"), "w")
srv = subprocess.Popen([f"{LLAMA}/llama-server.exe", "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "--no-webui",
                        "-c", "4096", "-np", "1", "-t", "4", "-dev", "none", "-ngl", "0", "--jinja"],
                       env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=LOW)
cases = []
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
    for name, prompt, think in TASKS:
        text = post("/apply-template", {"messages": [{"role": "user", "content": prompt}],
                                        "chat_template_kwargs": {"enable_thinking": think}})["prompt"]
        ptoks = post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
        t = time.time()
        r = post("/completion", {"prompt": ptoks, "n_predict": N_PREDICT, "temperature": 0, "cache_prompt": False,
                                 "return_tokens": True, "samplers": ["top_k"], "top_k": 1})
        gen = r.get("tokens") or []
        print(f"{name:6s} prompt {len(ptoks):4d} tokens, generated {len(gen)} in {time.time() - t:.0f} s", flush=True)
        if not gen:
            sys.exit(f"no generated token ids in the /completion response: keys {sorted(r)}")
        cases.append((name, ptoks, gen))
finally:
    srv.terminate()
    srv.wait(30)
log.close()
print("GPU memory used:", subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                                        capture_output=True, text=True).stdout.strip())

ok = True
for name, ptoks, gen in cases:
    toks = np.array(ptoks + gen, dtype=np.int32)
    tf = os.path.join(OUT, f"{name}.i32")
    toks.tofile(tf)
    for label, extra in (("server order", ["--prefill", str(len(ptoks))]), ("one batch", [])):
        tag = name + ("" if extra else "-batch")
        af = os.path.join(OUT, f"{tag}.argmax.i32")
        r = subprocess.run(["build/refdump.exe", "--mode", "cpu", "-m", MODEL, "--tokens", tf, "--first", str(len(ptoks) - 1),
                            "--argmax", af, "-t", "4", *extra], env=env, capture_output=True, text=True)
        open(os.path.join(OUT, f"{tag}.refdump.log"), "w").write(r.stderr)
        if r.returncode:
            print(f"FAIL {name} {label}: refdump exit {r.returncode}: {r.stderr.strip().splitlines()[-1:]}")
            ok = False
            continue
        am = np.fromfile(af, dtype=np.int32)
        n_eq = int((am == np.array(gen)).sum()) if len(am) == len(gen) else -1
        gaps = [ln.split("logit gap ")[1] for ln in r.stderr.splitlines() if "logit gap" in ln]
        cuda_lines = [ln for ln in r.stderr.splitlines() if "CUDA0" in ln or "CUDA_Host" in ln]
        good = n_eq == len(gen) and not cuda_lines
        if extra:
            ok = ok and good
        print(f"{'ok  ' if good else ('FAIL' if extra else 'diff')} {name:6s} {label:12s} argmax == server greedy on {n_eq}/{len(gen)}"
              f"{' (gaps ' + ', '.join(gaps) + ')' if gaps else ''}{'; CUDA lines in log' if cuda_lines else ''}", flush=True)
print("greedy check:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
