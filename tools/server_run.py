"""Start a llama-server on a spare port N times and measure it (GPU session 1; run inside tools/hold.sh).
Each start: seconds from launch to /health 200. First start only: --timing (one warm-up request, then 2 x 256 greedy
tokens with ignore_eos; the 2nd is the reference, PLAN.md 2) and --bench OUT.json (dev-runs/qwen4-llama/bench.py).
The GPU process's shared memory (spill, PLAN.md 4.6) is read before and after.

usage: python -I tools/server_run.py NAME PORT [--timing] [--bench OUT.json] [--starts N] [--ttft] [--commit WORDS] [--eval PREFIX] [--toolgate OUT.json] [--ctxend LEFT] [--think OUT.json] [--chaos MINUTES] [--wait S] [--exe SERVER] -- server args...
--ttft: tools/ttft.py after the bench. --commit WORDS: the commit right after start, then one chat of WORDS words
(~1.6 tokens each) and the process's peak commit (PeakPagefileUsage) after it; on WDDM it includes all VRAM.
--eval PREFIX: the quality suite (PLAN.md 4.5, thinking off) from dev-runs/qwen4-llama: eval_tasks.py (GSM8K-100,
MMLU-200) and refusal.py, into PREFIX-tasks.json and PREFIX-refusal.json. --exe: another server binary with
llama-server's flags (build/q4e.exe). --toolgate OUT.json: tools/toolcall_gate.py (200 sampled tool-call turns). --ctxend LEFT: tools/ctxend.py.
--think OUT.json: tools/think_eval.py (40 GSM8K questions, thinking on). --chaos MINUTES: tools/chaos.py.
--wait S: seconds to wait for /health (default 600; more under compute-sanitizer).
Writes data/gpu1/NAME-startK.log; prints one JSON line.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

LLAMA = "C:/llama/b13171/llama-server.exe"
BENCH = "C:/Users/alvin/dev-runs/qwen4-llama/bench.py"
OUT = os.path.join("data", "gpu1")
STORY = "Write a long, detailed story about a lighthouse keeper who finds a ship with no crew."

args = sys.argv[1:]
sep = args.index("--")
opts, srv_args = args[:sep], args[sep + 1:]
name, port = opts[0], int(opts[1])
timing = "--timing" in opts
bench = opts[opts.index("--bench") + 1] if "--bench" in opts else None
starts = int(opts[opts.index("--starts") + 1]) if "--starts" in opts else 1
if "--exe" in opts:
    LLAMA = opts[opts.index("--exe") + 1]
base = f"http://127.0.0.1:{port}"
wait_s = int(opts[opts.index("--wait") + 1]) if "--wait" in opts else 600


def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))


def shared_mib(pid):
    ps = (f"$s = (Get-Counter '\\GPU Process Memory(pid_{pid}_*)\\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples;"
          " if ($s) { ($s | Measure-Object CookedValue -Sum).Sum / 1MB } else { -1 }")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    try:
        return round(float(r.stdout.strip().splitlines()[-1]), 1)
    except (ValueError, IndexError):
        return None


os.makedirs(OUT, exist_ok=True)
res = {"name": name, "start_s": []}
for k in range(starts):
    logp = os.path.join(OUT, f"{name}-start{k + 1}.log")
    log = open(logp, "w")
    t0 = time.perf_counter()
    srv = subprocess.Popen([LLAMA, *srv_args, "--host", "127.0.0.1", "--port", str(port)], stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            if srv.poll() is not None:
                res["error"] = f"start {k + 1}: llama-server exited {srv.returncode}, see {logp}"
                break
            try:
                if urllib.request.urlopen(base + "/health", timeout=2).status == 200:
                    break
            except Exception:
                pass
            if time.perf_counter() - t0 > wait_s:
                res["error"] = f"start {k + 1}: no /health 200 in {wait_s} s"
                break
            time.sleep(0.2)
        if "error" in res:
            break
        res["start_s"].append(round(time.perf_counter() - t0, 2))
        if k == 0:
            res["shared_mib_before"] = shared_mib(srv.pid)
            if "--commit" in opts:  # after load, before any request (on WDDM every cudaMalloc is charged to commit too)
                ps = f"[math]::Round((Get-Process -Id {srv.pid}).PagedMemorySize64 / 1MB)"
                res["commit_idle_mib"] = int(subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True,
                                                            text=True).stdout.split()[0])
            if timing:
                text = post("/apply-template", {"messages": [{"role": "user", "content": STORY}],
                                                "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
                tps = []
                for _ in range(3):
                    r = post("/completion", {"prompt": text, "n_predict": 256, "temperature": 0, "ignore_eos": True,
                                             "cache_prompt": False})
                    tps.append(round(r["timings"]["predicted_per_second"], 2))
                    assert r["timings"]["predicted_n"] == 256, r["timings"]
                res["tok_s_warm_1_2"] = tps
                res["tok_s"] = tps[2]
            if bench:
                b = subprocess.run([sys.executable, "-I", BENCH, base, bench], capture_output=True, text=True)
                res["bench_exit"] = b.returncode
                res["bench_tail"] = b.stdout.strip().splitlines()[-6:]
            if "--ttft" in opts:
                t = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(__file__), "ttft.py"), base],
                                   capture_output=True, text=True)
                res["ttft"] = json.loads(t.stdout) if t.returncode == 0 else t.stderr[-400:]
            if "--eval" in opts:
                pre = opts[opts.index("--eval") + 1]
                qd = os.path.dirname(BENCH)
                for cmd, tag in (([os.path.join(qd, "eval_tasks.py"), base, os.path.join(qd, "data"), pre + "-tasks.json"], "tasks"),
                                 ([os.path.join(qd, "refusal.py"), base, pre + "-refusal.json"], "refusal")):
                    e = subprocess.run([sys.executable, "-I", "-X", "utf8", *cmd], capture_output=True, encoding="utf-8",
                                       errors="replace")
                    res["eval_" + tag] = e.stdout.strip().splitlines()[-8:] if e.returncode == 0 else e.stderr[-400:]
            if "--ctxend" in opts:
                t = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(os.path.dirname(__file__), "ctxend.py"), base,
                                    "--left", opts[opts.index("--ctxend") + 1]], capture_output=True, encoding="utf-8", errors="replace")
                res["ctxend"] = json.loads(t.stdout) if t.returncode == 0 else t.stderr[-400:]
            if "--think" in opts:  # thinking-on GSM8K (tools/think_eval.py)
                t = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(os.path.dirname(__file__), "think_eval.py"), base,
                                    os.path.join(os.path.dirname(BENCH), "data", "gsm8k-100.json"), opts[opts.index("--think") + 1]],
                                   capture_output=True, encoding="utf-8", errors="replace")
                res["think"] = json.loads(t.stdout) if t.returncode == 0 else t.stderr[-400:]
            if "--chaos" in opts:  # tools/chaos.py MINUTES
                t = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(os.path.dirname(__file__), "chaos.py"), base, str(srv.pid),
                                    opts[opts.index("--chaos") + 1]], capture_output=True, encoding="utf-8", errors="replace")
                res["chaos"] = json.loads(t.stdout) if t.returncode == 0 else t.stderr[-600:]
            if "--toolgate" in opts:
                t = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(os.path.dirname(__file__), "toolcall_gate.py"), base,
                                    opts[opts.index("--toolgate") + 1]], capture_output=True, encoding="utf-8", errors="replace")
                res["toolgate"] = json.loads(t.stdout) if t.returncode == 0 else t.stderr[-400:]
            if "--commit" in opts:
                import random
                rng = random.Random(11)
                words = int(opts[opts.index("--commit") + 1])
                text = " ".join(rng.choice(["river", "bridge", "garden", "window", "market", "teacher", "engine", "harbor"]) for _ in range(words))
                t = time.perf_counter()
                r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": text + "\n\nCount the word river."}],
                                                  "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
                ps = f"$p = Get-Process -Id {srv.pid}; [math]::Round($p.PeakPagedMemorySize64 / 1MB); [math]::Round($p.PagedMemorySize64 / 1MB)"
                o = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout.split()
                res["commit"] = {"prompt_tokens": r["usage"]["prompt_tokens"], "seconds": round(time.perf_counter() - t, 2),
                                 "peak_commit_mib": int(o[0]) if o else None, "commit_mib_after": int(o[1]) if len(o) > 1 else None}
            res["shared_mib_after"] = shared_mib(srv.pid)
    finally:
        if "compute-sanitizer" in LLAMA:  # end the target only, so the sanitizer writes its summary and exits by itself
            ps = f"Get-CimInstance Win32_Process -Filter 'ParentProcessId={srv.pid}' | ForEach-Object {{ taskkill /F /PID $_.ProcessId }}"
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True)
            try:
                srv.wait(300)
            except subprocess.TimeoutExpired:
                pass
        srv.kill()
        srv.wait(60)
        log.close()
    if k == 0:
        lines = open(logp, encoding="utf-8", errors="replace").read().splitlines()
        res["cache_lines"] = [ln.split("I ", 1)[-1] for ln in lines if "MoE cache size" in ln or "fill the cache within the graph" in ln]
    time.sleep(3)
print(json.dumps(res))
