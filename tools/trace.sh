#!/usr/bin/env bash
# Record llama.cpp's MoE routing trace (LLAMA_MOE_CACHE_TRACE) over 4 tasks, live flags without MTP. alvin-desktop.
set -uo pipefail
D=/c/Users/alvin/dev-runs/engine
PY=/f/comfyui/venv/Scripts/python.exe
cd "$D"; rm -f routing.trace
LLAMA_MOE_CACHE_TRACE=C:/Users/alvin/dev-runs/engine/routing.trace /c/llama/b13171/llama-server.exe \
  -m C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8197 --no-webui -c 32768 -np 1 -fa on -ngl 99 -t 6 -ot per_layer_token_embd=CPU --jinja \
  -ncmoe 40 --moe-cache-mib 4400 --moe-cache-cpu-share 0.5 -b 2048 -ub 2048 > trace-server.log 2>&1 &
PID=$!
for i in $(seq 1 120); do [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8197/health)" = 200 ] && break; sleep 1; done
echo "health after ~$i s"
$PY -I - <<'PY'
import json, time, urllib.request
tasks = [
 ("story", "Write a long, detailed story about a lighthouse keeper who finds a ship with no crew.", False),
 ("code", "Write a complete Python module that implements an LRU cache with TTL expiry, thread safety, and unit tests using unittest. Explain each part.", False),
 ("math", "A tank fills through pipe A in 6 hours and through pipe B in 9 hours; pipe C drains it in 12 hours. All three open at 8:00 with the tank one quarter full. When is it full? Then generalise the method.", True),
 ("tools", "Plan a 5-day trip to Kyoto for two people in spring. Give the plan as a JSON object with days, places, times, costs in yen and transport, then summarise it.", False),
]
for name, prompt, think in tasks:
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 1024, "temperature": 0.7, "seed": 1,
            "chat_template_kwargs": {"enable_thinking": think}}
    t = time.perf_counter()
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8197/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
    u = r["usage"]
    print(f"{name:6s} prompt {u['prompt_tokens']:4d} completion {u['completion_tokens']:5d}  {u['completion_tokens']/(time.perf_counter()-t):.1f} tok/s")
PY
kill $PID; sleep 3; taskkill //F //PID "$(cat /proc/$PID/winpid 2>/dev/null)" >/dev/null 2>&1; sleep 2
ls -la routing.trace; echo "left: $(tasklist //FI "IMAGENAME eq llama-server.exe" | grep -c "^llama-server")"
