#!/usr/bin/env bash
# Profile llama-server decode with Nsight Systems (no MTP, then MTP), plus a RAM bandwidth check. Runs on alvin-desktop.
set -uo pipefail
D=/c/Users/alvin/dev-runs/engine
NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2022.4.2/target-windows-x64/nsys.exe"
PY=/f/comfyui/venv/Scripts/python.exe
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
cd "$D"
echo "== RAM bandwidth (skip) $(date +%H:%M:%S)"
[ -n "${RAMTEST:-}" ] && $PY -I - <<'PY'
import time, torch
import sys
for nth in (6, 10, 16):
  torch.set_num_threads(nth)
  x = torch.empty(2 * 1024**3 // 8, dtype=torch.int64).fill_(1)
  for _ in range(2): x.sum()
  t = time.perf_counter()
  for _ in range(6): x.sum()
  print(f'int64 sum {nth:2d} threads: {6 * x.numel() * 8 / (time.perf_counter() - t) / 1e9:.1f} GB/s')
torch.set_num_threads(6)
x = torch.empty(2 * 1024**3 // 4, dtype=torch.float32).fill_(1.0)   # 2 GiB
for _ in range(2): x.sum()
t = time.perf_counter(); n = 8
for _ in range(n): x.sum()
dt = time.perf_counter() - t
print(f"read  {n * x.numel() * 4 / dt / 1e9:.1f} GB/s (torch sum, 6 threads)")
y = torch.empty_like(x)
t = time.perf_counter()
for _ in range(4): y.copy_(x)
dt = time.perf_counter() - t
print(f"copy  {4 * 2 * x.numel() * 4 / dt / 1e9:.1f} GB/s (read+write)")
PY
run() {  # tag, extra flags
  local tag=$1; shift
  echo "== $tag $(date +%H:%M:%S)"
  rm -f "prof-$tag".*
  local pre=("$NSYS" profile -o "prof-$tag" --trace=cuda,nvtx --sample=none --cpuctxsw=none --duration=${DUR:-150} --force-overwrite=true)
  [ "${PROF:-1}" = 0 ] && pre=()
  "${pre[@]}" /c/llama/b13171/llama-server.exe -m $M --host 127.0.0.1 --port 8196 --no-webui -c 32768 -np 1 -fa on -ngl 99 -t 6 \
    -ot per_layer_token_embd=CPU --jinja -ncmoe 40 --moe-cache-mib 4400 -b 2048 -ub 2048 "$@" \
    > "nsys-$tag.log" 2>&1 &
  for i in $(seq 1 240); do [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8196/health)" = 200 ] && break; sleep 1; done
  echo "health after ~$i s"
  for k in 1 2; do
    curl -s http://127.0.0.1:8196/completion -H 'Content-Type: application/json' \
      -d '{"prompt":"<|im_start|>user\nWrite a long, detailed story about a lighthouse keeper.<|im_end|>\n<|im_start|>assistant\n","n_predict":256,"temperature":0,"ignore_eos":true,"cache_prompt":false}' \
      | $PY -I -c 'import json,sys; t=json.load(sys.stdin)["timings"]; print("  decode %.1f tok/s, %d tokens, %.2f ms/token; draft %s/%s" % (t["predicted_per_second"], t["predicted_n"], t["predicted_per_token_ms"], t.get("draft_n_accepted"), t.get("draft_n")))'
  done
  date +%H:%M:%S > "mark-$tag.txt"
  if [ "${PROF:-1}" = 0 ]; then taskkill //F //IM llama-server.exe >/dev/null 2>&1; fi
  wait
  ls -la "prof-$tag".* 2>/dev/null | tail -2
  tail -5 "nsys-$tag.log" | grep -iE "error|warn|generated|fail" | head -5
}
PROF=0 run ig-nomtp -lm none --moe-cache-cpu-share 0
PROF=0 run ig-mtp -lm none --moe-cache-cpu-share 0 --spec-type draft-mtp --spec-draft-n-max 2
run nomtp --moe-cache-cpu-share 0.5
run mtp --moe-cache-cpu-share 0.5 --spec-type draft-mtp --spec-draft-n-max 2
echo "left: $(tasklist //FI "IMAGENAME eq llama-server.exe" | grep -c "^llama-server")"
