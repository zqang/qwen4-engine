#!/usr/bin/env bash
# GPU session 1 (PLAN.md 8), run on alvin-desktop inside tools/hold.sh. Each step logs to data/gpu1 and the next
# step runs even if one fails. One GPU process at a time.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
PY=/f/comfyui/venv/Scripts/python.exe
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
mkdir -p data/gpu1 data/kld
smi() { echo "nvidia-smi $1: $(nvidia-smi --query-gpu=memory.used,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader)"; }
step() { echo "== $(date +%T) $*"; }
COMMON=(-m $M --no-webui -c 32768 -np 1 -fa on -ngl 99 -t 6 -ot per_layer_token_embd=CPU --jinja -ncmoe 40 --moe-cache-mib 4400 -b 2048 -ub 2048)
smi before

step "timing run, gate config (-lm none, share 0, no MTP)"
$PY -I tools/server_run.py gate-timing 25192 --timing -- "${COMMON[@]}" -lm none --moe-cache-cpu-share 0

step "kld bases, gate config"
bash tools/kld_base.sh

step "refdump CUDA self-check against llama-perplexity, wiki"
for ub in 512 1; do
  build/refdump.exe --mode cuda -m $M --tokens data/kld/wiki.i32 --ctx 1024 -b 1024 -ub $ub -t 6 \
    --kld data/kld/wiki-gate-refdump-ub$ub.kld 2> data/kld/wiki-gate-refdump-ub$ub.log
  echo "refdump -ub $ub exit $?: $(tail -1 data/kld/wiki-gate-refdump-ub$ub.log)"
  grep -cE "of the misses on the CPU|fill the cache within the graph" data/kld/wiki-gate-refdump-ub$ub.log | sed 's/^/  cache lines: /'
  cmp -s data/kld/wiki-gate-ub$ub.kld data/kld/wiki-gate-refdump-ub$ub.kld && echo "  byte-identical" || \
    echo "  differ: $($PY -I ref/kld.py data/kld/wiki-gate-ub$ub.kld data/kld/wiki-gate-refdump-ub$ub.kld)"
done

step "kld bases, live config (mmap, share 0.5), wiki; reported, not gated"
WIKI=$(cygpath -w /c/Users/alvin/dev-runs/qwen4-llama/data/wikitext-2-raw/wiki.test.raw)
for ub in 512 1; do
  /c/llama/b13171/llama-perplexity.exe -m $M -f "$WIKI" -c 1024 --chunks 4 -b 1024 -ub $ub -ngl 99 -ncmoe 40 \
    -ot per_layer_token_embd=CPU --moe-cache-mib 4400 --moe-cache-cpu-share 0.5 -fa on -t 6 -lv 4 \
    --kl-divergence-base data/kld/wiki-live-ub$ub.kld > data/kld/wiki-live-ub$ub.log 2>&1
  echo "live -ub $ub exit $?: $(grep -m1 "MoE cache size" data/kld/wiki-live-ub$ub.log | sed 's/.*MoE cache size/MoE cache size/')"
done

step "live command on a spare port: 3 cold starts, bench.py on the first"
$PY -I tools/server_run.py live 25193 --starts 3 --bench data/gpu1/bench-live.json -- "${COMMON[@]}" \
  --moe-cache-cpu-share 0.5 --spec-type draft-mtp --spec-draft-n-max 2
smi after
step done
