#!/usr/bin/env bash
# GPU session 2 (PLAN.md 8), run on alvin-desktop inside tools/hold.sh: the gate .kld bases again with llama's own log
# lines (-lv 4), the refdump CUDA self-check, the live-config bases, then the q4e_test spike. One GPU process at a time.
cd "$(dirname "$0")/.."
PY=/f/comfyui/venv/Scripts/python.exe
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
WIKI=$(cygpath -w /c/Users/alvin/dev-runs/qwen4-llama/data/wikitext-2-raw/wiki.test.raw)
step() { echo "== $(date +%T) $*"; }
smi() { echo "nvidia-smi $1: $(nvidia-smi --query-gpu=memory.used,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader)"; }
smi before
step "kld bases, gate config, with the cache log lines"
bash tools/kld_base.sh
step "refdump CUDA (made in session 1, same config) against the bases"
for ub in 512 1; do
  cmp -s data/kld/wiki-gate-ub$ub.kld data/kld/wiki-gate-refdump-ub$ub.kld && echo "-ub $ub: byte-identical" || \
    echo "-ub $ub: $($PY -I -X utf8 ref/kld.py data/kld/wiki-gate-ub$ub.kld data/kld/wiki-gate-refdump-ub$ub.kld)"
done
step "kld bases, live config (mmap, share 0.5), wiki; reported, not gated"
for ub in 512 1; do
  /c/llama/b13171/llama-perplexity.exe -m $M -f "$WIKI" -c 1024 --chunks 4 -b 1024 -ub $ub -ngl 99 -ncmoe 40 \
    -ot per_layer_token_embd=CPU --moe-cache-mib 4400 --moe-cache-cpu-share 0.5 -fa on -t 6 -lv 4 \
    --kl-divergence-base data/kld/wiki-live-ub$ub.kld > data/kld/wiki-live-ub$ub.log 2>&1
  echo "live -ub $ub exit $?: $(grep -m1 "MoE cache size" data/kld/wiki-live-ub$ub.log | sed 's/.*MoE cache size/MoE cache size/')"
done
step "q4e_test spike"
build/q4e_test.exe spike $M
smi after
step done
