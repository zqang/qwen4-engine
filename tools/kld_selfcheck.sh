#!/usr/bin/env bash
# CPU only (CUDA hidden): llama-perplexity writes a .kld base for wikitext-2 (-c 1024, 4 chunks); refdump writes the
# same file from the base's own tokens; ref/kld.py compares them (PLAN.md 4.1 self-check: KLD < 1e-6).
# Run on alvin-desktop from the project folder, at below-normal priority (children inherit it):
#   powershell -NoProfile -Command "(Get-Process -Id $PID).PriorityClass = 'BelowNormal'; bash tools/kld_selfcheck.sh"
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
PY=/f/comfyui/venv/Scripts/python.exe
WIKI=/c/Users/alvin/dev-runs/qwen4-llama/data/wikitext-2-raw/wiki.test.raw
D=data/kld; mkdir -p $D
/c/llama/b13171/llama-perplexity.exe -m $M -f "$(cygpath -w $WIKI)" -c 1024 --chunks 4 -b 1024 -ub 512 \
  -t 4 -dev none -ngl 0 --kl-divergence-base $D/wiki-cpu-ppl.kld > $D/wiki-cpu-ppl.log 2>&1
grep -E "CUDA0|CUDA_Host" $D/wiki-cpu-ppl.log && { echo "FAIL: CUDA buffers in the CPU run"; exit 1; }
{ grep -E "Final estimate|PPL" $D/wiki-cpu-ppl.log || true; } | tail -1
$PY -I ref/kld.py --tokens $D/wiki-cpu-ppl.kld $D/wiki.i32
build/refdump.exe --mode cpu -m $M --tokens $D/wiki.i32 --ctx 1024 -b 1024 -ub 512 -t 4 --kld $D/wiki-cpu-refdump.kld 2> $D/wiki-cpu-refdump.log
tail -1 $D/wiki-cpu-refdump.log
$PY -I ref/kld.py $D/wiki-cpu-ppl.kld $D/wiki-cpu-refdump.kld
cmp -s $D/wiki-cpu-ppl.kld $D/wiki-cpu-refdump.kld && echo "files byte-identical" || echo "files differ"
