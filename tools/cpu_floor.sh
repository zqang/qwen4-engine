#!/usr/bin/env bash
# CPU .kld bases (CUDA hidden) and the CPU noise floor. CORPUS=wiki (default): wikitext-2 test, -c 1024, 4 chunks,
# compared with the -ub 512 base from tools/kld_selfcheck.sh. CORPUS=long: data/corpora/long.txt, -c 8192, 2 chunks.
# UBS lists the ubatch sizes (default "1 64" for wiki, "512 1" for long). An existing base is kept. These CPU bases are
# the reference side of the relative KLD gate (DESIGN.md 10). Run on alvin-desktop from the project folder, below normal:
#   powershell -NoProfile -Command "(Get-Process -Id $PID).PriorityClass = 'BelowNormal'; bash tools/cpu_floor.sh"
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
PY=/f/comfyui/venv/Scripts/python.exe
C=${CORPUS:-wiki}
if [ $C = wiki ]; then
  F=$(cygpath -w /c/Users/alvin/dev-runs/qwen4-llama/data/wikitext-2-raw/wiki.test.raw); CTX=1024; N=4; REF=wiki-cpu-ppl; U=${UBS:-1 64}
else
  F=$(cygpath -w "$PWD/data/corpora/long.txt"); CTX=8192; N=2; REF=long-cpu-ub512; U=${UBS:-512 1}
fi
D=data/kld
for ub in $U; do
  out=$D/$C-cpu-ub$ub
  [ -f $out.kld ] || /c/llama/b13171/llama-perplexity.exe -m $M -f "$F" -c $CTX --chunks $N -b $CTX -ub $ub -t 4 -dev none \
    -ngl 0 --kl-divergence-base $out.kld > $out.log 2>&1
  echo "$C -ub $ub: $({ grep -E "Final estimate" $out.log || true; } | tail -1)"
  [ $out = $D/$REF ] || echo "  vs $REF: $($PY -I -X utf8 ref/kld.py $D/$REF.kld $out.kld)"
done
