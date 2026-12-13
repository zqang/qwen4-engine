#!/usr/bin/env bash
# GPU session 1 (inside tools/hold.sh): llama.cpp b13171 .kld bases in PLAN.md's gate config, decode path (-ub 1) and
# prefill path (-ub 512), for wiki (-c 1024, 4 chunks) and long (-c 8192, 2 chunks). A base whose log lacks the two
# in-graph cache lines (llama-moe-cache.cpp 1382, 1398) is refused. Run on alvin-desktop from the project folder.
set -uo pipefail
cd "$(dirname "$0")/.."
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
WIKI=$(cygpath -w /c/Users/alvin/dev-runs/qwen4-llama/data/wikitext-2-raw/wiki.test.raw)
LONG=$(cygpath -w "$PWD/data/corpora/long.txt")
GATE=(-ngl 99 -ncmoe 40 -ot per_layer_token_embd=CPU -lm none --moe-cache-mib 4400 --moe-cache-cpu-share 0 -fa on -t 6)
D=data/kld; mkdir -p $D
fail=0
base() {  # name file ctx chunks ubatch
  local out=$D/$1-gate-ub$5
  /c/llama/b13171/llama-perplexity.exe -m $M -f "$2" -c $3 --chunks $4 -b $3 -ub $5 "${GATE[@]}" -lv 4 --kl-divergence-base $out.kld > $out.log 2>&1
  local rc=$?
  if [ $rc != 0 ] || ! grep -qE "[^0-9]0% of the misses on the CPU" $out.log \
     || ! grep -q "look up and fill the cache within the graph" $out.log; then
    echo "REFUSED $out (exit $rc, or a cache line is missing)"; mv $out.kld $out.kld.refused 2>/dev/null; fail=1
  else
    echo "ok $out: $(grep -m1 "MoE cache size" $out.log | sed 's/.*MoE cache size/MoE cache size/')"
  fi
}
base wiki "$WIKI" 1024 4 1
base wiki "$WIKI" 1024 4 512
[ -f data/corpora/long.txt ] && { base long "$LONG" 8192 2 1; base long "$LONG" 8192 2 512; } || echo "skip long: data/corpora/long.txt missing"
exit $fail
