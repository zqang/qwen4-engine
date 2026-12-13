#!/usr/bin/env bash
# Decode-path (.kld, -ub 1) bases for the chat corpora, one chunk per file (positions n/2 .. n-2 scored):
#   MODE=cpu  bash tools/m1_bases.sh   pure CPU (CUDA hidden), no hold needed
#   MODE=cuda bash tools/m1_bases.sh   gate config, inside tools/hold.sh
# Output data/kld/<corpus>-{cpu,gate}-ub1.kld. An existing base is kept.
cd "$(dirname "$0")/.."
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
mode=${MODE:-cpu}; tag=$([ $mode = cpu ] && echo cpu || echo gate)
[ $mode = cpu ] && export CUDA_VISIBLE_DEVICES=-1
for c in ${CORPORA:-chat4-story chat4-code chat4-math chat4-tools tools}; do
  out=data/kld/$c-$tag-ub1
  [ -f $out.kld ] && { echo "$out.kld kept"; continue; }
  build/refdump.exe --mode $mode -m $M --tokens data/corpora/$c.i32 -b 1 -ub 1 -t 6 --kld $out.kld 2> $out.log
  echo "$c ($mode) exit $?: $(tail -1 $out.log)"
done
