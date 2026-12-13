#!/usr/bin/env bash
# M2 decode profile, run on alvin-desktop inside tools/hold.sh: q4e bench (wiki prompt of 512 tokens, 128 greedy
# tokens), then the same under Nsight Systems with graph nodes traced; prints the per-kernel GPU time per token.
cd "$(dirname "$0")/.."
NSYS="/c/Program Files/NVIDIA Corporation/Nsight Systems 2026.6.1/target-windows-x64/nsys.exe"
PY="/f/comfyui/venv/Scripts/python.exe -I -X utf8"
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
head -c 2048 data/kld/wiki.i32 > data/dump/w512.i32
EXE=${EXE:-build/q4e.exe}
for o in "" ${EXTRA:-}; do $EXE bench -m $M --tokens data/dump/w512.i32 --gen 128 $o 2>&1 | grep -E "bench|error"; done
mkdir -p data/prof
Q4E_PROF=1 "$NSYS" profile -t cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi -o data/prof/q4e-decode -f true \
  $EXE bench -m $M --tokens data/dump/w512.i32 --gen 64 2>&1 | grep -E "bench|error|Generated"
"$NSYS" export -t sqlite -o data/prof/q4e-decode.sqlite -f true data/prof/q4e-decode.nsys-rep >/dev/null 2>&1
$PY tools/prof_q4e.py data/prof/q4e-decode.sqlite 64
