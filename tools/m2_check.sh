#!/usr/bin/env bash
# M2 check, run on alvin-desktop inside tools/hold.sh: the fast path must give M1's numbers. Steps (STEPS, default all):
#   dump  per-layer dumps (eager launches, expert cache on) against llama.cpp CUDA decode, own and fed
#   kld   wiki KLD with graph + cache: logits against M1's file (wiki-q4e-m1.kld) and against llama.cpp CUDA decode
#   speed one wiki chunk each: graph + cache, no graph, no cache
#   corpora  KLD on long (QSA selection) and the chat corpora against M1's CUDA decode bases
#   mtp   MTP-context logits fed llama.cpp's trunk h (files from tools/m1_session.sh STEPS=mtp)
cd "$(dirname "$0")/.."
PY="/f/comfyui/venv/Scripts/python.exe -I -X utf8"
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
S=${STEPS:-dump kld speed}
EXE=${EXE:-build/q4e.exe}
step() { echo "== $(date +%T) $*"; }
smi() { echo "nvidia-smi $1: $(nvidia-smi --query-gpu=memory.used,pstate,temperature.gpu,power.draw --format=csv,noheader)"; }
smi before
if [[ $S == *dump* ]]; then
  for v in own fed; do
    step "q4e dump, $v path"
    d=data/dump/q4e2-t64-$v; rm -rf $d && mkdir -p $d
    $EXE dump -m $M --tokens data/dump/t64.i32 --dump "." --dump-dir $d $([ $v = fed ] && echo --feed data/dump/t64dec-cuda) 2>&1 | tail -3
    $PY tools/cmp.py $d data/dump/t64dec-cuda data/dump/t64dec | tail -1
  done
fi
if [[ $S == *kld* ]]; then
  step "q4e kld, wiki, graph + cache"
  $EXE kld -m $M --base data/kld/wiki-gate-ub1.kld --out data/kld/wiki-q4e-${TAG:-m2}.kld 2>&1 | grep -E "loaded|kld:|error"
  echo "vs M1 logits: $($PY ref/kld.py data/kld/wiki-q4e-m1.kld data/kld/wiki-q4e-${TAG:-m2}.kld)"
  echo "vs llama CUDA: $($PY ref/kld.py data/kld/wiki-gate-ub1.kld data/kld/wiki-q4e-${TAG:-m2}.kld)"
fi
if [[ $S == *corpora* ]]; then
  for c in long chat4-story chat4-code chat4-math chat4-tools tools; do
    step "q4e kld, $c"
    $EXE kld -m $M --base data/kld/$c-gate-ub1.kld --out data/kld/$c-q4e-${TAG:-m2}.kld 2>&1 | grep -E "kld:|error"
    echo "$c q4e vs CUDA: $($PY ref/kld.py data/kld/$c-gate-ub1.kld data/kld/$c-q4e-${TAG:-m2}.kld)"
  done
fi
if [[ $S == *mtp* ]]; then
  step "q4e kld with MTP, fed llama.cpp's h"
  $EXE kld -m $M --base data/kld/w512-ref.kld --out data/kld/w512-q4e.kld --mtp-out data/kld/w512-q4e-mtp.kld \
    --feed data/dump/w512-h 2>&1 | grep -E "kld:|error"
  echo "MTP logits, q4e vs refdump: $($PY ref/kld.py data/kld/w512-ref-mtp.kld data/kld/w512-q4e-mtp.kld)"
fi
if [[ $S == *speed* ]]; then
  head -c 4096 data/kld/wiki.i32 > data/dump/w1024.i32
  $PY - <<'PY'
import struct
t = open("data/dump/w1024.i32","rb").read()
n = len(t)//4
open("data/kld/w1024-hdr.kld","wb").write(b"_logits_" + struct.pack("<iii", n, 248320, 1) + t)
PY
  for o in "" "--no-graph" "--moe-cache-mib 0"; do
    step "speed, 1 chunk of 1024 ${o:-graph + cache}"
    $EXE kld -m $M --base data/kld/w1024-hdr.kld --out data/kld/w1024-speed.kld $o 2>&1 | grep -E "kld:|error"
  done
fi
smi after
step done
