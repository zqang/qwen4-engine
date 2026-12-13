#!/usr/bin/env bash
# M1 GPU session, run on alvin-desktop inside tools/hold.sh. Steps (STEPS, default all):
#   dump  per-layer check on 64 wiki tokens against llama.cpp CUDA in decode mode (-ub 1): q4e's own path and q4e fed
#         llama.cpp's residual per layer; the per-tensor floor is llama.cpp CUDA decode vs CPU decode
#   mtp   MTP-context logits, 512 wiki tokens: q4e's blk.40 fed llama.cpp's trunk h vs refdump --mtp-kld (gate 0.001)
#   kld   q4e's decode-path KLD on wiki against llama.cpp CUDA decode, beside the CUDA vs CPU pair
#   long  the same on long (2 chunks of 8,192: QSA selection above 2,051 cells)
#   chat  CUDA decode bases for the chat corpora (tools/m1_bases.sh), then q4e's KLD on each
cd "$(dirname "$0")/.."
PY="/f/comfyui/venv/Scripts/python.exe -I -X utf8"
M=C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf
S=${STEPS:-dump mtp kld long chat}
step() { echo "== $(date +%T) $*"; }
smi() { echo "nvidia-smi $1: $(nvidia-smi --query-gpu=memory.used,pstate,temperature.gpu,power.draw --format=csv,noheader)"; }
smi before
if [[ $S == *dump* ]]; then
  if [ ! -d data/dump/t64dec-cuda ]; then
    step "refdump CUDA decode dump, 64 wiki tokens"
    build/refdump.exe --mode cuda -m $M --tokens data/dump/t64.i32 --ctx 64 --first 0 -ub 1 -b 1 -t 6 --dump "." \
      --dump-dir data/dump/t64dec-cuda 2>&1 | grep -E "tensors dumped|failed|error"
  fi
  for v in own fed; do
    step "q4e dump, $v path"
    d=data/dump/q4e-t64-$v
    rm -rf $d && mkdir -p $d
    build/q4e.exe dump -m $M --tokens data/dump/t64.i32 --dump "." --dump-dir $d $([ $v = fed ] && echo --feed data/dump/t64dec-cuda) 2>&1 | tail -2
    $PY tools/cmp.py $d data/dump/t64dec-cuda data/dump/t64dec
  done
fi
if [[ $S == *mtp* ]]; then
  step "refdump CUDA decode, 512 wiki tokens: trunk h rows and MTP-context logits"
  head -c 2048 data/kld/wiki.i32 > data/dump/w512.i32
  rm -rf data/dump/w512-h && mkdir -p data/dump/w512-h
  build/refdump.exe --mode cuda -m $M --tokens data/dump/w512.i32 --ctx 512 -ub 1 -b 1 -t 6 --dump "^h_nextn$" \
    --dump-dir data/dump/w512-h --kld data/kld/w512-ref.kld --mtp-kld data/kld/w512-ref-mtp.kld 2>&1 | grep -E "mode cuda|failed|error"
  step "q4e kld with MTP, fed llama.cpp's h"
  build/q4e.exe kld -m $M --base data/kld/w512-ref.kld --out data/kld/w512-q4e.kld --mtp-out data/kld/w512-q4e-mtp.kld \
    --feed data/dump/w512-h 2>&1 | tail -2
  echo "MTP logits, q4e vs refdump: $($PY ref/kld.py data/kld/w512-ref-mtp.kld data/kld/w512-q4e-mtp.kld)"
  echo "trunk logits (head fed h): $($PY ref/kld.py data/kld/w512-ref.kld data/kld/w512-q4e.kld)"
fi
if [[ $S == *kld* ]]; then
  step "q4e kld, wiki, decode path"
  build/q4e.exe kld -m $M --base data/kld/wiki-gate-ub1.kld --out data/kld/wiki-q4e-m1.kld 2>&1 | tail -3
  for b in wiki-gate-ub1 wiki-cpu-ub1; do echo "vs $b: $($PY ref/kld.py data/kld/$b.kld data/kld/wiki-q4e-m1.kld)"; done
  echo "reference pair, CUDA vs CPU decode: $($PY ref/kld.py data/kld/wiki-gate-ub1.kld data/kld/wiki-cpu-ub1.kld)"
fi
kldrow() {  # corpus: q4e against the CUDA base, and the CUDA vs CPU pair when the CPU base exists
  local c=$1
  build/q4e.exe kld -m $M --base data/kld/$c-gate-ub1.kld --out data/kld/$c-q4e-m1.kld 2>&1 | tail -1
  echo "$c q4e vs CUDA: $($PY ref/kld.py data/kld/$c-gate-ub1.kld data/kld/$c-q4e-m1.kld)"
  [ -f data/kld/$c-cpu-ub1.kld ] && echo "$c CUDA vs CPU: $($PY ref/kld.py data/kld/$c-gate-ub1.kld data/kld/$c-cpu-ub1.kld)"
}
if [[ $S == *long* ]]; then step "q4e kld, long, decode path (QSA)"; kldrow long; fi
if [[ $S == *chat* ]]; then
  step "CUDA decode bases, chat corpora"
  MODE=cuda bash tools/m1_bases.sh
  for c in chat4-story chat4-code chat4-math chat4-tools tools; do step "q4e kld, $c"; kldrow $c; done
fi
smi after
step done
