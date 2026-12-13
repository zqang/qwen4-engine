#!/usr/bin/env bash
# Noise-floor table (PLAN.md 4.1) from the .kld bases in data/kld; CPU only. Run on alvin-desktop from the project folder.
cd "$(dirname "$0")/.."
PY=/f/comfyui/venv/Scripts/python.exe
K=data/kld
row() { [ -f $K/$2.kld ] && [ -f $K/$3.kld ] && printf "%-34s %s\n" "$1" "$($PY -I -X utf8 ref/kld.py $K/$2.kld $K/$3.kld)" || echo "$1: missing $2 or $3"; }
row "wiki CUDA decode vs prefill"       wiki-gate-ub512 wiki-gate-ub1
row "long CUDA decode vs prefill"       long-gate-ub512 long-gate-ub1
row "wiki CUDA vs CPU, prefill"         wiki-gate-ub512 wiki-cpu-ppl
row "wiki CUDA vs CPU, decode"          wiki-gate-ub1   wiki-cpu-ub1
row "long CUDA vs CPU, prefill"         long-gate-ub512 long-cpu-ub512
row "long CUDA vs CPU, decode"          long-gate-ub1   long-cpu-ub1
row "wiki all-GPU vs live, prefill"     wiki-gate-ub512 wiki-live-ub512
row "wiki all-GPU vs live, decode"      wiki-gate-ub1   wiki-live-ub1
row "wiki CPU decode vs prefill"        wiki-cpu-ppl    wiki-cpu-ub1
row "wiki CPU -ub 64 vs prefill"        wiki-cpu-ppl    wiki-cpu-ub64
for f in wiki-gate-ub512 wiki-gate-ub1 long-gate-ub512 long-gate-ub1 wiki-live-ub512 wiki-live-ub1; do
  echo "PPL $f: $(grep -m1 "Final estimate" $K/$f.log | sed 's/.*Final estimate: //')"
done
