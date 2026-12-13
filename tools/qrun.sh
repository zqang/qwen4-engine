#!/usr/bin/env bash
# Job runner for one long hold:  tools/hold.sh MINUTES 'bash /c/Users/alvin/dev-runs/qwen4-engine/tools/qrun.sh'
# Runs each data/q/NAME.sh in name order (output: data/q/NAME.log), then renames it NAME.done; ends when data/q/STOP
# exists. The desktop's idle timer slept it within 20 s of a hold's end twice (2026-12-13), so a working session keeps
# one hold and sends jobs here (tools/q.sh) instead of one hold per job.
cd "$(dirname "$0")/.."
mkdir -p data/q
rm -f data/q/STOP
while [ ! -e data/q/STOP ]; do
  j=$(ls data/q/*.sh 2>/dev/null | head -1)
  if [ -z "$j" ]; then sleep 5; continue; fi
  n=${j%.sh}
  echo "== $(date +%T) $j"
  bash "$j" > "$n.log" 2>&1
  echo "== $(date +%T) exit $?" >> "$n.log"
  mv "$j" "$n.done"
done
echo "qrun: STOP"
