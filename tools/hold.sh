#!/usr/bin/env bash
# Run a command on alvin-desktop while a machine GPU hold keeps svc/llama-gpu stepped aside.
#   tools/hold.sh MINUTES 'bash command on the desktop'        (HOLD_VRAM=9G by default)
# The hold is always cancelled, and test processes are killed first (tools/killtest.ps1). If the hold does not run
# within 15 minutes, nothing runs on the GPU. The owner lifted the 2-hour cap on 2026-12-13; MINUTES only sets the
# hold's own timeout.
set -uo pipefail
M=/usr/local/bin/machine
here=$(cd "$(dirname "$0")" && pwd)
min=${1:?minutes}; cmd=${2:?command}
# 9G: the gate config plans 8,396 MiB, and desktop apps keep ~1.9 GB of the 12 GB card (10G waited forever).
vram=${HOLD_VRAM:-9G}
id=$($M run --node alvin-desktop --pool gpu --gpu 1 --vram "$vram" --name q4e-hold --timeout "$((min + 5))m" --detach \
      -- powershell -NoProfile -Command "Start-Sleep $((min * 60))") || { echo "hold.sh: submit failed" >&2; exit 1; }
id=$(echo "$id" | tail -1 | awk '{print $NF}')
cleanup() {
  ssh alvin-desktop 'powershell -NoProfile -Command -' < "$here/killtest.ps1"
  $M task "$id" cancel >/dev/null 2>&1 && echo "hold $id cancelled"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
echo "hold $id submitted ($vram); waiting for it to run"
state=""
for _ in $(seq 1 180); do
  state=$($M task "$id" show 2>/dev/null | awk '/^state/ {print $2}')
  [ "$state" = running ] && break
  case "$state" in cancelled|failed|done|succeeded|timed_out|lost) break ;; esac
  sleep 5
done
if [ "$state" != running ]; then
  echo "hold.sh: hold is '$state', not running; nothing ran" >&2
  $M task "$id" show 2>/dev/null | grep -E '^(state|wait reason)' >&2
  exit 1
fi
echo "hold running at $(date +%T)"; $M service show llama-gpu | grep -E '^(observed|yielded)'
ssh alvin-desktop "$cmd"
