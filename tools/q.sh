#!/usr/bin/env bash
# Send a job (bash on stdin) to the desktop's qrun queue and print its log when it ends:  tools/q.sh NAME < job.sh
# With QSTOP=1 and no stdin job: ask qrun to end (the hold is then cancelled).
set -euo pipefail
D=/c/Users/alvin/dev-runs/qwen4-engine/data/q
if [ "${QSTOP:-}" = 1 ]; then ssh alvin-desktop "touch $D/STOP"; exit 0; fi
name=${1:?name}
ssh alvin-desktop "mkdir -p $D && rm -f $D/$name.done $D/$name.log && cat > $D/$name.tmp && mv $D/$name.tmp $D/$name.sh"
until ssh alvin-desktop "test -e $D/$name.done"; do sleep 10; done
ssh alvin-desktop "cat $D/$name.log"
