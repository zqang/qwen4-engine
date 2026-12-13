#!/usr/bin/env bash
# Copy the project tree from the Mac to alvin-desktop (C:\Users\alvin\dev-runs\qwen4-engine). -m: fresh mtimes so
# nmake rebuilds what changed. data/ and build/ live only on the desktop; so does
# tests/golden, made there and copied back (a sync once wrote an old golden over a new one). Q4E_DEST names another folder under dev-runs
# (a parallel worktree's own copy).
set -euo pipefail
D=/c/Users/alvin/dev-runs/${Q4E_DEST:-qwen4-engine}
cd "$(dirname "$0")/.."
tar --no-mac-metadata --no-xattrs --no-acls --exclude .git --exclude .claude --exclude build --exclude data --exclude tests/golden --exclude __pycache__ -cf - . |
  ssh alvin-desktop "mkdir -p $D && tar -xmf - -C $D"
echo "synced to alvin-desktop:$D"
