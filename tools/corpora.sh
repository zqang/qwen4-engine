#!/usr/bin/env bash
# Test texts on alvin-desktop (data/corpora). wiki: wikitext-2 test, used in place. long: 300 KB of continuous
# wikitext-2 train articles (enough for 2 chunks of 8,192 tokens). chat4, tools and docs30k come with refdump token files.
set -euo pipefail
cd "$(dirname "$0")/.."
W=/c/Users/alvin/dev-runs/qwen4-llama/data/wikitext-2-raw
mkdir -p data/corpora
head -c 300000 $W/wiki.train.raw > data/corpora/long.txt
# prose30k (tools/chat_corpora.py): the next 400 KB, not overlapping long
tail -c +300001 $W/wiki.train.raw | head -c 400000 > data/corpora/prose.txt
wc -c data/corpora/long.txt data/corpora/prose.txt
