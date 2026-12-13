"""Per-token breakdown of a decode profile from an Nsight Systems sqlite export.

usage: python -I prof_an.py PROF.sqlite TOKENS_PER_REQUEST
Finds the request segments (runs of GPU activity with gaps under 50 ms and over 5000 kernels), then for the last
segment prints per token: wall time, GPU kernel busy time (union of intervals), idle time, kernel count, copies by
direction, and the top kernels by time.
"""
import collections
import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
ntok = int(sys.argv[2])
names = dict(db.execute("select id, value from StringIds"))
kern = db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
try:
    mem = db.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
except sqlite3.OperationalError:
    mem = []
try:
    rt = db.execute("select start, end, nameId from CUPTI_ACTIVITY_KIND_RUNTIME order by start").fetchall()
except sqlite3.OperationalError:
    rt = []

segs, cur = [], [kern[0]]
for k in kern[1:]:
    if k[0] - cur[-1][1] > 50e6:
        segs.append(cur); cur = []
    cur.append(k)
segs.append(cur)
big = [s for s in segs if len(s) > 5000]
print(f"kernels {len(kern)}, segments {len(segs)}, request segments {len(big)}: {[len(s) for s in big]}")
if not big:
    sys.exit("no request segment found")
s = big[-1]
t0, t1 = s[0][0], max(k[1] for k in s)
wall = (t1 - t0) / 1e6
busy, end = 0, t0
for a, b, _ in s:
    if b > end:
        busy += b - max(a, end); end = b
busy /= 1e6
kind = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
mc = collections.defaultdict(lambda: [0, 0, 0.0])
for a, b, by, ck in mem:
    if t0 <= a <= t1:
        m = mc[kind.get(ck, ck)]; m[0] += 1; m[1] += by; m[2] += (b - a) / 1e6
print(f"segment: {wall:.0f} ms wall for {ntok} tokens -> {wall/ntok:.2f} ms/token")
print(f"  GPU kernel busy {busy/ntok:.2f} ms/token ({100*busy/wall:.0f}%), idle {(wall-busy)/ntok:.2f} ms/token")
print(f"  kernels {len(s)/ntok:.0f}/token, mean {1000*sum(b-a for a,b,_ in s)/1e6/len(s):.1f} us each")
for k, (n, by, ms) in mc.items():
    print(f"  {k}: {n/ntok:.1f} copies/token, {by/ntok/1e6:.2f} MB/token, {ms/ntok:.3f} ms/token")
calls = collections.defaultdict(lambda: [0, 0.0])
for a, b, nid in rt:
    if t0 <= a <= t1:
        c = calls[names.get(nid, nid)]; c[0] += 1; c[1] += (b - a) / 1e6
print("  top runtime calls per token:", ", ".join(f"{n.split('_v')[0]} {c/ntok:.1f}x {ms/ntok:.2f}ms" for n, (c, ms) in sorted(calls.items(), key=lambda x: -x[1][1])[:6]))
tk = collections.defaultdict(lambda: [0, 0.0])
for a, b, n in s:
    t = tk[names.get(n, n)]; t[0] += 1; t[1] += (b - a) / 1e6
print("  top kernels (ms/token, count/token):")
for n, (c, ms) in sorted(tk.items(), key=lambda x: -x[1][1])[:14]:
    print(f"    {ms/ntok:6.3f}  {c/ntok:6.1f}  {n[:90]}")
