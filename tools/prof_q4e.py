"""Per-token GPU time by kernel from a q4e bench profile (tools/m2_prof.sh): usage prof_q4e.py PROF.sqlite N_TOKENS"""
import collections
import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
n = int(sys.argv[2])
names = dict(db.execute("select id, value from StringIds"))
kern = db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
try:
    mem = db.execute("select start, end, bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
except sqlite3.OperationalError:
    mem = []
t0, t1 = kern[0][0], kern[-1][1]
busy, last = 0, t0
for s, e, _ in kern:  # union of kernel intervals
    if e > last:
        busy += e - max(s, last)
        last = e
by = collections.defaultdict(lambda: [0, 0])
for s, e, k in kern:
    by[names[k]][0] += e - s
    by[names[k]][1] += 1
wall = (t1 - t0) / 1e6
print(f"{n} tokens: wall {wall / n:.3f} ms/token, kernels busy {busy / 1e6 / n:.3f} ms/token, {len(kern) / n:.0f} kernels/token")
for k, (t, c) in sorted(by.items(), key=lambda x: -x[1][0])[:30]:
    print(f"  {t / 1e6 / n:7.3f} ms/token {c / n:6.1f}/token {t / max(c, 1) / 1e3:8.1f} us  {k}")
# matvecs by launch shape (grid x/y, block x): which weights cost what
shp = collections.defaultdict(lambda: [0, 0])
for s, e, k, gx, gy, gz, bx in db.execute("select start, end, shortName, gridX, gridY, gridZ, blockX from CUPTI_ACTIVITY_KIND_KERNEL"):
    if names[k] in ("k_mv", "k_mvf") or names[k].startswith("k_gemm"):
        shp[(names[k], gx, gy, gz, bx)][0] += e - s
        shp[(names[k], gx, gy, gz, bx)][1] += 1
print("  matvec / GEMM shapes (name grid.x grid.y grid.z block.x):")
for (k, gx, gy, gz, bx), (t, c) in sorted(shp.items(), key=lambda x: -x[1][0])[:20]:
    print(f"  {t / 1e6 / n:7.3f} ms/token {c / n:6.1f}/token {t / max(c, 1) / 1e3:8.1f} us  {k} {gx} {gy} {gz} {bx}")
kinds = collections.defaultdict(lambda: [0, 0])
for s, e, b, ck in mem:
    kinds[ck][0] += e - s
    kinds[ck][1] += b
for ck, (t, b) in kinds.items():
    print(f"  copy kind {ck}: {t / 1e6 / n:.3f} ms/token, {b / 1e6 / n:.2f} MB/token")
