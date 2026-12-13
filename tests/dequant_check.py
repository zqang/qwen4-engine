"""Host dequant (src/quant.h, through q4e_test) vs ref/gguf.py: bit-exact on >= 1000 random blocks per type.
usage: python -I tests/dequant_check.py FIRST_SHARD.gguf build/q4e_test.exe"""
import collections
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
import gguf  # noqa: E402

model, exe = sys.argv[1], sys.argv[2]
m = gguf.Model(model)
rng = np.random.default_rng(20261213)
by_type = collections.defaultdict(list)
for t in m.tensors.values():
    by_type[gguf.GGMLQuantizationType(t.qtype).name].append(t)
ok = True
with tempfile.TemporaryDirectory() as tmp:
    for name, ts in sorted(by_type.items()):
        ts = sorted(ts, key=lambda t: t.name)
        ts = list({id(t): t for t in (ts[0], ts[len(ts) // 2], ts[-1])}.values())  # first, middle, last by name
        bs = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(ts[0].qtype)][0]
        blocks = bad = 0
        for t in ts:
            unit = bs if bs > 1 else math.gcd(32, t.shape[-1])  # plain float types: count 32-value units
            n_rows = int(np.prod(t.shape[:-1], dtype=np.int64))
            per_row = t.shape[-1] // unit
            k = max(4, -(-1000 // (per_row * len(ts))))
            pick = rng.choice(n_rows, size=min(k, n_rows), replace=False)  # k distinct rows
            rows = np.unique(np.concatenate([[0, n_rows - 1], pick])).astype(np.int64)
            rows.tofile(os.path.join(tmp, "rows.i64"))
            out = os.path.join(tmp, "out.f32")
            r = subprocess.run([exe, "dequant", model, t.name, os.path.join(tmp, "rows.i64"), out], capture_output=True, text=True)
            if r.returncode:
                print(f"FAIL {name} {t.name}: q4e_test exit {r.returncode}: {r.stderr.strip()}")
                ok = False
                continue
            got = np.fromfile(out, dtype=np.float32).reshape(len(rows), -1)
            ref = t.rows(rows).astype(np.float32)
            diff = (got.view(np.uint32) != ref.view(np.uint32)).reshape(len(rows), -1, unit).any(axis=2)
            blocks += diff.size
            bad += int(diff.sum())
        status = "ok  " if bad == 0 and blocks >= 1000 else "FAIL"
        ok = ok and status == "ok  "
        print(f"{status} {name:7s} {blocks:6d} blocks in {len(ts)} tensors, {bad} differ")
print("dequant bit-exact:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
