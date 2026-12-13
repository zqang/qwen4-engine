"""Summarise a local GGUF: architecture keys, tensor types and bytes per group. usage: python -I gguf_arch.py FILE"""
import collections, json, re, struct, sys
TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
         12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
         20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
         29: "IQ1_M", 30: "BF16"}


class Remote_unused:
    def __init__(self, url, chunk=8 << 20):
        self.url, self.chunk, self.buf, self.pos = url, chunk, b"", 0

    def need(self, n):
        while len(self.buf) < self.pos + n:
            start = len(self.buf)
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + self.chunk - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if not data:
                raise EOFError("header longer than the file")
            self.buf += data

    def read(self, n):
        self.need(n)
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def u32(self): return struct.unpack("<I", self.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.read(8))[0]
    def s(self): return self.read(self.u64()).decode("utf-8", "replace")


def value(f, t):
    if t in (0, 1): return f.read(1)[0]
    if t in (2, 3): return struct.unpack("<h", f.read(2))[0]
    if t == 4: return f.u32()
    if t == 5: return struct.unpack("<i", f.read(4))[0]
    if t == 6: return struct.unpack("<f", f.read(4))[0]
    if t == 7: return bool(f.read(1)[0])
    if t == 8: return f.s()
    if t == 9:
        et, n = f.u32(), f.u64()
        if et == 8:
            return [f.s() for _ in range(n)] if n < 64 else (n, [f.s() for _ in range(n)][:3])
        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}[et]
        f.read(size * n)
        return f"<array {n}>"
    if t in (10, 11): return f.u64()
    if t == 12: return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"kv type {t}")



class Local:
    def __init__(self, p): self.f = open(p, "rb"); self.pos = 0
    def read(self, n): b = self.f.read(n); self.pos += n; return b
    def u32(self): return struct.unpack("<I", self.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.read(8))[0]
    def s(self): return self.read(self.u64()).decode("utf-8", "replace")

BPW = {"F32": 32, "F16": 16, "BF16": 16, "Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K": 5.5, "Q4_K": 4.5, "IQ4_XS": 4.25,
       "IQ4_NL": 4.5, "Q3_K": 3.4375, "IQ3_S": 3.4375, "IQ3_XXS": 3.0625, "Q2_K": 2.625, "IQ2_S": 2.5, "Q5_0": 5.5, "Q4_0": 4.5}
f = Local(sys.argv[1])
assert f.read(4) == b"GGUF"
ver, nt, nkv = f.u32(), f.u64(), f.u64()
kv = {}
for _ in range(nkv):
    k = f.s(); kv[k] = value(f, f.u32())
arch = kv.get("general.architecture")
for k, v in kv.items():
    if k.startswith(str(arch) + ".") or k in ("general.architecture", "general.name", "general.file_type"):
        print(f"  {k} = {v}")
groups = collections.defaultdict(lambda: [0, 0, set()])
layers = collections.defaultdict(set)
for _ in range(nt):
    name = f.s(); nd = f.u32(); dims = [f.u64() for _ in range(nd)]; ty = TYPES.get(f.u32()); f.u64()
    n = 1
    for d in dims: n *= d
    g = re.sub(r"^blk\.\d+\.", "blk.N.", name)
    groups[g][0] += 1; groups[g][1] += n * BPW.get(ty, 0) / 8; groups[g][2].add(f"{ty}{dims}")
    m = re.match(r"blk\.(\d+)\.(.*)", name)
    if m: layers[m.group(2)].add(int(m.group(1)))
print(f"tensors {nt}")
for g, (c, b, t) in sorted(groups.items(), key=lambda x: -x[1][1]):
    L = layers.get(g[6:]) if g.startswith("blk.N.") else None
    span = f"L{min(L)}-{max(L)} ({len(L)})" if L else ""
    print(f"  {b/2**20:9.1f} MiB  x{c:<3} {g:38s} {span:16s} {sorted(t)[:3]}")
