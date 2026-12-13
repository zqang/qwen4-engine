"""Minimal GGUF v3 reader for the reference model: metadata, tensor table, mmap'd tensor bytes, dequantization.

Opens every shard of a split model (name-0000N-of-0000M.gguf) as one table. Dequantization uses the vendored
llama.cpp gguf-py subset in vendor/ggufq (the oracle the CUDA kernels are tested against).

usage (metadata dump): python gguf.py FIRST_SHARD.gguf [tensor-name-regex]
"""
import mmap
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
from ggufq import GGML_QUANT_SIZES, GGMLQuantizationType, dequantize  # noqa: E402

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class _Cur:
    def __init__(self, buf):
        self.buf, self.pos = buf, 0

    def take(self, fmt):
        v = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += struct.calcsize(fmt)
        return v[0]

    def str(self):
        n = self.take("<Q")
        s = bytes(self.buf[self.pos:self.pos + n]).decode("utf-8", "replace")
        self.pos += n
        return s

    def value(self, t):
        if t in _SCALAR:
            return self.take(_SCALAR[t])
        if t == 8:
            return self.str()
        if t == 9:
            et, n = self.take("<I"), self.take("<Q")
            if et == 8:
                return [self.str() for _ in range(n)]
            if et == 9:
                raise ValueError("nested arrays are not supported")
            fmt = _SCALAR[et]
            a = np.frombuffer(self.buf, dtype=np.dtype(fmt), count=n, offset=self.pos)
            self.pos += n * struct.calcsize(fmt)
            return a
        raise ValueError(f"unknown GGUF value type {t}")


class Tensor:
    __slots__ = ("name", "shape", "qtype", "data")

    def __init__(self, name, shape, qtype, data):
        # shape is in numpy order (slowest first): ggml ne[] reversed
        self.name, self.shape, self.qtype, self.data = name, shape, qtype, data

    def __repr__(self):
        return f"{self.name} {GGMLQuantizationType(self.qtype).name} {list(self.shape)}"

    def rows(self, idx=None):
        """Dequantize all rows (innermost axis), or the flat rows idx (int list or slice), to float32 [n, ne0]."""
        bs, ts = GGML_QUANT_SIZES[GGMLQuantizationType(self.qtype)]
        raw = self.data.reshape(-1, self.shape[-1] // bs * ts)
        if idx is not None:
            raw = raw[idx]
        out = dequantize(np.ascontiguousarray(raw), GGMLQuantizationType(self.qtype))
        return out.reshape(-1, self.shape[-1])

    def f32(self):
        """The whole tensor as float32 in numpy order."""
        return self.rows().reshape(self.shape)


class Model:
    def __init__(self, first_shard):
        m = re.match(r"(.*)-(\d{5})-of-(\d{5})\.gguf$", first_shard)
        paths = [f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf" for i in range(1, int(m.group(3)) + 1)] if m else [first_shard]
        self.kv, self.tensors, self._maps = {}, {}, []
        for p in paths:
            self._open(p)

    def _open(self, path):
        f = open(path, "rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self._maps.append((f, mm))
        c = _Cur(mm)
        if c.take("<4s") != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        if c.take("<I") != 3:
            raise ValueError(f"{path}: only GGUF v3 is supported")
        n_t, n_kv = c.take("<Q"), c.take("<Q")
        for _ in range(n_kv):
            k = c.str()
            self.kv[k] = c.value(c.take("<I"))
        infos = []
        for _ in range(n_t):
            name = c.str()
            nd = c.take("<I")
            ne = [c.take("<Q") for _ in range(nd)]
            infos.append((name, ne, c.take("<I"), c.take("<Q")))
        align = int(self.kv.get("general.alignment", 32))
        base = (c.pos + align - 1) // align * align
        whole = np.frombuffer(mm, dtype=np.uint8)
        for name, ne, qt, off in infos:
            bs, ts = GGML_QUANT_SIZES[GGMLQuantizationType(qt)]
            nbytes = int(np.prod(ne, dtype=np.int64)) // bs * ts
            self.tensors[name] = Tensor(name, tuple(reversed(ne)), qt, whole[base + off: base + off + nbytes])

    def get(self, name):
        return self.tensors[name]

    def has(self, name):
        return name in self.tensors

    def arch(self, key, default=None):
        return self.kv.get(f"{self.kv['general.architecture']}.{key}", default)


def _short(v):
    if isinstance(v, np.ndarray):
        return f"array[{len(v)}] {v[:12].tolist()}{' ...' if len(v) > 12 else ''}"
    if isinstance(v, list):
        return f"list[{len(v)}] {v[:5]}{' ...' if len(v) > 5 else ''}"
    if isinstance(v, str) and len(v) > 160:
        return repr(v[:160]) + f"... ({len(v)} chars)"
    return repr(v)


if __name__ == "__main__":
    md = Model(sys.argv[1])
    for k in sorted(md.kv):
        print(f"{k} = {_short(md.kv[k])}")
    pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else re.compile(r"^(?!blk\.)|^blk\.(0|3|40)\.")
    for t in md.tensors.values():
        if pat.search(t.name):
            print(t)
