"""machine's llama_buffers_mib (crates/machine-coord/src/probe.rs) in Python: the VRAM machine reads from a log must
equal q4e's planned total. usage: python -I tests/buffers.py SERVE.log"""
import math
import re
import sys


def gpu_device(w):
    d = w[:-len("_Mapped")] if w.endswith("_Mapped") else w
    return d == "Metal" or any(d.startswith(p) and len(d) > len(p) and d[len(p):].isdigit() for p in ("CUDA", "MTL"))


def llama_buffers_mib(log):
    runs = [None]
    for line in log.splitlines():
        words = line.split()
        i = next((i for i in range(len(words) - 4) if words[i:i + 3] == ["buffer", "size", "="] and words[i + 4] == "MiB"), None)
        if i is None:
            continue
        try:
            mib = float(words[i + 3])
        except ValueError:
            continue
        dev = i - 1 if i >= 1 and gpu_device(words[i - 1]) else i - 2 if i >= 2 and gpu_device(words[i - 2]) else None
        if dev is None:
            continue
        shaped = dev >= 1 and words[dev - 1].endswith(":") and not any("=" in w for w in words[:dev - 1])
        if shaped and math.isfinite(mib) and 0 <= mib <= 1048576:
            runs[-1] = (runs[-1] or 0) + mib
    vals = [r for r in runs if r is not None]
    return math.ceil(max(vals)) if vals else None


log = open(sys.argv[1], encoding="utf-8", errors="replace").read()
got = llama_buffers_mib(log)
want = int(re.search(r"vram planned (\d+) MiB", log).group(1))
print(f"probe reads {got} MiB, q4e planned {want} MiB")
sys.exit(0 if got is not None and abs(got - want) <= 1 else 1)
