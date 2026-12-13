"""Per-layer check (PLAN.md 4.3): q4e `dump` tensors against refdump tensors of the same tokens and names.
    python -I -X utf8 tools/cmp.py TEST_DIR REF_DIR [NOISE_DIR] [--all]
NOISE_DIR is a second llama.cpp dump of the same tokens (CUDA when REF_DIR is CPU): its distance to REF_DIR is the
noise floor of each tensor, and a tensor passes when rel-RMS(test, ref) <= 2 x floor (or <= 1e-3 when the floor is
smaller). ffn_moe_topk compares top-8 sets per token (pass: >= 99.9 % equal). Prints failures only, unless --all.
"""
import os
import re
import sys

import numpy as np


def rel(a, b):
    a, b = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b ** 2)) + 1e-30))


def load(d, name):
    p = os.path.join(d, name + ".npy")
    return np.load(p) if os.path.exists(p) else None


def key(name):
    m = re.match(r"(.*?)-(\d+)(#\d+)?$", name)
    return (int(m.group(2)), name) if m else (-1 if name in ("hc_init", "ple_embd") else 99, name)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    show_all = "--all" in sys.argv
    test, ref = args[0], args[1]
    noise = args[2] if len(args) > 2 else None
    names = sorted((f[:-4] for f in os.listdir(test) if f.endswith(".npy")), key=key)
    n_ok = n_bad = n_skip = 0
    for name in names:
        r = load(ref, name)
        if r is None:
            n_skip += 1
            continue
        t = load(test, name)
        if t.size != r.size:
            print(f"FAIL {name:28s} size {t.size} vs {r.size}")
            n_bad += 1
            continue
        if "topk" in name:
            k = r.shape[-1] if r.ndim > 1 else 8
            tt, rr = np.sort(t.reshape(-1, k), axis=1), np.sort(r.reshape(-1, k), axis=1)
            same = float((tt == rr).all(axis=1).mean())
            ok = same >= 0.999
            line = f"{'ok  ' if ok else 'FAIL'} {name:28s} top-8 sets equal {100 * same:.2f} %"
        else:
            e = rel(t.reshape(r.shape), r)
            floor = None
            if noise:
                nz = load(noise, name)
                if nz is not None and nz.size == r.size:
                    floor = rel(nz.reshape(r.shape), r)
            lim = max(2 * floor, 1e-3) if floor is not None else 2e-2
            ok = e <= lim
            line = f"{'ok  ' if ok else 'FAIL'} {name:28s} rel {e:.2e}" + (f"  floor {floor:.2e}  ratio {e / max(floor, 1e-12):.2f}" if floor is not None else "")
        n_ok += ok
        n_bad += not ok
        if show_all or not ok:
            print(line)
    print(f"cmp: {n_ok} ok, {n_bad} fail, {n_skip} without a reference -> {'PASS' if n_bad == 0 else 'FAIL'}")
    sys.exit(0 if n_bad == 0 else 1)


if __name__ == "__main__":
    main()
