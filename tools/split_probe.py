"""Where does a batch split change llama.cpp's logits? CPU only (CUDA hidden). The first 256 wikitext tokens are
decoded as one batch (A) and with other splits; per-position KLD(A || split) shows whether the change starts at the
batch edge and fades (a lost history window, such as PLE's n-gram or conv) or stays (recurrent state).
Run on alvin-desktop from the project folder:  python -I -X utf8 tools/split_probe.py
"""
import os
import subprocess

import numpy as np

MODEL = "C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
D = os.path.join("data", "split")
N = 256
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
os.makedirs(D, exist_ok=True)
np.fromfile("data/kld/wiki.i32", dtype=np.int32)[:N].tofile(f"{D}/t.i32")


def run(tag, split):
    out = f"{D}/{tag}.f32"
    if not os.path.exists(out):
        subprocess.run(["build/refdump.exe", "--mode", "cpu", "-m", MODEL, "--tokens", f"{D}/t.i32", "--first", "0",
                        "--logits", out, "-t", "4", "--split", split], env=env, capture_output=True, check=True)
    return np.memmap(out, dtype=np.float32, mode="r").reshape(N - 1, -1)


def lsm(x):
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


def kld_rows(a, b):
    r = np.empty(len(a))
    for i in range(len(a)):
        la, lb = lsm(a[i]), lsm(b[i])
        r[i] = (np.exp(la) * (la - lb)).sum()
    return r


A = run("A-256", "256")
cases = {"split 128+128": run("B-128", "128,128"), "split 127+129": run("C-127", "127,129"),
         "one by one": run("S-1", ",".join(["1"] * N))}
for name, B in cases.items():
    k = kld_rows(A, B)
    bands = [(0, 120), (120, 126), (126, 128), (128, 131), (131, 140), (140, 160), (160, 200), (200, 255)]
    print(f"{name:14s} " + "  ".join(f"[{a}:{b}) {k[a:b].mean():.5f}" for a, b in bands))
    top = np.argsort(k)[::-1][:8]
    print(f"{'':14s} largest at positions {sorted(top.tolist())}")
