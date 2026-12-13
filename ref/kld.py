"""Read and compare llama-perplexity-format log-prob files (.kld; tools/perplexity/perplexity.cpp 79-106, 458-523).

File: "_logits_", int32 n_ctx, int32 n_vocab, int32 n_chunk, int32 tokens[n_chunk * n_ctx], then per chunk the
n_ctx - 1 - n_ctx/2 scored positions, each nv = 2*((n_vocab+1)/2) + 4 uint16: float scale, float min_log_prob, then
log p[i] ~= scale * q[i] + min_log_prob over [max_logit - 16, max_logit] (q = 0 at or below that floor).

compare(base, test) follows perplexity.cpp's KL-divergence (191-250): KLD(base || test) summed over the entries
with base log p > -16, same-top rate, and p(target) differences. Here both sides are packed files, so the test side
has the same 16-bit resolution as the base (~2.4e-4 nats).

usage: python -I kld.py BASE.kld TEST.kld
       python -I kld.py --tokens FILE.kld OUT.i32   (write the file's tokens, for refdump --tokens)
"""
import sys

import numpy as np


class Kld:
    def __init__(self, path):
        with open(path, "rb") as f:
            head = f.read(20)
        if head[:8] != b"_logits_":
            raise ValueError(f"{path}: not a .kld file")
        self.n_ctx, self.n_vocab, self.n_chunk = np.frombuffer(head[8:20], dtype="<i4").tolist()
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        self.first = self.n_ctx // 2
        self.per_chunk = self.n_ctx - 1 - self.first
        n_tok = self.n_chunk * self.n_ctx
        self.tokens = np.memmap(path, dtype="<i4", mode="r", offset=20, shape=(n_tok,))
        self.rows = np.memmap(path, dtype="<u2", mode="r", offset=20 + 4 * n_tok, shape=(self.n_chunk * self.per_chunk, self.nv))

    def targets(self):
        """Token each scored row predicts: tokens[chunk * n_ctx + first + i + 1]."""
        idx = [c * self.n_ctx + self.first + i + 1 for c in range(self.n_chunk) for i in range(self.per_chunk)]
        return np.asarray(self.tokens)[idx]

    def log_probs(self, r0, r1):
        """Rows r0..r1 as float32 log-probs [n, n_vocab], and a mask of entries above the floor (q > 0)."""
        raw = np.asarray(self.rows[r0:r1])
        hdr = raw[:, :4].copy().view("<f4")  # [n, 2]: scale, min_log_prob
        q = raw[:, 4:4 + self.n_vocab]
        lp = hdr[:, :1] * q.astype(np.float32) + hdr[:, 1:2]
        return lp, q > 0


def compare(base, test, step=64):
    if (base.n_ctx, base.n_vocab, base.n_chunk) != (test.n_ctx, test.n_vocab, test.n_chunk):
        raise ValueError("files differ in n_ctx, n_vocab or n_chunk")
    if not np.array_equal(np.asarray(base.tokens), np.asarray(test.tokens)):
        raise ValueError("files hold different tokens")
    tgt = base.targets()
    n = base.rows.shape[0]
    kld = np.empty(n)
    same = np.empty(n, dtype=bool)
    p_diff = np.empty(n)
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        lb, _ = base.log_probs(r0, r1)
        lt, _ = test.log_probs(r0, r1)
        keep = lb > -16.0
        pb = np.where(keep, np.exp(lb), 0.0)
        kld[r0:r1] = (pb * np.where(keep, lb - lt, 0.0)).sum(axis=1)
        same[r0:r1] = lb.argmax(axis=1) == lt.argmax(axis=1)
        rows = np.arange(r1 - r0)
        t = tgt[r0:r1]
        p_diff[r0:r1] = np.exp(lt[rows, t]) - np.exp(lb[rows, t])
    return {
        "n": n,
        "kld_mean": float(kld.mean()),
        "kld_stderr": float(kld.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0,
        "kld_p99": float(np.percentile(kld, 99)),
        "kld_max": float(kld.max()),
        "same_top": float(same.mean()),
        "p_diff_mean": float(p_diff.mean()),
        "p_diff_rms": float(np.sqrt((p_diff ** 2).mean())),
        "p_diff_max": float(np.abs(p_diff).max()),
    }


if __name__ == "__main__":
    if sys.argv[1] == "--tokens":
        k = Kld(sys.argv[2])
        np.asarray(k.tokens).astype("<i4").tofile(sys.argv[3])
        print(f"{k.n_chunk} chunks x {k.n_ctx} tokens -> {sys.argv[3]}")
        sys.exit(0)
    a, b = Kld(sys.argv[1]), Kld(sys.argv[2])
    r = compare(a, b)
    print(f"{r['n']} positions: KLD {r['kld_mean']:.6f} +/- {r['kld_stderr']:.6f} (p99 {r['kld_p99']:.6f}, max {r['kld_max']:.6f}), "
          f"same top {100 * r['same_top']:.2f} %, dp mean {r['p_diff_mean']:+.5f} rms {r['p_diff_rms']:.5f} max {r['p_diff_max']:.5f}")
