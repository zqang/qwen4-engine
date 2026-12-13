"""Expert-cache policy replay (PLAN.md M6): replays `q4e predict --trace` files (int32 [N][40][8], every decode step's
experts per layer, in rank order) through a cache of S slots shared by all layers, and prints misses per token for
each policy after a warm-up. A layer's hits are refreshed first; each miss then takes a victim among the slots not
used by this layer in this step (as the engine's router does).
  lru     least recently used (the engine's policy; checks the replay against the engine's own miss count)
  lfu     decayed frequency per expert, kept while it is out of the cache too (score halves every HALF steps): the
          slot whose expert has the lowest score goes
  lru2    LRU-2 with per-expert history: the oldest second-to-last use goes (seen once: first, oldest first)
  opt     Belady (the next use farthest away): the bound no online policy beats
usage: python -I tools/policy_sim.py TRACE.i32 [TRACE2.i32 ...] [--slots 3384,3839] [--warm 500] [--half 64,256]
"""
import sys

import numpy as np

NL, TOPK, NEXP = 40, 8, 256


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def run(trace, S, policy, warm, half=128.0):
    N = trace.shape[0]
    keys = trace.reshape(N, NL, TOPK) + (np.arange(NL) * NEXP)[None, :, None]
    flat = keys.reshape(-1)
    nxt = None
    if policy == "opt":  # next use position of every access
        nxt = np.full(flat.size, np.iinfo(np.int64).max, dtype=np.int64)
        last = {}
        for i in range(flat.size - 1, -1, -1):
            k = int(flat[i])
            nxt[i] = last.get(k, np.iinfo(np.int64).max)
            last[k] = i
    BIG = np.iinfo(np.int64).max
    slot_of = np.full(NL * NEXP, -1, dtype=np.int64)
    key_of = np.full(S, -1, dtype=np.int64)
    t1 = np.full(S, -1.0)  # slot's last use (step * 64 + layer)
    k1 = np.full(NL * NEXP, -1e18)  # per expert: last and second-to-last use (lru2), decayed count at kts (lfu)
    k2 = np.full(NL * NEXP, -1e18)
    ksc = np.zeros(NL * NEXP)
    kts = np.zeros(NL * NEXP)
    nu = np.full(S, BIG, dtype=np.int64)  # opt: next use position (empty slots first)
    lam = np.log(2.0) / (half * 64.0)
    miss = 0
    pos = 0
    for n in range(N):
        for layer in range(NL):
            now = n * 64.0 + layer
            ks = keys[n, layer]
            hit_sl, miss_k = [], []
            for r in range(TOPK):
                sl = slot_of[ks[r]]
                (hit_sl if sl >= 0 else miss_k).append((r, sl, ks[r]))
            for r, sl, k in hit_sl:  # hits first
                t1[sl] = now
                if nxt is not None:
                    nu[sl] = nxt[pos + r]
            for r, _, k in miss_k:
                ok = t1 != now
                kk = np.maximum(key_of, 0)
                empty = key_of < 0
                if policy == "lru":
                    v = np.where(ok, t1, np.inf).argmin()
                elif policy == "lru2":  # seen once (k2 never): first, by last use; else the oldest 2nd-to-last use
                    c = np.where(k2[kk] < -1e17, k1[kk] - 1e15, k2[kk])
                    v = np.where(ok, np.where(empty, -np.inf, c), np.inf).argmin()
                elif policy == "lfu":
                    c = ksc[kk] * np.exp(-lam * (now - kts[kk]))
                    v = np.where(ok, np.where(empty, -np.inf, c), np.inf).argmin()
                else:
                    v = np.where(ok, nu, -1).argmax()
                if key_of[v] >= 0:
                    slot_of[key_of[v]] = -1
                key_of[v], slot_of[k] = k, v
                t1[v] = now
                if nxt is not None:
                    nu[v] = nxt[pos + r]
                if n >= warm:
                    miss += 1
            for k in ks:  # per-expert history: every use, hit or miss
                k2[k], k1[k] = k1[k], now
                ksc[k] = ksc[k] * np.exp(-lam * (now - kts[k])) + 1.0
                kts[k] = now
            pos += TOPK
    return miss / max(1, N - warm)


def main():
    files = [a for a in sys.argv[1:] if a.endswith(".i32")]
    slots = [int(x) for x in arg("--slots", "3384,3839").split(",")]
    warm = int(arg("--warm", "500"))
    halves = [float(x) for x in arg("--half", "64,256").split(",")]
    for f in files:
        tr = np.fromfile(f, dtype=np.int32)
        tr = tr.reshape(-1, NL * TOPK)
        for S in slots:
            res = {"lru": run(tr, S, "lru", warm), "lru2": run(tr, S, "lru2", warm)}
            for h in halves:
                res[f"lfu{int(h)}"] = run(tr, S, "lfu", warm, h)
            res["opt"] = run(tr, S, "opt", warm)
            print(f"{f} ({tr.shape[0]} steps, warm {warm}) slots {S}: misses/token " +
                  "  ".join(f"{k} {v:.2f}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
