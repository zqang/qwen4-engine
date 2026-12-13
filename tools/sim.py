"""Replay a llama.cpp MoE routing trace (LLAMA_MOE_CACHE_TRACE, "MCT1") through cache policies.

usage: python3 -I sim.py TRACE [BUDGET_MIB ...]
Single-token decode records only (prompt batches warm the cache but are not scored); the first 256 decode tokens
are warm-up. Prints hit rate and miss MB per token for: LRU, CRF (recency+frequency, like llama.cpp), static top
(the most used experts of the whole trace, fixed), Belady (evicts the expert used farthest in the future: the best any
demand cache can do). Also prints temporal reuse and the unique experts per layer for batches of 1-3 tokens.
"""
import collections
import heapq
import struct
import sys


def read(path):
    data = open(path, "rb").read()
    assert data[:4] == b"MCT1"
    pos = 4

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return v

    n_layer, n_used, n_group = take("3I")
    ebytes = {}
    for _ in range(n_group):
        _, n_expert, n_l = take("3I")
        layers = take(f"{n_l}I")
        take("2d"); take("3Q")
        (nt,) = take("I")
        nb = sum(take(f"{nt}Q"))
        for il in layers:
            ebytes[il] = nb
    recs = []
    while pos < len(data):
        il, nu, n = struct.unpack_from("<3i", data, pos); pos += 12
        recs.append((il, nu, struct.unpack_from(f"<{n}i", data, pos))); pos += 4 * n
    return n_layer, n_used, n_expert, ebytes, recs


n_layer, n_used, n_expert, ebytes, recs = read(sys.argv[1])
budgets = [float(x) for x in sys.argv[2:]] or [4400.0]
first = min(il for il, _, _ in recs)
# events: (key, bytes, scored); a prompt batch record touches its unique experts unscored
events, tok = [], 0
dec_tokens = 0
for il, nu, ids in recs:
    single = len(ids) == nu
    if il == first and single:
        dec_tokens += 1
    scored = single and dec_tokens > 256
    for e in (sorted(set(ids)) if not single else ids):
        events.append((il * n_expert + e, ebytes[il], scored))
n_scored_tok = dec_tokens - 256
print(f"layers {n_layer}, experts {n_expert}, used {n_used}, decode tokens {dec_tokens} (scored {n_scored_tok}), "
      f"expert MB {min(ebytes.values())/1e6:.3f}-{max(ebytes.values())/1e6:.3f}, all experts {sum(ebytes[il] for il in ebytes)*n_expert/2**20:.0f} MiB")
need = sum(b for _, b, s in events if s)
print(f"expert bytes needed per decode token: {need/n_scored_tok/1e6:.1f} MB")

# next use index for Belady
nxt = [0] * len(events)
last = {}
for i in range(len(events) - 1, -1, -1):
    k = events[i][0]
    nxt[i] = last.get(k, 1 << 60)
    last[k] = i
count = collections.Counter(k for k, _, s in events)


def run(policy, budget):
    cap = budget * 2**20
    used = 0
    res = {}            # key -> bytes
    miss_b = hit = miss = 0
    lru = collections.OrderedDict()
    crf, lastu = {}, {}
    heap = []           # Belady: (-next_use, key)
    static = None
    if policy == "static":
        static, acc = set(), 0
        for k, c in count.most_common():
            b = ebytes[k // n_expert]
            if acc + b <= cap:
                static.add(k); acc += b
    for i, (k, b, s) in enumerate(events):
        if policy == "static":
            h = k in static
        else:
            h = k in res
        if s:
            if h: hit += 1
            else: miss += 1; miss_b += b
        if policy == "static":
            continue
        if policy == "lru":
            if h: lru.move_to_end(k)
            else:
                while used + b > cap and lru:
                    v, vb = lru.popitem(last=False); used -= vb; del res[v]
                lru[k] = b; res[k] = b; used += b
        elif policy == "crf":   # decayed use count, half-life 128 tokens of its layer ~ 128*n_layer events
            t = i
            c = crf.get(k, 0.0) * 0.5 ** ((t - lastu.get(k, t)) / (128 * n_layer * n_used)) + 1.0
            crf[k], lastu[k] = c, t
            if not h:
                while used + b > cap and res:
                    # evict the lowest decayed CRF (sampled for speed: scan all, fine at this size)
                    v = min(res, key=lambda q: crf[q] * 0.5 ** ((t - lastu[q]) / (128 * n_layer * n_used)))
                    used -= res.pop(v)
                res[k] = b; used += b
        elif policy == "belady":
            if h:
                heapq.heappush(heap, (-nxt[i], k))
                res[k] = (b, nxt[i])
            else:
                while used + b > cap and res:
                    nu_, v = heapq.heappop(heap)
                    if v in res and res[v][1] == -nu_:
                        used -= res.pop(v)[0]
                res[k] = (b, nxt[i]); used += b
                heapq.heappush(heap, (-nxt[i], k))
    return hit / (hit + miss), miss_b / n_scored_tok / 1e6


for bud in budgets:
    print(f"\nbudget {bud:.0f} MiB ({100*bud/(sum(ebytes.values())*n_expert/2**20):.0f}% of the experts)")
    for p in ("lru", "crf", "static", "belady"):
        if p == "crf" and bud > 6000:
            continue
        h, mb = run(p, bud)
        print(f"  {p:7s} hit {100*h:5.1f}%   miss {mb:6.1f} MB/token")

# temporal reuse and batch unions, decode only
per_layer = collections.defaultdict(list)
for il, nu, ids in recs:
    if len(ids) == nu:
        per_layer[il].append(set(ids))
reuse = [len(a & b) / n_used for L in per_layer.values() for a, b in zip(L, L[1:])]
print(f"\nsame expert as the previous token at that layer: {100*sum(reuse)/len(reuse):.1f}%")
for k in (1, 2, 3, 4):
    u = [len(set().union(*L[j:j + k])) for L in per_layer.values() for j in range(0, len(L) - k, k)]
    print(f"  unique experts per layer for {k} consecutive tokens: {sum(u)/len(u):.1f}")
