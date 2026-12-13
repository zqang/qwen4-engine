"""Reference ops for qwen4exp (PLAN.md 3.1, 4.2), numpy float64 over dequantized weights. Semantics follow llama.cpp
b13171 src/models/qwen4exp.cpp, delta-net-base.cpp and ggml-cpu ops.cpp; tensors are [T, ...] rows (token first).
Activation quantization: with ACT = None matvecs are exact, so a correct op lands within ~1e-2 relative of llama.cpp
and a semantic error lands far above it. ACT = "cpu" rounds a matvec's input as ggml-cpu does for the weight's type
(Q8_0 weights: Q8_0 blocks with an f16 scale; K-quants and IQ4_XS: Q8_K; BF16/F16: that float type), when the weight
carries its type (qw()). ACT = "cuda" rounds every quantized weight's input to q8_1 (mmvq).
"""
import numpy as np

EPS = 1e-6          # qwen4exp.attention.layer_norm_rms_epsilon (9.99999997e-07 in the file)
HC, D = 4, 2048     # hyper-connection streams, embedding width


ACT = None
Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, BF16, F16, F32 = 8, 12, 13, 14, 20, 23, 30, 1, 0


class QW(np.ndarray):
    """A dequantized weight that remembers its GGML type."""


def qw(arr, qt):
    a = np.asarray(arr).view(QW)
    a.qt = qt
    return a


def _blocks(x, n):
    return np.asarray(x, np.float64).reshape(x.shape[0], -1, n)


def q8_0(x):
    b = _blocks(np.asarray(x, np.float32), 32).astype(np.float32)
    d = (np.abs(b).max(axis=2, keepdims=True) / np.float32(127)).astype(np.float32)
    idd = np.where(d > 0, np.float32(1) / np.where(d > 0, d, 1), 0).astype(np.float32)
    q = np.round(b * idd)
    return (q * d.astype(np.float16).astype(np.float64)).reshape(x.shape)


def q8_1(x):
    b = _blocks(np.asarray(x, np.float32), 32).astype(np.float32)
    d = (np.abs(b).max(axis=2, keepdims=True) / np.float32(127)).astype(np.float32)
    q = np.round(b / np.where(d > 0, d, 1))
    return (q * d.astype(np.float16).astype(np.float64)).reshape(x.shape)


def q8_k(x):
    b = _blocks(np.asarray(x, np.float32), 256).astype(np.float32)
    i = np.abs(b).argmax(axis=2)[..., None]
    mx = np.take_along_axis(b, i, axis=2)
    iscale = np.where(mx != 0, np.float32(-127) / np.where(mx != 0, mx, 1), 0).astype(np.float32)
    q = np.minimum(127, np.round(iscale * b))
    d = np.where(iscale != 0, np.float32(1) / np.where(iscale != 0, iscale, 1), 0).astype(np.float32)
    return (q * d).reshape(x.shape)


def act_round(w, x):
    qt = getattr(w, "qt", None)
    if ACT is None or qt is None or qt == F32:
        return x
    if ACT == "cuda":
        return q8_1(x) if qt not in (BF16, F16) else x
    if qt in (Q8_0, IQ4_NL):
        return q8_0(x)
    if qt in (Q4_K, Q5_K, Q6_K, IQ4_XS):
        return q8_k(x)
    if qt == BF16:
        u = np.asarray(x, np.float32).view(np.uint32)
        u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16).astype(np.uint32)   # round to nearest even
        return u.view(np.float32).astype(np.float64)
    if qt == F16:
        return np.asarray(x, np.float16).astype(np.float64)
    return x


def rms_norm(x, eps=EPS):
    x = np.asarray(x, np.float64)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))  # ggml_softplus


def mv(w, x):
    """x [T, cols] -> [T, rows] for a dequantized weight w [rows, cols]."""
    return act_round(w, np.asarray(x, np.float64)) @ np.asarray(w, np.float64).T


# ---------------------------------------------------------------- hyper-connections
def hc_mix(r, w_norm, w_down_inject, w_up):
    """r [T, 4, 2048] -> (xn [T, 8192], inject [T, 4] or None, gate [T, 8192], mixed [T, 2048]).
    w_down_inject: [260, 8192] (lo rows, then 4 inject rows) or the head's [256, 8192] down weight."""
    t = r.shape[0]
    xn = (rms_norm(r) * np.asarray(w_norm, np.float64).reshape(HC, D)).reshape(t, HC * D)
    lo_inj = mv(w_down_inject, xn) / HC
    n_lo = w_up.shape[1]
    lo, inject = lo_inj[:, :n_lo], (lo_inj[:, n_lo:] if lo_inj.shape[1] > n_lo else None)
    gate = mv(w_up, silu(lo))
    mixed = (xn * sigmoid(gate)).reshape(t, HC, D).mean(axis=1)
    return xn, inject, gate, mixed


def hc_combine(r, block_out, inject):
    """R_s += block_out * 2 sigmoid(inject_s)."""
    return np.asarray(r, np.float64) + block_out[:, None, :] * (2.0 * sigmoid(inject))[:, :, None]


# ---------------------------------------------------------------- gated delta net (linear attention)
GDN_K, GDN_V, GDN_S = 16, 32, 128   # k heads, v heads, head dim


def l2n(x, eps=EPS):
    """build_gdn_l2_norm: rms_norm(x, eps / n) / sqrt(n) over the last axis."""
    n = x.shape[-1]
    return rms_norm(x, eps / n) / np.sqrt(n)


def gdn_layer(x, w, conv_state=None, ssm_state=None):
    """x [T, 2048] -> dict of llama.cpp-named outputs; w: qkvz [12288, 2048], ba [64, 2048], conv [8192, 4] (taps),
    dt [32], a [32], norm [128], out [2048, 4096]. conv_state [3, 8192] (oldest first), ssm_state [32, 128 j, 128 i]."""
    t = x.shape[0]
    o = {}
    qkvz = mv(w["qkvz"], x)
    o["linear_attn_qkvz"] = qkvz
    qkv, z = qkvz[:, :8192], qkvz[:, 8192:]
    ba = mv(w["ba"], x)
    o["beta_alpha"] = ba
    beta = sigmoid(ba[:, :GDN_V])
    gate = softplus(ba[:, GDN_V:] + w["dt"]) * w["a"]
    o["beta_sigmoid"], o["a_softplus"], o["gate"] = beta, softplus(ba[:, GDN_V:] + w["dt"]), gate
    hist = np.zeros((3, 8192)) if conv_state is None else np.asarray(conv_state, np.float64)
    seq = np.concatenate([hist, qkv], axis=0)                       # [3 + T, 8192]
    k = np.asarray(w["conv"], np.float64)                           # [8192, 4], tap 3 is the newest
    conv = sum(seq[j:j + t] * k[:, j] for j in range(4))
    o["conv_output_raw"] = conv
    cs = silu(conv)
    o["conv_output_silu"] = cs
    q = l2n(cs[:, :2048].reshape(t, GDN_K, GDN_S))
    kk = l2n(cs[:, 2048:4096].reshape(t, GDN_K, GDN_S))
    v = cs[:, 4096:].reshape(t, GDN_V, GDN_S)
    o["q_conv_predelta"], o["k_conv_predelta"] = q, kk
    s = np.zeros((GDN_V, GDN_S, GDN_S)) if ssm_state is None else np.array(ssm_state, np.float64)  # s[h, j, i]
    out = np.empty((t, GDN_V, GDN_S))
    for ti in range(t):
        for h in range(GDN_V):
            kh, qh = kk[ti, h % GDN_K], q[ti, h % GDN_K]
            sh = s[h] * np.exp(gate[ti, h])
            delta = (v[ti, h] - sh @ kh) * beta[ti, h]
            sh += np.outer(delta, kh)
            s[h] = sh
            out[ti, h] = (sh @ qh) / np.sqrt(GDN_S)
    o["attn_output"], o["new_state"] = out, s
    fo = (rms_norm(out) * w["norm"]) * sigmoid(z.reshape(t, GDN_V, GDN_S))
    o["final_output"] = fo.reshape(t, 4096)
    o["linear_attn_out"] = mv(w["out"], o["final_output"])
    o["conv_state"] = seq[-3:]
    return o


# ---------------------------------------------------------------- attention (dense causal; QSA selection is M1 later)
N_HEAD, N_KV, HD, N_ROT, ROPE_BASE = 16, 2, 256, 64, 1e7


def rope_neox(x, pos, n_rot=N_ROT, base=ROPE_BASE):
    """x [T, H, d]: NEOX rotation of the first n_rot dims (IMROPE with text positions [p, p, p, 0] reduces to this)."""
    x = np.array(x, np.float64)
    half = n_rot // 2
    theta = np.asarray(pos, np.float64)[:, None] * base ** (-np.arange(half) * 2.0 / n_rot)[None, :]  # [T, half]
    c, s = np.cos(theta)[:, None, :], np.sin(theta)[:, None, :]
    a, b = x[..., :half].copy(), x[..., half:n_rot].copy()
    x[..., :half] = a * c - b * s
    x[..., half:n_rot] = a * s + b * c
    return x


def attn_layer(x, w, pos, k_cache=None, v_cache=None):
    """x [T, 2048]; w: q [8192, 2048], k, v [512, 2048], q_norm, k_norm [256], o [2048, 4096]. Dense causal over
    the cache (f16-rounded K/V, as llama.cpp's cache) plus this batch."""
    t = x.shape[0]
    o = {}
    qf = mv(w["q"], x)
    o["Qcur_full"] = qf
    qg = qf.reshape(t, N_HEAD, 2 * HD)
    q, gate = qg[..., :HD], qg[..., HD:].reshape(t, N_HEAD * HD)
    o["gate_reshaped"] = gate
    k = mv(w["k"], x).reshape(t, N_KV, HD)
    v = mv(w["v"], x).reshape(t, N_KV, HD)
    o["Vcur"] = v
    q = rms_norm(q) * w["q_norm"]
    k = rms_norm(k) * w["k_norm"]
    o["Qcur_normed"], o["Kcur_normed"] = q, k
    q, k = rope_neox(q, pos), rope_neox(k, pos)
    o["Qcur"], o["Kcur"] = q, k
    kf = k.astype(np.float16).astype(np.float64)
    vf = v.astype(np.float16).astype(np.float64)
    if k_cache is not None:
        kf, vf = np.concatenate([k_cache, kf]), np.concatenate([v_cache, vf])
    n0 = kf.shape[0] - t
    out = np.empty((t, N_HEAD, HD))
    for h in range(N_HEAD):
        g = h // (N_HEAD // N_KV)
        sc = (q[:, h] @ kf[:, g].T) / np.sqrt(HD)                   # [T, n_kv]
        sc = np.where(np.arange(kf.shape[0])[None, :] <= (n0 + np.arange(t))[:, None], sc, -np.inf)
        p = np.exp(sc - sc.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        out[:, h] = p @ vf[:, g]
    pre = out.reshape(t, N_HEAD * HD)
    o["attn_pregate"] = pre
    o["gate_sigmoid"] = sigmoid(gate)
    o["attn_gated"] = pre * o["gate_sigmoid"]
    o["attn_output"] = mv(w["o"], o["attn_gated"])
    o["k_cache"], o["v_cache"] = kf, vf
    return o


# ---------------------------------------------------------------- MoE + shared expert
def moe_layer(x, w, expert):
    """x [T, 2048]; w: router [256, 2048], shexp_gate [2048], up_s, gate_s [512, 2048], down_s [2048, 512].
    expert(e) -> (gate [512, 2048], up [512, 2048], down [2048, 512]) dequantized."""
    t = x.shape[0]
    o = {}
    logits = mv(w["router"], x)
    o["ffn_moe_logits"] = logits
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    o["ffn_moe_probs"] = p
    top = np.argsort(-p, axis=1, kind="stable")[:, :8]
    o["ffn_moe_topk"] = top
    wt = np.take_along_axis(p, top, axis=1)
    o["ffn_moe_weights"] = wt
    ssum = wt.sum(axis=1, keepdims=True)
    o["ffn_moe_weights_sum"] = ssum
    wn = wt / np.maximum(ssum, 6.103515625e-5)
    o["ffn_moe_weights_norm"] = wn
    out = np.zeros((t, 2048))
    for ti in range(t):
        for j in range(8):
            g, u, dn = expert(int(top[ti, j]))
            xt = x[ti:ti + 1]
            h = silu(mv(g, xt)) * mv(u, xt)
            out[ti] += wn[ti, j] * mv(dn, h)[0]
    o["ffn_moe_out"] = out
    sh = mv(w["down_s"], silu(mv(w["gate_s"], x)) * mv(w["up_s"], x))
    o["ffn_shexp"] = sh
    sg = sigmoid(np.asarray(x, np.float64) @ np.asarray(w["shexp_gate"], np.float64))[:, None]
    o["shared_expert_gate_sigmoid"] = sg
    o["ffn_out"] = out + sh * sg
    return o


# ---------------------------------------------------------------- PLE (layer 1)
def ple_rows(tokens, mult, offs, vocab, eos=248044, n_gram=3, per_gram=8):
    """Row ids [T, 16] of per_layer_token_embd for a sequence that starts at position 0."""
    rows = np.empty((len(tokens), (n_gram - 1) * per_gram), np.int64)
    for i in range(len(tokens)):
        ctx, cut = [int(tokens[i])], False
        for s in range(1, n_gram):
            tk = int(tokens[i - s]) if i - s >= 0 else -1
            cut = cut or tk < 0 or tk == eos
            ctx.append(eos if cut else tk)
        for n in range(2, n_gram + 1):
            mixed = (ctx[0] * int(mult[0])) & 0xFFFFFFFFFFFFFFFF
            for j in range(1, n):
                mixed ^= (ctx[j] * int(mult[j])) & 0xFFFFFFFFFFFFFFFF
            for g in range(per_gram):
                h = (n - 2) * per_gram + g
                rows[i, h] = mixed % int(vocab[h]) + int(offs[h])
    return rows


def ple_layer(r, emb, w, hist=None):
    """r [T, 4, 2048] residual, emb [T, 2048] gathered rows; w: key [8192, 2048], value [2048, 2048], norm_key,
    norm_query, norm_conv [8192], conv [8192, 4] (taps, newest last). hist: [9, 8192] normalised conv inputs."""
    t = r.shape[0]
    o = {}
    key = mv(w["key"], emb).reshape(t, HC, D)
    val = mv(w["value"], emb)
    key = rms_norm(key) * np.asarray(w["norm_key"], np.float64).reshape(HC, D)
    qry = rms_norm(r) * np.asarray(w["norm_query"], np.float64).reshape(HC, D)
    s = (key * qry).sum(axis=2) / np.sqrt(D)                        # [T, 4]
    gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
    o["ple_gate"] = gate
    gated = val[:, None, :] * gate[:, :, None]                      # [T, 4, 2048]
    o["ple_gated_value"] = gated
    nrm = (rms_norm(gated) * np.asarray(w["norm_conv"], np.float64).reshape(HC, D)).reshape(t, HC * D)
    h0 = np.zeros((9, HC * D)) if hist is None else np.asarray(hist, np.float64)
    seq = np.concatenate([h0, nrm], axis=0)                         # [9 + T, 8192]
    k = np.asarray(w["conv"], np.float64)
    conv = sum(seq[3 * j: 3 * j + t] * k[:, j] for j in range(4))   # dilation 3, tap 3 = the current token
    o["ple_conv_out"] = silu(conv).reshape(t, HC, D)
    o["out"] = r + gated + o["ple_conv_out"]
    o["hist"] = seq[-9:]
    return o
