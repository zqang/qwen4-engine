"""Per-op semantics check of ref/ops.py against a refdump tensor dump (PLAN.md 4.3): every op is fed llama.cpp's own
inputs from the dump, and each output is compared with llama.cpp's tensor of the same name (relative RMS error).
The dump must come from one batch that starts at position 0 (refdump --dump, -ub >= ctx).
    python -I -X utf8 ref/layer_check.py MODEL DUMP_DIR TOKENS.i32 [LAYER ...]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ops  # noqa: E402
from gguf import Model  # noqa: E402

LIMIT = 2e-2   # a semantic error is far above this; activation rounding is ~1e-3


def rel(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.sqrt(np.mean((a - b) ** 2)) / (np.sqrt(np.mean(b ** 2)) + 1e-30))


class Dump:
    def __init__(self, d):
        self.d = d

    def has(self, name):
        return os.path.exists(os.path.join(self.d, name + ".npy"))

    def __getitem__(self, name):
        return np.load(os.path.join(self.d, name + ".npy"))


bad = []


def check(name, mine, ref):
    e = rel(mine.reshape(ref.shape), ref)
    ok = e < LIMIT
    if not ok:
        bad.append(name)
    print(f"  {'ok  ' if ok else 'FAIL'} {name:34s} rel {e:.2e}")


def main():
    model, dd, tf = sys.argv[1], sys.argv[2], sys.argv[3]
    layers = [int(a) for a in sys.argv[4:]] or [0, 1, 3]
    m = Model(model)
    d = Dump(dd)
    toks = np.fromfile(tf, dtype=np.int32)
    t = len(toks)
    W = lambda n: ops.qw(m.get(n).f32(), m.get(n).qtype)  # noqa: E731
    ops.ACT = os.environ.get("Q4E_ACT") or None
    cache = {}

    for il in layers:
        b = f"blk.{il}."
        print(f"layer {il}")
        r_in = d["hc_init"] if il == 0 else d[f"l_last-{il - 1}"]
        r_in = r_in.reshape(t, ops.HC, ops.D)
        if m.has(b + "ple_key.weight"):
            emb = d["ple_embd"]
            rows = ops.ple_rows(toks, m.arch("ple.layer_multipliers"), m.arch("ple.head_offsets"), m.arch("ple.head_vocab_sizes"))
            mine_emb = m.get("per_layer_token_embd.weight").rows(rows.ravel()).reshape(t, -1)
            check("ple_embd (gather)", mine_emb, emb)
            p = ops.ple_layer(r_in, emb, {"key": W(b + "ple_key.weight"), "value": W(b + "ple_value.weight"),
                                         "norm_key": W(b + "ple_norm_key.weight"), "norm_query": W(b + "ple_norm_query.weight"),
                                         "norm_conv": W(b + "ple_norm_conv.weight"), "conv": W(b + "ple_conv1d.weight")})
            for n in ("ple_gate", "ple_gated_value", "ple_conv_out"):
                check(f"{n}-{il}", p[n], d[f"{n}-{il}"])
            r_in = p["out"]
        xn, inj, gate, mixed = ops.hc_mix(r_in, W(b + "hc_attn_norm.weight"), W(b + "hc_attn_down_inject.weight"), W(b + "hc_attn_up.weight"))
        check(f"hc_norm-{il}", xn, d[f"hc_norm-{il}"])
        if d.has(f"hc_inject-{il}"):
            check(f"hc_inject-{il}", inj, d[f"hc_inject-{il}"])
        check(f"hc_gate-{il}", gate, d[f"hc_gate-{il}"])
        check(f"hc_mixed-{il}", mixed, d[f"hc_mixed-{il}"])
        x = d[f"hc_mixed-{il}"]
        if m.has(b + "attn_qkv_gate.weight"):
            g = ops.gdn_layer(x, {"qkvz": W(b + "attn_qkv_gate.weight"), "ba": W(b + "ssm_beta_alpha.weight"),
                                  "conv": W(b + "ssm_conv1d.weight"), "dt": W(b + "ssm_dt.bias"), "a": W(b + "ssm_a"),
                                  "norm": W(b + "ssm_norm.weight"), "out": W(b + "ssm_out.weight")})
            for n in ("linear_attn_qkvz", "beta_alpha", "beta_sigmoid", "a_softplus", "gate", "conv_output_raw",
                      "conv_output_silu", "q_conv_predelta", "k_conv_predelta", "attn_output", "new_state",
                      "final_output", "linear_attn_out"):
                if d.has(f"{n}-{il}"):
                    check(f"{n}-{il}", g[n], d[f"{n}-{il}"])
            blk_out = d[f"linear_attn_out-{il}"]
        else:
            a = ops.attn_layer(x, {"q": W(b + "attn_q.weight"), "k": W(b + "attn_k.weight"), "v": W(b + "attn_v.weight"),
                                   "q_norm": W(b + "attn_q_norm.weight"), "k_norm": W(b + "attn_k_norm.weight"),
                                   "o": W(b + "attn_output.weight")}, np.arange(t))
            for n in ("Qcur_full", "gate_reshaped", "Qcur_normed", "Kcur_normed", "Qcur", "Kcur#1", "attn_pregate",
                      "gate_sigmoid", "attn_gated", "attn_output"):  # Kcur-il is the projection, Kcur-il#1 the roped K
                if d.has(f"{n.split('#')[0]}-{il}" + (f"#{n.split('#')[1]}" if "#" in n else "")):
                    check(f"{n}-{il}", a[n.split("#")[0]], d[f"{n.split('#')[0]}-{il}" + (f"#{n.split('#')[1]}" if "#" in n else "")])
            blk_out = d[f"attn_output-{il}"]
        inj_ref = d[f"hc_inject-{il}"] if d.has(f"hc_inject-{il}") else inj
        r1 = ops.hc_combine(r_in, blk_out, inj_ref)
        check(f"hc_combine-{il}", r1, d[f"hc_combine-{il}"])
        r1 = d[f"hc_combine-{il}"].reshape(t, ops.HC, ops.D)
        xn, inj2, gate, mixed = ops.hc_mix(r1, W(b + "hc_ffn_norm.weight"), W(b + "hc_ffn_down_inject.weight"), W(b + "hc_ffn_up.weight"))
        check(f"hc_norm-{il}#1", xn, d[f"hc_norm-{il}#1"])
        check(f"hc_gate-{il}#1", gate, d[f"hc_gate-{il}#1"])
        check(f"hc_mixed-{il}#1", mixed, d[f"hc_mixed-{il}#1"])
        x = d[f"hc_mixed-{il}#1"]
        tg, tu, td = m.get(b + "ffn_gate_exps.weight"), m.get(b + "ffn_up_exps.weight"), m.get(b + "ffn_down_exps.weight")

        def expert(e):
            k = (il, e)
            if k not in cache:
                cache.clear() if len(cache) > 600 else None
                cache[k] = (ops.qw(tg.rows(slice(e * 512, (e + 1) * 512)), tg.qtype),
                            ops.qw(tu.rows(slice(e * 512, (e + 1) * 512)), tu.qtype),
                            ops.qw(td.rows(slice(e * 2048, (e + 1) * 2048)), td.qtype))
            return cache[k]
        f = ops.moe_layer(x, {"router": W(b + "ffn_gate_inp.weight"), "shexp_gate": W(b + "ffn_gate_inp_shexp.weight"),
                              "up_s": W(b + "ffn_up_shexp.weight"), "gate_s": W(b + "ffn_gate_shexp.weight"),
                              "down_s": W(b + "ffn_down_shexp.weight")}, expert)
        for n in ("ffn_moe_logits", "ffn_moe_probs", "ffn_moe_weights_norm", "ffn_moe_out", "ffn_shexp",
                  "shared_expert_gate_sigmoid", "ffn_out"):
            check(f"{n}-{il}", f[n], d[f"{n}-{il}"])
        if d.has(f"ffn_moe_topk-{il}"):
            ref_top = np.sort(d[f"ffn_moe_topk-{il}"].reshape(t, -1), axis=1)
            same = float((np.sort(f["ffn_moe_topk"], axis=1) == ref_top).all(axis=1).mean())
            print(f"  {'ok  ' if same == 1 else 'diff'} ffn_moe_topk-{il} sets equal on {same * 100:.1f} % of tokens")
        r2 = ops.hc_combine(r1, d[f"ffn_out-{il}"], d[f"hc_inject-{il}#1"] if d.has(f"hc_inject-{il}#1") else inj2)
        check(f"l_last-{il}", r2, d[f"l_last-{il}"])

    if d.has("result_norm"):
        print("head")
        r = d["h_nextn"].reshape(t, ops.HC, ops.D)
        xn, _, gate, mixed = ops.hc_mix(r, W("output_hc_norm.weight"), W("output_hc_down.weight"), W("output_hc_up.weight"))
        check("hc_norm (head)", xn, d["hc_norm"])
        check("result_norm", mixed, d["result_norm"])
        out = m.get("output.weight")
        sel = np.arange(0, 248320, 97)
        check("result_output (every 97th row)", ops.mv(ops.qw(out.rows(sel), out.qtype), d["result_norm"]), d["result_output"][:, sel])
    print("layer check:", "PASS" if not bad else "FAIL " + ", ".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
