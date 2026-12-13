"""Quality-suite comparison (PLAN.md 4.5): eval_tasks.py outputs of llama-server (A) and q4e (B), item by item.
Per task: accuracy of each; the items only one got right; a one-sided two-proportion z-test for "B is worse than A"
(the gate: p > 0.2) and the exact one-sided sign test on the items they disagree on.

usage: python -I tools/paired.py A-tasks.json B-tasks.json
"""
import json
import math
import sys


def check():  # known answers
    assert abs(sign_p(5, 10) - 0.623046875) < 1e-12 and sign_p(0, 0) == 1.0
    assert abs(z_p(50, 100, 50, 100) - 0.5) < 1e-12


def z_p(ka, n, kb, m):  # P(Z >= z) for z = (pa - pb) / se under the pooled null
    pa, pb, p = ka / n, kb / m, (ka + kb) / (n + m)
    se = math.sqrt(p * (1 - p) * (1 / n + 1 / m)) or 1e-12
    return 0.5 * math.erfc((pa - pb) / se / math.sqrt(2))


def sign_p(b, n):  # P(X >= b), X ~ Binomial(n, 1/2)
    return sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n if n else 1.0


check()
A = {(x["task"], x["id"]): x["correct"] for x in json.load(open(sys.argv[1]))}
B = {(x["task"], x["id"]): x["correct"] for x in json.load(open(sys.argv[2]))}
for task in sorted({t for t, _ in A}):
    keys = [k for k in A if k[0] == task and k in B]
    ka, kb = sum(A[k] for k in keys), sum(B[k] for k in keys)
    only_a = sum(A[k] and not B[k] for k in keys)
    only_b = sum(B[k] and not A[k] for k in keys)
    p = z_p(ka, len(keys), kb, len(keys))
    print(f"{task}: A {ka}/{len(keys)}, B {kb}/{len(keys)}; only A {only_a}, only B {only_b}; "
          f"two-proportion p {p:.3f}, sign p {sign_p(only_a, only_a + only_b):.3f} -> {'pass' if p > 0.2 else 'FAIL'}")
