"""Quality suite, thinking on (PLAN.md M4): the first N GSM8K questions of eval_tasks.py's set, greedy, the server's
default thinking (on), up to 6,144 tokens. Writes eval_tasks.py's item format (tools/paired.py compares two files) and
prints accuracy and the decode rate over all answers (generated tokens / generation time: long reasoning text).
usage: python -I -X utf8 tools/think_eval.py BASE_URL GSM8K.json OUT.json [N]   (N default 40)
"""
import json
import re
import sys
import urllib.request

base, data, out = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 40


def num(s):
    m = re.findall(r"-?\d+(?:\.\d+)?", s.replace(",", "").replace("$", ""))
    return m[-1] if m else None


items, toks, ms, dn, da = [], 0, 0.0, 0, 0
for i, r in enumerate(json.load(open(data, encoding="utf-8"))[:n]):
    body = {"messages": [{"role": "user", "content": r["question"] + "\n\nOn the last line write only: #### <number>"}],
            "max_tokens": 6144, "temperature": 0}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    a = json.load(urllib.request.urlopen(req, timeout=1800))
    text = a["choices"][0]["message"].get("content") or ""
    gold, got = num(r["answer"].split("####")[-1]), num(text.split("####")[-1] if "####" in text else text[-200:])
    try:
        ok = got is not None and abs(float(got) - float(gold)) < 1e-6
    except ValueError:
        ok = False
    t = a.get("timings", {})
    toks += t.get("predicted_n", 0)
    ms += t.get("predicted_ms", 0.0)
    dn += t.get("draft_n", 0)
    da += t.get("draft_n_accepted", 0)
    items.append({"task": "gsm8k-think", "id": i, "gold": gold, "got": got, "correct": ok, "tokens": a["usage"]["completion_tokens"],
                  "finish": a["choices"][0]["finish_reason"], "reasoning_chars": len(a["choices"][0]["message"].get("reasoning_content") or "")})
json.dump(items, open(out, "w", encoding="utf-8"), indent=1)
k = sum(x["correct"] for x in items)
print(json.dumps({"gsm8k_think": f"{k}/{len(items)}", "tokens": sum(x["tokens"] for x in items),
                  "decode_tok_s": round(1e3 * toks / ms, 1) if ms else None, "length_cut": sum(x["finish"] == "length" for x in items),
                  "drafts": f"{da}/{dn}" if dn else None}))
