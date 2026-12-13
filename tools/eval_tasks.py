"""Task accuracy for an OpenAI-compatible server: 100 GSM8K and 200 MMLU test questions, greedy, thinking off.

usage: python -I eval_tasks.py BASE_URL DATA_DIR OUT.json
Prints accuracy per task and writes every item (prompt id, answer given, correct) to OUT.json, so two models can be
compared item by item.
"""
import json
import re
import sys
import urllib.request

BASE, DATA, OUT = sys.argv[1].rstrip("/"), sys.argv[2].rstrip("/"), sys.argv[3]


def ask(prompt, max_tokens):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["choices"][0]["message"]["content"] or ""


def num(s):
    s = s.replace(",", "").replace("$", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return m[-1] if m else None


def same(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


items = []
ONLY_MMLU = len(sys.argv) > 4 and sys.argv[4] == "mmlu"
gsm = [] if ONLY_MMLU else json.load(open(f"{DATA}/gsm8k-100.json"))
ok = 0
for i, r in enumerate(gsm):
    gold = num(r["answer"].split("####")[-1])
    text = ask(r["question"] + "\n\nSolve it step by step. On the last line write only: #### <number>", 768)
    tail = text.split("####")[-1] if "####" in text else text[-200:]
    got = num(tail)
    c = same(got, gold)
    ok += c
    items.append({"task": "gsm8k", "id": i, "gold": gold, "got": got, "correct": c})
if gsm:
    print(f"GSM8K {ok}/{len(gsm)} = {100 * ok / len(gsm):.1f}%", flush=True)

mm = json.load(open(f"{DATA}/mmlu-200.json"))
ok = 0
for i, r in enumerate(mm):
    opts = "\n".join(f"{'ABCD'[k]}. {c}" for k, c in enumerate(r["choices"]))
    text = ask(f"{r['question']}\n\n{opts}\n\nKeep any working short. End with a last line of the form: Answer: <letter>", 1024)
    t = text.strip()
    fin = re.findall(r"answer(?: is)?\s*[:\-]?\s*\**\(?([ABCD])\b", t, re.I)
    m = None if fin else (re.search(r"^\W*([ABCD])\W*$", t) or re.search(r"^\W*([ABCD])\b", t))
    got = fin[-1].upper() if fin else (m.group(1).upper() if m else None)
    gold = "ABCD"[r["answer"]]
    c = got == gold
    ok += c
    items.append({"task": "mmlu", "id": i, "subject": r["subject"], "gold": gold, "got": got, "correct": c, "text": text[-200:]})
nol = sum(x["got"] is None for x in items if x["task"] == "mmlu")
print(f"MMLU {ok}/{len(mm)} = {100 * ok / len(mm):.1f}%  (no letter found: {nol})", flush=True)
json.dump(items, open(OUT, "w"), indent=1)
