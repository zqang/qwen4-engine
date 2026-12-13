"""Tool-call gate (PLAN.md 3.9; with MTP on vs off, 3.8): sampled tool-call turns at temperature 1.0 against a running
server, each with its own fixed seed. Two runs of one sampler (q4e with MTP on and off) must give the same file byte
for byte; against llama-server the valid-call rates go to tools/paired.py's test.
usage: python -I -X utf8 tools/toolcall_gate.py BASE_URL OUT.json [--seeds K]   (K x 50 turns, default 4)
       python -I -X utf8 tools/toolcall_gate.py --cmp REF.json NEW.json   (pass: one-sided two-proportion p > 0.2 and
       NEW's valid rate >= REF's - 2 points)
A turn is valid when it has at least one tool call and every call names a tool and has a JSON object of arguments
with every required parameter, no unknown one, and each of its schema type. Prints one JSON summary line.
"""
import json
import math
import sys
import urllib.request


def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()}, "required": req}}}


TOOLS = [
    fn("get_weather", "Weather forecast for a city.", {"city": ("string", "City name"), "days": ("integer", "Days ahead, 1-7")}, ["city"]),
    fn("search_flights", "Search one-way flights.", {"origin": ("string", "IATA code or city"), "destination": ("string", "IATA code or city"),
                                                     "date": ("string", "YYYY-MM-DD"), "max_price": ("number", "Highest price in USD")},
       ["origin", "destination", "date"]),
    fn("set_reminder", "Set a reminder.", {"text": ("string", "What to remind"), "minutes": ("integer", "Minutes from now")}, ["text", "minutes"]),
    fn("calculate", "Evaluate an arithmetic expression.", {"expression": ("string", "The expression")}, ["expression"]),
    fn("convert_currency", "Convert money between currencies.", {"amount": ("number", "Amount"), "from_currency": ("string", "ISO code"),
                                                                 "to_currency": ("string", "ISO code")}, ["amount", "from_currency", "to_currency"]),
]
PROMPTS = [
    "What's the weather in Paris?", "Will it rain in Tokyo over the next 3 days?", "Forecast for Singapore for the week, please.",
    "Is it cold in Oslo right now?", "Weather in Lima and in Cairo?", "How hot will Dubai be in two days?",
    "Should I bring an umbrella in London tomorrow?", "Check the weather in Reykjavik for 5 days.",
    "Find me a flight from SFO to JFK on 2027-03-14.", "Flights from Berlin to Rome on 2027-01-20 under $150.",
    "I need to fly Singapore to Sydney on 2027-02-02.", "Any flights LHR to CDG on 2027-05-01 below 90 dollars?",
    "Search flights from Toronto to Vancouver, 2027-04-11.", "Book-search: Madrid to Lisbon on 2027-06-30, max 70 USD.",
    "Remind me to call mom in 20 minutes.", "Set a reminder to stretch in 45 minutes.", "In 5 minutes remind me the oven is on.",
    "Remind me about the standup in 90 minutes.", "Set two reminders: water plants in 10 minutes and take pills in 60 minutes.",
    "What is 1234 * 5678?", "Calculate (17.5 + 3.25) / 4.", "What's 2 to the power of 20 minus 1?", "Compute 15% of 2,480.",
    "How much is 999999 divided by 37?", "Work out sqrt(2) * 100.", "Convert 250 USD to EUR.", "How many yen is 80 euros?",
    "Change 1,000 SGD into MYR.", "What are 42.5 GBP in USD?", "Convert 3000 INR to JPY and 50 CHF to USD.",
    "I'm flying from Paris to Tokyo on 2027-03-01; what's the weather in Tokyo for 4 days?",
    "Weather in Bangkok, then convert 100 USD to THB.", "Find flights NYC to Miami 2027-02-14 and remind me to pack in 30 minutes.",
    "What is 87 * 43, and set a reminder for the result review in 15 minutes.", "Tell me Seoul's weather for 2 days.",
    "Flights from Dublin to Edinburgh on 2027-07-07?", "Remind me in 120 minutes to leave for the airport.",
    "Calculate 3.14159 * 7 * 7.", "Convert 12.99 AUD to NZD.", "Weather for Nairobi, 6 days.", "What's the forecast in Chicago?",
    "Cheapest flight Boston to Denver on 2027-08-19, up to 220 USD.", "Remind me to submit the report in 25 minutes.",
    "What's 65536 / 256 + 12?", "How many Swiss francs for 500 euros?", "Weather in Cape Town and Buenos Aires for 3 days each.",
    "Set a reminder: 'meeting with Sam' in 50 minutes.", "Flights from Hanoi to Bangkok on 2027-09-09.",
    "Compute (2^10 + 3^5) * 2.", "Convert 7,500 KRW to USD.",
]
TYPES = {"string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,), "array": (list,), "object": (dict,)}
SCHEMA = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}


def valid_call(name, args):
    if name not in SCHEMA:
        return False
    try:
        a = json.loads(args) if isinstance(args, str) else args
    except ValueError:
        return False
    sc = SCHEMA[name]
    if not isinstance(a, dict) or any(k not in a for k in sc["required"]):
        return False
    for k, v in a.items():
        t = sc["properties"].get(k, {}).get("type")
        if t is None or isinstance(v, bool) != (t == "boolean") or not isinstance(v, TYPES[t]):
            return False
    return True


def cmp(ref, new):
    a, b = (json.load(open(f, encoding="utf-8")) for f in (ref, new))
    ka, kb = sum(x["valid"] for x in a), sum(x["valid"] for x in b)
    pa, pb, pp = ka / len(a), kb / len(b), (ka + kb) / (len(a) + len(b))
    se = math.sqrt(pp * (1 - pp) * (1 / len(a) + 1 / len(b))) or 1e-9
    p = 0.5 * math.erfc((pa - pb) / se / math.sqrt(2))  # H1: NEW's rate below REF's
    ok = p > 0.2 and pb >= pa - 0.02
    print(json.dumps({"ref": [ka, len(a)], "new": [kb, len(b)], "p_one_sided": round(p, 4), "pass": ok}))


def main():
    if sys.argv[1] == "--cmp":
        return cmp(sys.argv[2], sys.argv[3])
    base, out = sys.argv[1], sys.argv[2]
    seeds = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 4
    res = []
    for s in range(seeds):
        for i, p in enumerate(PROMPTS):
            body = {"messages": [{"role": "user", "content": p}], "tools": TOOLS, "temperature": 1.0, "seed": 1000 * s + i,
                    "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False}}
            req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            r = json.load(urllib.request.urlopen(req, timeout=600))
            m = r["choices"][0]
            calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m["message"].get("tool_calls") or []]
            res.append({"prompt": i, "seed": 1000 * s + i, "finish": m["finish_reason"], "content": m["message"].get("content"),
                        "calls": calls, "valid": bool(calls) and all(valid_call(n, a) for n, a in calls),
                        "tokens": r["usage"]["completion_tokens"]})
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=0)
    nv = sum(x["valid"] for x in res)
    print(json.dumps({"turns": len(res), "with_calls": sum(bool(x["calls"]) for x in res), "valid": nv,
                      "valid_rate": round(nv / len(res), 4), "tokens": sum(x["tokens"] for x in res)}))


if __name__ == "__main__":
    main()
