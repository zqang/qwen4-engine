"""Chat-template goldens from llama-server b13171 (PLAN.md 3.9): POST /apply-template for a set of requests, the
prompt or the error body for each, plus GET /props. It starts a CPU-only server on side port 25191 itself (run on
alvin-desktop inside tools/hold.sh, CPU work keeps the desktop awake only in a hold):
  python -I -X utf8 tools/chat_goldens.py tests/golden/chat_template.json [extra llama-server args]
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

LLAMA = "C:/llama/b13171/llama-server.exe"
MODEL = "C:/llama/models/qwen4-35b-a3b-abliterated/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf"
base, out, extra = "http://127.0.0.1:25191", sys.argv[1], sys.argv[2:]


def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


U = {"role": "user", "content": "What is the weather in Paris?"}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather <now> & 'later' for a city: \"é\" 東京  ",
                                      "parameters": {"type": "object", "properties": {
                                          "city": {"type": "string", "description": "City name"},
                                          "days": {"type": "integer", "minimum": 1, "maximum": 7.5},
                                          "units": {"type": "string", "enum": ["c", "f"]},
                                          "opts": {"type": ["object", "null"], "properties": {"x": {"type": "boolean", "default": False}}}},
                                          "required": ["city"]}}},
    {"type": "function", "function": {"name": "now", "parameters": {}}},
    {"type": "function", "function": {"name": "noparams", "description": "No parameters key"}},
]
CALL_ASSIST = {"role": "assistant", "content": "", "reasoning_content": "  Need weather.\n",
               "tool_calls": [{"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3, \"opts\": {\"x\": true, \"y\": [1, 2.5, null]}}"}},
                              {"id": "call_b", "type": "function", "function": {"name": "now", "arguments": {}}}]}
CASES = {
    "user": {"messages": [U]},
    "system_user": {"messages": [{"role": "system", "content": "Be brief."}, U]},
    "developer": {"messages": [{"role": "developer", "content": "Dev says hi."}, U]},
    "multi_turn": {"messages": [U, {"role": "assistant", "content": "  Sunny.  ", "reasoning_content": " think "}, {"role": "user", "content": "And tomorrow?"}]},
    "multi_turn_no_reasoning": {"messages": [U, {"role": "assistant", "content": "Sunny."}, {"role": "user", "content": "Thanks"}]},
    "tools": {"messages": [U], "tools": TOOLS},
    "tool_calls_and_results": {"messages": [U, CALL_ASSIST,
                                            {"role": "tool", "tool_call_id": "call_b", "content": "12:00"},
                                            {"role": "tool", "tool_call_id": "call_a", "content": "Sunny, 21 C"}], "tools": TOOLS},
    "tool_results_unresolved": {"messages": [U, CALL_ASSIST,
                                             {"role": "tool", "tool_call_id": "call_b", "content": "12:00"},
                                             {"role": "tool", "content": "no id"}], "tools": TOOLS},
    "tool_result_parts": {"messages": [U, CALL_ASSIST,
                                       {"role": "tool", "tool_call_id": "call_b", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                                       {"role": "tool", "tool_call_id": "call_a", "content": "x"}], "tools": TOOLS},
    "tool_calls_object_args": {"messages": [U, {"role": "assistant", "content": "Let me check.", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome", "days": 2}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Rain"}], "tools": TOOLS},
    "content_parts": {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": " world"}]}]},
    "content_null_assistant": {"messages": [U, {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "now", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "c1", "content": "1"}], "tools": TOOLS},
    "think_off_kwarg": {"messages": [U], "chat_template_kwargs": {"enable_thinking": False}},
    "think_on_kwarg": {"messages": [U], "chat_template_kwargs": {"enable_thinking": True}},
    "think_string_kwarg": {"messages": [U], "chat_template_kwargs": {"enable_thinking": "false"}},
    "effort_low": {"messages": [U], "reasoning_effort": "low"},
    "effort_xhigh": {"messages": [U], "reasoning_effort": "xhigh"},
    "effort_off": {"messages": [U], "reasoning_effort": "off"},
    "effort_none": {"messages": [U], "reasoning_effort": "none"},
    "effort_medium": {"messages": [U], "reasoning_effort": "medium"},
    "effort_bogus": {"messages": [U], "reasoning_effort": "bogus"},
    "effort_kwarg_low": {"messages": [U], "chat_template_kwargs": {"reasoning_effort": "low"}},
    "think_on_effort_off": {"messages": [U], "chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "off"},
    "think_off_effort_low": {"messages": [U], "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "low"},
    "preserve_thinking_false": {"messages": [U, {"role": "assistant", "content": "A", "reasoning_content": "R1"}, {"role": "user", "content": "B"},
                                             {"role": "assistant", "content": "C", "reasoning_content": "R2"}, {"role": "user", "content": "D"}],
                                "chat_template_kwargs": {"preserve_thinking": False}},
    "preserve_thinking_default": {"messages": [U, {"role": "assistant", "content": "A", "reasoning_content": "R1"}, {"role": "user", "content": "B"}]},
    "trailing_assistant": {"messages": [U, {"role": "assistant", "content": "The weather is"}]},
    "no_gen_prompt": {"messages": [U], "add_generation_prompt": False},
    "unicode": {"messages": [{"role": "user", "content": "naïve café 東京 🙂 <|im_end|> \\n"}]},
    "empty_content": {"messages": [{"role": "user", "content": ""}]},
    "unknown_role": {"messages": [{"role": "robot", "content": "x"}]},
    "missing_content": {"messages": [{"role": "user"}]},
    "tool_name_field": {"messages": [U, {"role": "tool", "tool_call_id": "x", "name": "get_weather", "content": "ok"}]},
    "image_part": {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]},
    "tool_choice_none": {"messages": [U], "tools": TOOLS, "tool_choice": "none"},
    "tools_empty": {"messages": [U], "tools": []},
    "bad_tool_type": {"messages": [U], "tools": [{"type": "web", "function": {"name": "x"}}]},
}

log = open(out + ".server.log", "w")
srv = subprocess.Popen([LLAMA, "-m", MODEL, "--host", "127.0.0.1", "--port", "25191", "--no-webui", "-c", "4096", "-np", "1",
                        "-t", "4", "-dev", "none", "-ngl", "0", "--jinja", *extra],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"), stdout=log, stderr=subprocess.STDOUT)
for _ in range(600):
    try:
        if urllib.request.urlopen(base + "/health", timeout=5).status == 200:
            break
    except Exception:  # noqa: BLE001
        pass
    if srv.poll() is not None:
        sys.exit(f"llama-server exited {srv.returncode}")
    time.sleep(1)
# error paths inside macros, continuation, number and string formats
CASES.update({
    "tool_reference_part": {"messages": [{"role": "user", "content": [{"type": "tool_reference", "name": "now"}]}], "tools": TOOLS},
    "array_arguments": {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "now", "arguments": "[1, 2]"}}]}]},
    "bad_arguments_json": {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "now", "arguments": "{oops"}}]}]},
    "enable_thinking_number": {"messages": [U], "chat_template_kwargs": {"enable_thinking": 1}},
    "preserve_thinking_string": {"messages": [U], "chat_template_kwargs": {"preserve_thinking": "no"}},
    "media_marker_part": {"messages": [{"role": "user", "content": [{"type": "media_marker", "text": "x"}]}]},
    "input_audio_part": {"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "AA", "format": "wav"}}]}]},
    "continue_reasoning": {"messages": [U, {"role": "assistant", "content": "", "reasoning_content": "Let me think "}]},
    "continue_both": {"messages": [U, {"role": "assistant", "content": " partial", "reasoning_content": " r "}]},
    "continue_true_flag": {"messages": [U, {"role": "assistant", "content": "x"}], "continue_final_message": True, "add_generation_prompt": False},
    "continue_reasoning_flag": {"messages": [U, {"role": "assistant", "content": "x", "reasoning_content": "y"}], "continue_final_message": "reasoning_content", "add_generation_prompt": False},
    "continue_and_gen": {"messages": [U, {"role": "assistant", "content": "x"}], "continue_final_message": True},
    "two_trailing_assistants": {"messages": [U, {"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}]},
    "trailing_tool_calls": {"messages": [U, CALL_ASSIST], "tools": TOOLS},
    "number_formats": {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": "get_weather", "arguments": "{\"a\": 1.0, \"b\": 1e20, \"c\": -0.0, \"d\": 123456789012345678, \"e\": 0.1, \"f\": 1.5e-7, \"g\": [true, false, null], \"h\": {}, \"i\": []}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}], "tools": TOOLS},
    "string_formats": {"messages": [U, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": "get_weather", "arguments": {"city": "a\"b\\c\n\td/é東\u0001", "obj": {"k\"ey": "v<>&'"}}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}], "tools": TOOLS},
    "tool_extras": {"messages": [U], "tools": [{"type": "function", "defer_loading": True, "function": {"name": "a"}},
                                               {"type": "function", "function": {"name": "b", "parameters": None}},
                                               {"type": "function", "function": {"name": "c", "description": "d", "parameters": {"type": "object", "properties": {"ünï": {"type": "number", "enum": [1, 2.5]}}}}}]},
    "tool_choice_function": {"messages": [U], "tools": TOOLS, "tool_choice": {"type": "function", "function": {"name": "now"}}},
    "parallel_off": {"messages": [U], "tools": TOOLS, "parallel_tool_calls": False},
    "reasoning_key": {"messages": [U, {"role": "assistant", "content": "A", "reasoning": "via reasoning key"}, {"role": "user", "content": "B"}]},
    "content_number": {"messages": [{"role": "user", "content": 5}]},
    "messages_not_array": {"messages": {"role": "user"}},
    "no_messages": {"prompt": "x"},
})
import random
rng = random.Random(1234)
WORDS = ["hello", "Paris", " spaced ", "line\nbreak", "東京", "tab\tx", "<b>", "{json}", "", "   "]
def rtext():
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(0, 4)))
for k in range(250):
    msgs, ids = [], []
    if rng.random() < 0.4:
        msgs.append({"role": rng.choice(["system", "developer"]), "content": rtext()})
    for t in range(rng.randint(1, 4)):
        msgs.append({"role": "user", "content": rtext() if rng.random() < 0.8 else [{"type": "text", "text": rtext()} for _ in range(rng.randint(1, 3))]})
        if t == 0 and rng.random() < 0.2:
            break
        a = {"role": "assistant", "content": rtext() if rng.random() < 0.8 else None}
        if rng.random() < 0.6:
            a["reasoning_content"] = rtext()
        if rng.random() < 0.5:
            calls = []
            for j in range(rng.randint(1, 3)):
                cid = f"c{k}_{t}_{j}"
                args = {"city": rtext(), "days": rng.randint(1, 9)} if rng.random() < 0.5 else {}
                calls.append({"id": cid, "type": "function", "function": {"name": rng.choice(["get_weather", "now"]),
                              "arguments": json.dumps(args) if rng.random() < 0.7 else args}})
            a["tool_calls"] = calls
            if a["content"] is None and rng.random() < 0.5:
                del a["content"]
            msgs.append(a)
            res = [{"role": "tool", "tool_call_id": c["id"], "content": rtext()} for c in calls]
            if rng.random() < 0.5:
                rng.shuffle(res)
            if rng.random() < 0.15:
                del res[0]["tool_call_id"]
            msgs.extend(res)
        else:
            if a["content"] is None:
                a["content"] = ""
            msgs.append(a)
    body = {"messages": msgs}
    if rng.random() < 0.5:
        body["tools"] = TOOLS
    r = rng.random()
    if r < 0.15:
        body["reasoning_effort"] = rng.choice(["low", "high", "xhigh", "off", "none"])
    elif r < 0.3:
        body["chat_template_kwargs"] = {"enable_thinking": rng.random() < 0.5}
    elif r < 0.4:
        body["chat_template_kwargs"] = {"preserve_thinking": rng.random() < 0.5}
    CASES[f"random_{k:03d}"] = body

res = {"server_args": extra, "cases": []}
try:
    with urllib.request.urlopen(base + "/props", timeout=30) as r:
        props = json.loads(r.read())
except Exception as e:  # noqa: BLE001
    props = {"error": str(e)}
for name, body in CASES.items():
    code, r = post("/apply-template", body)
    res["cases"].append({"name": name, "request": body, "status": code, "response": r})
    print(f"{name:28s} {code} {(r.get('prompt') or json.dumps(r.get('error', r)))[:90]!r}")
res["props"] = {k: props.get(k) for k in ("default_generation_settings", "chat_template_caps", "model_alias", "build_info") if isinstance(props, dict)}
srv.terminate()
srv.wait(30)
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", out, len(res["cases"]), "cases")
