// Chat front end. See chat.h.
#include "chat.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <functional>

using ojson = nlohmann::ordered_json;

namespace {

bool starts(const std::string& s, size_t pos, const char* lit) { return s.compare(pos, strlen(lit), lit) == 0; }

size_t skip_space(const std::string& s, size_t pos) {
    while (pos < s.size() && isspace((unsigned char)s[pos])) pos++;
    return pos;
}

// Earliest position >= pos where one of `alts` starts; `which` gets its index. npos if none.
size_t find_first(const std::string& s, size_t pos, std::initializer_list<const char*> alts, int* which) {
    for (size_t i = pos; i < s.size(); i++) {
        int k = 0;
        for (const char* a : alts) {
            if (starts(s, i, a)) { *which = k; return i; }
            k++;
        }
    }
    return std::string::npos;
}

// Length of the longest proper suffix of s that is a prefix of one of `alts` (text held back while streaming).
size_t held_back(const std::string& s, std::initializer_list<const char*> alts) {
    size_t best = 0;
    for (const char* a : alts) {
        const size_t n = strlen(a);
        for (size_t k = std::min(n - 1, s.size()); k > best; k--)
            if (s.compare(s.size() - k, k, a, k) == 0) { best = k; break; }
    }
    return best;
}

// JSON types a parameter schema allows ("string", "number", ...). Empty set = any.
std::vector<std::string> value_types(const ojson& schema) {
    std::vector<std::string> t;
    auto add = [&](const std::string& s) {
        if (std::find(t.begin(), t.end(), s) == t.end()) t.push_back(s);
    };
    std::function<void(const ojson&)> walk = [&](const ojson& sc) {
        if (!sc.is_object()) return;
        if (sc.contains("type")) {
            const auto& ty = sc["type"];
            if (ty.is_string()) add(ty.get<std::string>());
            else if (ty.is_array())
                for (const auto& x : ty)
                    if (x.is_string()) add(x.get<std::string>());
        }
        for (const char* k : {"anyOf", "oneOf"})
            if (sc.contains(k) && sc[k].is_array())
                for (const auto& x : sc[k]) walk(x);
        auto json_type = [&](const ojson& v) {
            add(v.is_string() ? "string" : v.is_boolean() ? "boolean" : v.is_null() ? "null" : v.is_number_integer() ? "integer"
                : v.is_number() ? "number" : v.is_array() ? "array" : "object");
        };
        if (sc.contains("enum") && sc["enum"].is_array())
            for (const auto& v : sc["enum"]) json_type(v);
        if (sc.contains("const")) json_type(sc["const"]);
    };
    walk(schema);
    return t;
}

bool json_type_ok(const ojson& v, const std::vector<std::string>& types) {
    auto has = [&](const char* s) { return std::find(types.begin(), types.end(), s) != types.end(); };
    if (v.is_object()) return has("object");
    if (v.is_array()) return has("array");
    if (v.is_boolean()) return has("boolean");
    if (v.is_null()) return has("null");
    if (v.is_number()) return has("number") || has("integer");
    return false;  // a JSON string is the raw-string alternative's job
}

const char* kArgClose = "\n</parameter>\n";

// One <parameter=...> value at pos (just after '>'). Returns the end (after the close tag) or npos.
size_t parse_arg_value(const std::string& s, size_t pos, const ojson& schema, std::string& out) {
    const auto types = value_types(schema);
    const bool any = types.empty();
    const bool has_string = any || std::find(types.begin(), types.end(), "string") != types.end();
    const bool only_string = !any && types.size() == 1 && has_string;
    if (!only_string && starts(s, pos, "\n")) {  // JSON value: "\n" + JSON + close; tried first when strings are allowed too
        for (size_t c = s.find(kArgClose, pos + 1); c != std::string::npos; c = s.find(kArgClose, c + 1)) {
            ojson v = ojson::parse(s.begin() + pos + 1, s.begin() + c, nullptr, false);
            if (v.is_discarded()) continue;
            if (has_string && !any && !json_type_ok(v, types)) break;
            if (any && v.is_string()) break;
            out = s.substr(pos + 1, c - pos - 1);
            return c + strlen(kArgClose);
        }
        if (!has_string) return std::string::npos;
    }
    if (!has_string) return std::string::npos;
    size_t p = pos;
    if (!starts(s, p, kArgClose) && starts(s, p, "\n")) p++;  // the model may write an empty string as one "\n"
    const size_t c = s.find(kArgClose, p);
    if (c == std::string::npos) return std::string::npos;
    out = ojson(s.substr(p, c - p)).dump();
    return c + strlen(kArgClose);
}

// "<tool_call>\n<function=NAME>\n<parameter=P>...</function>\n</tool_call>" + space at pos. Returns the end or npos.
size_t parse_tool_call(const std::string& s, size_t pos, const ojson& tools, ToolCall& tc) {
    if (!starts(s, pos, "<tool_call>\n<function=")) return std::string::npos;
    pos += strlen("<tool_call>\n<function=");
    const ojson* fn = nullptr;
    for (const auto& t : tools) {  // ordered choice over the request's tools, as the PEG choice
        if (!t.contains("function")) continue;
        const std::string name = t["function"].value("name", "");
        if (!name.empty() && starts(s, pos, (name + ">\n").c_str())) { fn = &t["function"]; tc.name = name; break; }
    }
    if (!fn) return std::string::npos;
    pos += tc.name.size() + 2;
    const ojson props = fn->contains("parameters") && (*fn)["parameters"].contains("properties") ? (*fn)["parameters"]["properties"] : ojson::object();
    std::string args = "{";
    while (starts(s, pos, "<parameter=")) {
        pos += strlen("<parameter=");
        const size_t gt = s.find('>', pos);
        if (gt == std::string::npos) return std::string::npos;
        const std::string pname = s.substr(pos, gt - pos);
        if (!props.contains(pname)) return std::string::npos;
        std::string val;
        pos = parse_arg_value(s, gt + 1, props[pname], val);
        if (pos == std::string::npos) return std::string::npos;
        if (args.size() > 1) args += ",";
        args += ojson(pname).dump() + ":" + val;
    }
    if (!starts(s, pos, "</function>\n</tool_call>")) return std::string::npos;
    tc.arguments = args + "}";
    return skip_space(s, pos + strlen("</function>\n</tool_call>"));
}

}  // namespace

ChatMsg parse_output(const std::string& text, bool think_open, const ojson& tools, bool partial) {
    ChatMsg m;
    size_t pos = 0;
    if (think_open) {
        pos = skip_space(text, 0);
        int which = -1;
        const size_t e = find_first(text, pos, {"\n</think>", "</think>", "<tool_call>"}, &which);
        if (e == std::string::npos) {
            // ponytail: unterminated reasoning (length stop) goes to reasoning; llama-server's choice is golden-checked in F
            m.reasoning = text.substr(pos);
            if (partial) m.reasoning.resize(m.reasoning.size() - held_back(m.reasoning, {"\n</think>", "</think>", "<tool_call>"}));
            return m;
        }
        m.reasoning = text.substr(pos, e - pos);
        pos = which == 0 ? e + 9 : which == 1 ? e + 8 : e;
    }
    pos = skip_space(text, pos);
    const bool use_tools = tools.is_array() && !tools.empty();
    if (!use_tools) {
        m.content = text.substr(pos);
        return m;
    }
    int which = -1;
    const size_t e = find_first(text, pos, {"\n\n<tool_call>", "\n<tool_call>", "<tool_call>"}, &which);
    if (e == std::string::npos) {
        m.content = text.substr(pos);
        if (partial) m.content.resize(m.content.size() - held_back(m.content, {"\n\n<tool_call>", "\n<tool_call>", "<tool_call>"}));
        return m;
    }
    m.content = text.substr(pos, e - pos);
    pos = skip_space(text, e);
    while (pos < text.size()) {
        ToolCall tc;
        const size_t end = parse_tool_call(text, pos, tools, tc);
        if (end == std::string::npos) {
            if (!partial) { m.ok = false; m.content += text.substr(e); m.tool_calls.clear(); }
            break;  // streaming: an unfinished call is not emitted yet
        }
        m.tool_calls.push_back(tc);
        pos = end;
    }
    return m;
}

// ---------------------------------------------------------------------------------------------------------------------
// Chat template: a hand port of the Qwen4 GGUF template (SHA-256 50383841…, checked at load), with llama-server
// b13171's request mapping in front of it (server-common.cpp oaicompat_chat_params_parse, common/chat.cpp).

namespace {

// tojson as llama.cpp's jinja engine prints it (Python json.dumps style; golden-checked).
void tojson(const ojson& v, std::string& o) {
    switch (v.type()) {
    case ojson::value_t::object: {
        o += '{';
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) o += ", ";
            first = false;
            o += ojson(it.key()).dump(-1, ' ', false, ojson::error_handler_t::replace);
            o += ": ";
            tojson(it.value(), o);
        }
        o += '}';
        break;
    }
    case ojson::value_t::array: {
        o += '[';
        for (size_t i = 0; i < v.size(); i++) {
            if (i) o += ", ";
            tojson(v[i], o);
        }
        o += ']';
        break;
    }
    default: o += v.dump(-1, ' ', false, ojson::error_handler_t::replace);
    }
}
std::string tojson(const ojson& v) { std::string o; tojson(v, o); return o; }

std::string trim_ws(const std::string& s) {  // jinja | trim
    const char* ws = " \t\n\r\f\v";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return "";
    return s.substr(a, s.find_last_not_of(ws) - a + 1);
}

// llama.cpp's jinja error text for each raise_exception() in the template: the call's line and column and 40 bytes of
// source on each side (newlines as ↵), then the message. Generated from the template (SHA-256 50383841…).
const std::pair<int, const char*> kRaiseAt[] = {
    {31, "\n------------\nWhile executing CallExpression at line 31, column 36 in source:\n... -%}↵                {{- raise_exception('Unexpected content part type ' ~ item....\n                                           ^\nError: Jinja Exception: "},
    {59, "\n------------\nWhile executing CallExpression at line 59, column 32 in source:\n...ping -%}↵            {{- raise_exception('Unexpected tool spec ' ~ tool ~ '. Exp...\n                                           ^\nError: Jinja Exception: "},
    {89, "\n------------\nWhile executing CallExpression at line 89, column 32 in source:\n...'')  -%}↵            {{- raise_exception('Unexpected argument types. Expected di...\n                                           ^\nError: Jinja Exception: "},
    {96, "\n------------\nWhile executing CallExpression at line 96, column 24 in source:\n... not boolean -%}↵    {{- raise_exception('Unexpected enable_thinking ' ~ enable_...\n                                           ^\nError: Jinja Exception: "},
    {100, "\n------------\nWhile executing CallExpression at line 100, column 24 in source:\n...low', 'off') -%}↵    {{- raise_exception('Unexpected reasoning effort ' ~ reason...\n                                           ^\nError: Jinja Exception: "},
    {106, "\n------------\nWhile executing CallExpression at line 106, column 28 in source:\n...== 'off' -%}↵        {{- raise_exception('Conflicting thinking settings: enable_...\n                                           ^\nError: Jinja Exception: "},
    {111, "\n------------\nWhile executing CallExpression at line 111, column 28 in source:\n...!= 'off' -%}↵        {{- raise_exception('Conflicting thinking settings: enable_...\n                                           ^\nError: Jinja Exception: "},
    {117, "\n------------\nWhile executing CallExpression at line 117, column 24 in source:\n... not boolean -%}↵    {{- raise_exception('Unexpected preserve_thinking ' ~ prese...\n                                           ^\nError: Jinja Exception: "},
    {211, "\n------------\nWhile executing CallExpression at line 211, column 28 in source:\n...{%- else -%}↵        {{- raise_exception('Unexpected message role ' ~ message.ge...\n                                           ^\nError: Jinja Exception: "},
};

[[noreturn]] void raise(int line, const std::string& m) {
    for (const auto& r : kRaiseAt)
        if (r.first == line) throw TemplateError(r.second + m);
    throw TemplateError(m);
}

std::string render_content(const ojson& c) {
    if (c.is_string()) return c.get<std::string>();
    std::string o;
    if (c.is_array()) {
        for (const auto& it : c) {
            if (it.is_string()) { o += it.get<std::string>(); continue; }
            const std::string ty = it.is_object() && it.contains("type") && it["type"].is_string() ? it["type"].get<std::string>() : "";
            if (ty == "text") {
                if (it.contains("text") && it["text"].is_string()) o += it["text"].get<std::string>();  // | default('', true)
            } else if (ty == "image" || ty == "image_url") o += "<|vision_start|><|image_pad|><|vision_end|>";
            else if (ty == "video" || ty == "video_url") o += "<|vision_start|><|video_pad|><|vision_end|>";
            else if (ty == "audio" || ty == "audio_url") o += "<|audio_start|><|audio_pad|><|audio_end|>";
            else raise(31, "Unexpected content part type " + ty + ". Supported types are text, image, image_url, video, video_url, audio and audio_url.");
        }
    } else if (!c.is_null()) o = tojson(c);
    return o;
}

std::string render_tool_calls(const ojson& calls) {
    std::string o;
    for (const auto& tc : calls) {
        const ojson& f = tc.contains("function") && tc["function"].is_object() ? tc["function"] : tc;
        const ojson name = f.value("name", ojson(""));
        const ojson args = f.contains("arguments") ? f["arguments"] : ojson();
        o += "<tool_call>\n<function=" + (name.is_string() ? name.get<std::string>() : tojson(name)) + ">\n";
        if (args.is_object()) {
            for (auto it = args.begin(); it != args.end(); ++it) {
                o += "<parameter=" + it.key() + ">\n";
                o += it.value().is_string() ? it.value().get<std::string>() : tojson(it.value());
                o += "\n</parameter>\n";
            }
        } else if (!args.is_null() && (!args.is_string() || trim_ws(args.get<std::string>()) != "")) {
            raise(89, "Unexpected argument types. Expected dict.");
        }
        o += "</function>\n</tool_call>";
    }
    return o;
}

}  // namespace

std::string render_template(const ojson& messages, const ojson& tools, const ojson& vars, bool add_generation_prompt) {
    // vars: enable_thinking, reasoning_effort, preserve_thinking (null or absent = unset)
    auto var = [&](const char* k) { return vars.contains(k) ? vars[k] : ojson(); };
    const ojson et = var("enable_thinking"), re = var("reasoning_effort");
    if (!et.is_null() && !et.is_boolean()) raise(96, "Unexpected enable_thinking " + (et.is_string() ? et.get<std::string>() : tojson(et)) + ". Expected true, false or none.");
    std::string effort;
    if (!re.is_null()) {
        effort = re.is_string() ? re.get<std::string>() : tojson(re);
        if (!re.is_string() || (effort != "xhigh" && effort != "high" && effort != "low" && effort != "off"))
            raise(100, "Unexpected reasoning effort " + effort + ". Supported efforts are xhigh, high, low and off.");
    }
    if (et.is_null()) effort = re.is_null() ? "high" : effort;
    else if (et.get<bool>()) {
        if (effort == "off") raise(106, "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.");
        if (re.is_null()) effort = "high";
    } else {
        if (!re.is_null() && effort != "off") raise(111, "Conflicting thinking settings: enable_thinking=false with reasoning_effort=" + effort + ".");
        effort = "off";
    }
    ojson pt = var("preserve_thinking");
    if (!pt.is_null() && !pt.is_boolean()) raise(117, "Unexpected preserve_thinking " + (pt.is_string() ? pt.get<std::string>() : tojson(pt)) + ". Expected true, false or none.");
    const bool preserve = pt.is_null() ? true : pt.get<bool>();

    std::string o = "<|im_start|>system\nReasoning effort is set to " + effort + ".";
    if (tools.is_array() && !tools.empty()) {
        o += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto& t : tools) {
            if (!t.is_object()) raise(59, "Unexpected tool spec " + tojson(t) + ". Expected a function schema dict.");
            if (t.value("type", ojson()) == "function" && t.contains("function")) o += tojson(t);
            else if (t.contains("function")) o += tojson(ojson{{"type", "function"}, {"function", t["function"]}});
            else o += tojson(ojson{{"type", "function"}, {"function", t}});
            o += '\n';
        }
        o += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
             "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    o += "<|im_end|>\n";

    // Text-only tool-result runs are sorted by the position of their tool_call_id in the last assistant's calls, only
    // when every id resolves (the template's stable sort by 'position').
    std::vector<const ojson*> msgs, call_ids_owner;
    std::vector<std::string> call_ids;
    std::vector<std::pair<int, const ojson*>> pending;
    bool unresolved = false;
    auto flush = [&]() {
        if (!unresolved) std::stable_sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (auto& p : pending) msgs.push_back(p.second);
        pending.clear();
        unresolved = false;
    };
    for (const auto& m : messages) {
        const std::string role = m.contains("role") && m["role"].is_string() ? m["role"].get<std::string>() : "";
        if (role != "tool") {
            flush();
            if (role == "assistant") {
                call_ids.clear();
                if (m.contains("tool_calls") && m["tool_calls"].is_array())
                    for (const auto& c : m["tool_calls"])
                        if (c.is_object() && c.contains("id") && !c["id"].is_null())
                            call_ids.push_back(c["id"].is_string() ? c["id"].get<std::string>() : tojson(c["id"]));
            }
            msgs.push_back(&m);
            continue;
        }
        const ojson c = m.contains("content") ? m["content"] : ojson();
        if (c.is_array()) {
            for (const auto& part : c)
                if (!part.is_string() && (!part.is_object() || part.value("type", ojson()) != "text")) unresolved = true;
        } else if (!c.is_null() && !c.is_string()) unresolved = true;
        int pos = -1;
        if (m.contains("tool_call_id") && !m["tool_call_id"].is_null()) {
            const std::string cid = m["tool_call_id"].is_string() ? m["tool_call_id"].get<std::string>() : tojson(m["tool_call_id"]);
            for (size_t i = 0; i < call_ids.size() && pos < 0; i++)
                if (call_ids[i] == cid) pos = (int)i;
        }
        if (pos < 0) unresolved = true;
        pending.push_back({pos, &m});
    }
    flush();

    int last_user = -1;
    if (!preserve)
        for (size_t i = 0; i < msgs.size(); i++)
            if (msgs[i]->value("role", ojson()) == "user") last_user = (int)i;
    for (size_t i = 0; i < msgs.size(); i++) {
        const ojson& m = *msgs[i];
        std::string role = m.contains("role") && m["role"].is_string() ? m["role"].get<std::string>() : "";
        if (role == "developer") role = "system";
        const ojson content = m.contains("content") ? m["content"] : ojson();
        if (role == "system" || role == "user") {
            o += "<|im_start|>" + role + "\n" + render_content(content) + "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning;
            if (!preserve && (int)i < last_user) reasoning = "";
            else if (m.contains("reasoning_content")) reasoning = trim_ws(render_content(m["reasoning_content"]));  // render_reasoning: strings
            else if (m.contains("reasoning")) reasoning = trim_ws(render_content(m["reasoning"]));
            o += "<|im_start|>assistant\n<think>" + reasoning + "</think>" + trim_ws(render_content(content));
            if (m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty()) o += render_tool_calls(m["tool_calls"]);
            o += "<|im_end|>\n";
        } else if (role == "tool") {
            o += "<|im_start|>tool\n" + render_content(content) + "\n<|im_end|>\n";
        } else {
            raise(211, "Unexpected message role " + role + ". Supported roles are system, developer, user, assistant and tool.");
        }
    }
    if (add_generation_prompt) o += effort == "off" ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>";
    return o;
}

// ---------------------------------------------------------------------------------------------------------------------
// Request mapping (server-common.cpp oaicompat_chat_params_parse, common/chat.cpp parse + workarounds, qwen3-coder.cpp).

namespace {
[[noreturn]] void bad(const std::string& m) { throw std::invalid_argument(m); }

// common_chat_msgs_parse_oaicompat + to_json_oaicompat + the workarounds this template gets (developer → system,
// null content → "", string arguments → object). Returns the messages as the template sees them.
ojson normalize_messages(const ojson& messages) {
    if (!messages.is_array()) bad("Expected 'messages' to be an array, got " + messages.dump());
    ojson out = ojson::array();
    for (const auto& m : messages) {
        if (!m.is_object()) bad("Expected 'message' to be an object, got " + m.dump());
        if (!m.contains("role")) bad("Missing 'role' in message: " + m.dump());
        ojson j;
        j["role"] = m["role"].get<std::string>() == "developer" ? "system" : m["role"].get<std::string>();
        const bool has_content = m.contains("content"), has_calls = m.contains("tool_calls");
        ojson content = "";
        if (has_content) {
            const ojson& c = m["content"];
            if (c.is_string()) content = c;
            else if (c.is_array()) {
                ojson parts = ojson::array();
                for (const auto& p : c) {
                    if (!p.contains("type")) bad("Missing content part type: " + p.dump());
                    const ojson& ty = p["type"];
                    if (ty == "text") parts.push_back({{"type", "text"}, {"text", p.at("text").get<std::string>()}});
                    else if (ty == "tool_reference") parts.push_back({{"type", "tool_reference"}, {"name", p.at("name").get<std::string>()}});
                    else bad("Unsupported content part type: " + ty.dump());
                }
                content = parts.empty() ? ojson("") : parts;
            } else if (!c.is_null())
                bad("Invalid 'content' type: expected string or array, got " + c.dump() + " (ref: https://github.com/ggml-org/llama.cpp/issues/8367)");
        }
        if (content.is_string() && content.get<std::string>().empty()) content = "";
        j["content"] = content;
        ojson calls = ojson::array();
        if (has_calls) {
            for (const auto& tc : m["tool_calls"]) {
                if (!tc.contains("type")) bad("Missing tool call type: " + tc.dump());
                if (tc["type"] != "function") bad("Unsupported tool call type: " + tc.dump());
                if (!tc.contains("function")) bad("Missing tool call function: " + tc.dump());
                const ojson& fc = tc["function"];
                if (!fc.contains("name")) bad("Missing tool call name: " + tc.dump());
                const ojson& args = fc.at("arguments");
                ojson obj;
                try {
                    obj = ojson::parse(args.is_string() ? args.get<std::string>() : args.dump());
                } catch (const std::exception& e) {
                    throw std::runtime_error(std::string("Failed to parse tool call arguments as JSON: ") + e.what());
                }
                ojson c = {{"type", "function"}, {"function", {{"name", fc["name"].get<std::string>()}, {"arguments", obj}}}};
                if (tc.contains("id") && !tc["id"].get<std::string>().empty()) c["id"] = tc["id"];
                calls.push_back(c);
            }
        }
        if (!has_content && !has_calls)
            bad("Expected 'content' or 'tool_calls' (ref: https://github.com/ggml-org/llama.cpp/issues/8367 & https://github.com/ggml-org/llama.cpp/issues/12279)");
        if (m.contains("reasoning_content") && !m["reasoning_content"].get<std::string>().empty()) j["reasoning_content"] = m["reasoning_content"];
        if (m.contains("name") && !m["name"].get<std::string>().empty()) j["name"] = m["name"];
        if (m.contains("tool_call_id") && !m["tool_call_id"].get<std::string>().empty()) j["tool_call_id"] = m["tool_call_id"];
        if (!calls.empty()) j["tool_calls"] = calls;
        out.push_back(j);
    }
    return out;
}

ojson normalize_tools(const ojson& tools) {  // common_chat_tools_parse_oaicompat + common_chat_tools_to_json_oaicompat
    ojson out = ojson::array();
    if (tools.is_null()) return out;
    try {
        if (!tools.is_array()) bad("Expected 'tools' to be an array, got " + tools.dump());
        for (const auto& t : tools) {
            if (!t.contains("type")) bad("Missing tool type: " + t.dump());
            if (!t["type"].is_string() || t["type"] != "function") bad("Unsupported tool type: " + t.dump());
            if (!t.contains("function")) bad("Missing tool function: " + t.dump());
            const ojson& f = t["function"];
            const ojson& defer = f.contains("defer_loading") ? f["defer_loading"] : t.value("defer_loading", ojson(false));
            if (!defer.is_boolean()) bad("Expected 'defer_loading' to be a boolean, got " + defer.dump());
            ojson fn = {{"name", f.at("name").get<std::string>()}, {"description", f.value("description", "")},
                        {"parameters", f.value("parameters", ojson::object())}};
            if (defer.get<bool>()) fn["defer_loading"] = true;
            out.push_back({{"type", "function"}, {"function", fn}});
        }
    } catch (const std::exception& e) {
        throw std::runtime_error("Failed to parse tools: " + std::string(e.what()) + "; tools = " + tools.dump(2));
    }
    return out;
}

std::string parts_text(const ojson& c) {  // common_chat_msg::render_content for the continuation prefix
    if (c.is_string()) return c.get<std::string>();
    std::string o;
    if (c.is_array())
        for (const auto& p : c) o += p.value("text", "");
    return o;
}
}  // namespace

ChatRequest map_chat_request(const ojson& body, const ojson& cli_kwargs, bool enable_thinking_default) {
    ChatRequest r;
    if (!body.is_object()) bad("request body must be a JSON object");
    const ojson tools_in = body.value("tools", ojson());
    const ojson tc = body.value("tool_choice", ojson("auto"));
    if (body.contains("stop") && body["stop"].is_string()) r.stop = {body["stop"].get<std::string>()};
    else if (body.contains("stop") && body["stop"].is_array())
        for (const auto& s : body["stop"]) r.stop.push_back(s.get<std::string>());
    for (const char* k : {"json_schema", "grammar", "response_format"})
        if (body.contains(k) && !body[k].is_null() && !(std::string(k) == "response_format" && body[k].value("type", "") == "text"))
            bad(std::string("'") + k + "' is not supported by q4e");
    if (!body.contains("messages")) bad("'messages' is required");
    const ojson& messages = body["messages"];
    if (!messages.is_array()) bad("Expected 'messages' to be an array");
    for (const auto& m : messages) {
        if (!m.is_object()) bad("Expected each message to be an object");  // a 400, not json's type_error (500)
        const std::string role = m.value("role", "");
        if (role != "assistant" && !m.contains("content")) bad("All non-assistant messages must contain 'content'");
        if (role == "assistant" && !m.contains("content") && !m.contains("tool_calls"))
            bad("Assistant message must contain either 'content' or 'tool_calls'!");
        if (!m.contains("content") || m["content"].is_string() || m["content"].is_null()) continue;
        if (!m["content"].is_array()) bad("Expected 'content' to be a string or an array");
        for (const auto& p : m["content"]) {  // oaicompat_content_load_media without an mmproj
            const std::string ty = p.is_object() ? p.value("type", "") : "";
            const char* media = ty == "image_url" ? "image" : ty == "input_audio" ? "audio" : ty == "input_video" || ty == "video_url" ? "video" : nullptr;
            if (media) throw std::runtime_error(std::string(media) + " input is not supported - hint: if this is unexpected, you may need to provide the mmproj");
            if (ty != "text" && ty != "tool_reference") bad("unsupported content[].type");
        }
    }
    r.tools = normalize_tools(tools_in);
    if (tc == "auto") r.tool_choice = ChatRequest::AUTO;
    else if (tc == "none") r.tool_choice = ChatRequest::NONE;
    else if (tc == "required") r.tool_choice = ChatRequest::REQUIRED;
    else if (tc.is_object() && tc.value("type", "") == "function") {
        r.tool_choice = ChatRequest::REQUIRED;
        r.allowed.push_back(tc.at("function").at("name").get<std::string>());
    } else bad("Invalid tool_choice: " + tc.dump());
    r.parallel = body.value("parallel_tool_calls", true);
    bool add_gen = body.value("add_generation_prompt", true);

    // a trailing assistant message is continued (llama-server's prefill_assistant default); checked before the
    // messages are normalized, as llama-server checks it before the template workarounds parse tool arguments
    enum { NONE, AUTO, CONTENT, REASONING } cont = NONE;
    if (body.contains("continue_final_message")) {
        const ojson& v = body["continue_final_message"];
        if (v.is_null() || v == false) cont = NONE;
        else if (v == true) cont = AUTO;
        else if (v == "reasoning_content") cont = REASONING;
        else if (v == "content") cont = CONTENT;
        else bad("Invalid continue_final_message: expected a boolean, \"content\" or \"reasoning_content\"");
    }
    if (cont == NONE && !messages.empty() && messages.back().value("role", "") == "assistant") {
        if (messages.size() >= 2 && messages[messages.size() - 2].value("role", "") == "assistant") bad("Cannot have 2 or more assistant messages at the end of the list.");
        cont = AUTO;
        add_gen = false;
    }
    if (cont != NONE && add_gen) bad("Cannot set both add_generation_prompt and continue_final_message to true.");
    if (cont != NONE && !messages.empty() && messages.back().value("role", "") == "assistant" &&
        messages.back().contains("tool_calls") && messages.back()["tool_calls"].is_array() && !messages.back()["tool_calls"].empty())
        bad("Cannot continue an assistant message that contains tool calls.");

    ojson msgs = normalize_messages(messages);

    // template variables: enable_thinking (bool, server default), then --chat-template-kwargs, then the request's keys
    ojson vars = ojson::object();
    vars["enable_thinking"] = enable_thinking_default;
    ojson kw = cli_kwargs.is_object() ? cli_kwargs : ojson::object();
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object())
        for (auto it = body["chat_template_kwargs"].begin(); it != body["chat_template_kwargs"].end(); ++it) kw[it.key()] = it.value();
    if (kw.contains("enable_thinking")) {
        const ojson& v = kw["enable_thinking"];
        if (v.is_boolean()) vars["enable_thinking"] = v;
        else if (v.is_string()) bad("invalid type for \"enable_thinking\" (expected boolean, got string)");
    }
    if (body.contains("reasoning_effort")) {
        const std::string e = body["reasoning_effort"].is_string() ? body["reasoning_effort"].get<std::string>() : "";
        // the template's levels as common/jinja/caps.cpp computes them: low, high, xhigh; rejected: minimal, medium, max
        if (e == "none" || e == "off") {
            vars["enable_thinking"] = false;
            kw.erase("reasoning_effort");
        } else if (!e.empty()) {
            if (e == "minimal" || e == "medium" || e == "max")
                bad("reasoning_effort \"" + e + "\" is not supported by the chat template, supported levels: low, high, xhigh");
            kw["reasoning_effort"] = e;
        }
    }
    for (auto it = kw.begin(); it != kw.end(); ++it) vars[it.key()] = it.value();

    ojson render_msgs = msgs;
    ojson last;
    if (cont != NONE && !msgs.empty()) {
        last = msgs.back();
        render_msgs.erase(render_msgs.size() - 1);
        if (cont == AUTO)
            cont = last.contains("reasoning_content") && parts_text(last["content"]).empty() ? REASONING : CONTENT;
    }
    r.prompt = render_template(render_msgs, r.tools, vars, add_gen);
    // an empty message (common_chat_msg::empty: no content, parts or reasoning) adds no prefix (golden)
    const bool empty_last = !last.is_null() && last.value("reasoning_content", "").empty() &&
                            (last["content"].is_string() ? last["content"].get<std::string>().empty() : last["content"].empty());
    if (empty_last) cont = NONE;
    if (cont != NONE && !last.is_null()) {
        r.prompt += "<|im_start|>assistant\n<think>" + last.value("reasoning_content", "");
        if (cont == CONTENT) r.prompt += "</think>" + parts_text(last["content"]);
    }
    r.think_open = cont == REASONING || (cont == NONE && add_gen && r.prompt.size() >= 7 && r.prompt.compare(r.prompt.size() - 7, 7, "<think>") == 0);
    return r;
}
