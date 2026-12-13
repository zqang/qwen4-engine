// Tool-call grammar. See grammar.h. The live parses are a small NFA (alternatives), deduplicated after each byte.
#include "grammar.h"

#include <algorithm>
#include <cstring>
#include <cctype>
#include <set>

using ojson = nlohmann::ordered_json;

namespace {
const char* kClose = "\n</parameter>\n";
constexpr int kCloseLen = 14;
// KMP step over kClose for k < 14 matched bytes. '\n' occurs only at its two ends, so every proper prefix has
// border 0 and a mismatch falls back to 0, or to 1 on '\n'.
int kmp_next(int k, unsigned char c) { return (unsigned char)kClose[k] == c ? k + 1 : c == '\n' ? 1 : 0; }
bool is_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
}  // namespace


ToolGrammar::ToolGrammar(const ojson& tools, bool parallel, bool required, int tok_open, int tok_close)
    : parallel_(parallel), required_(required), tok_open_(tok_open), tok_close_(tok_close) {
    for (const auto& t : tools) {
        if (!t.contains("function")) continue;
        const auto& f = t["function"];
        Fn fn;
        fn.name = f.value("name", "");
        const ojson params = f.contains("parameters") ? f["parameters"] : ojson::object();
        const ojson props = params.contains("properties") ? params["properties"] : ojson::object();
        std::set<std::string> req;
        if (params.contains("required") && params["required"].is_array())
            for (const auto& r : params["required"]) req.insert(r.get<std::string>());
        for (auto it = props.begin(); it != props.end(); ++it) {
            // a parameter whose types include string keeps only the raw-string rule (qwen3-coder.cpp)
            bool has_str = true;
            const auto& sc = it.value();
            if (sc.is_object() && sc.contains("type")) {
                has_str = false;
                const auto& ty = sc["type"];
                if (ty.is_string()) has_str = ty == "string";
                else if (ty.is_array())
                    for (const auto& x : ty) has_str = has_str || x == "string";
            }
            fn.pnames.push_back(it.key());
            fn.is_str.push_back(has_str);
            fn.required.push_back(req.count(it.key()) > 0);
            fn.n_req += req.count(it.key()) > 0;
        }
        fns_.push_back(fn);
    }
    alts_.push_back(Alt{});  // FREE
}

void ToolGrammar::enter_args(const Alt& a, std::vector<Alt>& out) const {
    const Fn& f = fns_[a.fn];
    int done = 0;
    for (size_t j = 0; j < f.pnames.size(); j++) done += f.required[j] && (a.req >> j & 1);
    const bool all_req = done == f.n_req;
    for (size_t j = 0; j < f.pnames.size(); j++) {
        if (f.required[j] ? (a.req >> j & 1) : !all_req) continue;
        Alt b = a;
        b.mode = Alt::LIT; b.lit = "<parameter=" + f.pnames[j] + ">"; b.li = 0; b.then = Alt::T_VALUE; b.p = (int)j;
        out.push_back(b);
    }
    if (all_req) {
        Alt b = a;
        b.mode = Alt::LIT; b.lit = "</function>\n"; b.li = 0; b.then = Alt::T_FN_CLOSE;
        out.push_back(b);
    }
}

// The call bodies after a <tool_call> token: "\n<function=NAME>\n" for each tool.
static void spawn_calls(const std::vector<std::string>& names, std::vector<ToolGrammar::Alt>& out);

void ToolGrammar::step_char(const std::vector<Alt>& in, unsigned char c, std::vector<Alt>& out) const {
    std::vector<Alt> work(in);  // alternatives still to receive c (epsilon moves push back here)
    while (!work.empty()) {
        Alt a = std::move(work.back());
        work.pop_back();
        switch (a.mode) {
        case Alt::FREE: out.push_back(a); break;
        case Alt::WANT_CLOSE_TOK: break;
        case Alt::AFTER_CALL: if (is_ws(c)) out.push_back(a); break;
        case Alt::LIT: {
            if ((unsigned char)a.lit[a.li] != c) break;
            if (++a.li < (int)a.lit.size()) { out.push_back(a); break; }
            // literal complete: epsilon move to what follows (it receives the next byte, not this one)
            std::vector<Alt> nx;
            if (a.then == Alt::T_HEADER) enter_args(a, nx);
            else if (a.then == Alt::T_VALUE) {
                if (fns_[a.fn].is_str[a.p]) {
                    Alt s = a; s.mode = Alt::STR; s.ck = 0; nx.push_back(s);
                    Alt l = a; l.mode = Alt::LIT; l.lit = "\n"; l.li = 0; l.then = Alt::T_STR; nx.push_back(l);
                } else {
                    Alt l = a; l.mode = Alt::LIT; l.lit = "\n"; l.li = 0; l.then = Alt::T_JSON; nx.push_back(l);
                }
            } else if (a.then == Alt::T_STR) { Alt s = a; s.mode = Alt::STR; s.ck = 0; nx.push_back(s); }
            else if (a.then == Alt::T_JSON) { Alt j = a; j.mode = Alt::JSON; j.jst = Alt::J_VALUE; j.jstack.clear(); nx.push_back(j); }
            else if (a.then == Alt::T_PARAM_DONE) { Alt d = a; d.req |= 1ull << a.p; enter_args(d, nx); }
            else if (a.then == Alt::T_FN_CLOSE) { Alt w = a; w.mode = Alt::WANT_CLOSE_TOK; nx.push_back(w); }
            for (auto& x : nx) out.push_back(std::move(x));
            break;
        }
        case Alt::STR: {
            a.ck = kmp_next(a.ck, c);
            if (a.ck < kCloseLen) { out.push_back(a); break; }
            std::vector<Alt> nx;
            Alt d = a; d.req |= 1ull << a.p;
            enter_args(d, nx);
            for (auto& x : nx) out.push_back(std::move(x));
            break;
        }
        case Alt::JSON: {
            auto finish_value = [&](Alt v) {  // a value ended before c: continue in the container, or close the param
                if (v.jstack.empty()) {
                    v.mode = Alt::LIT; v.lit = kClose; v.li = 0; v.then = Alt::T_PARAM_DONE;
                } else {
                    v.jst = Alt::J_AFTER;
                }
                work.push_back(v);  // re-feed c
            };
            auto value_done = [&](Alt v) {  // a value ended with c itself
                if (v.jkey) { v.jkey = false; v.jst = Alt::J_COLON; out.push_back(v); return; }
                if (v.jstack.empty()) { v.mode = Alt::LIT; v.lit = kClose; v.li = 0; v.then = Alt::T_PARAM_DONE; }
                else v.jst = Alt::J_AFTER;
                out.push_back(v);
            };
            auto start_value = [&](Alt v) -> bool {
                if (c == '"') { v.jst = Alt::J_STR; out.push_back(v); return true; }
                if (c == '{') { v.jstack += '{'; v.jst = Alt::J_KEY_OR_END; out.push_back(v); return true; }
                if (c == '[') { v.jstack += '['; v.jst = Alt::J_VAL_OR_END; out.push_back(v); return true; }
                if (c == '-') { v.jst = Alt::J_NEG; out.push_back(v); return true; }
                if (c == '0') { v.jst = Alt::J_ZERO; out.push_back(v); return true; }
                if (c >= '1' && c <= '9') { v.jst = Alt::J_INT; out.push_back(v); return true; }
                const char* w = c == 't' ? "true" : c == 'f' ? "false" : c == 'n' ? "null" : nullptr;
                if (w) { v.jst = Alt::J_WORD; v.jword = w; v.jwi = 1; out.push_back(v); return true; }
                return false;
            };
            switch (a.jst) {
            case Alt::J_VALUE:
                if (is_ws(c) && !a.jstack.empty()) out.push_back(a);
                else start_value(a);
                break;
            case Alt::J_STR:
                if (c == '"') value_done(a);
                else if (c == '\\') { a.jst = Alt::J_ESC; out.push_back(a); }
                else if (c >= 0x20 && c != 0x7f) out.push_back(a);
                break;
            case Alt::J_ESC:
                if (strchr("\"\\/bfnrt", c) && c) { a.jst = Alt::J_STR; out.push_back(a); }
                else if (c == 'u') { a.jst = Alt::J_U; a.ju = 0; out.push_back(a); }
                break;
            case Alt::J_U:
                if (isxdigit(c)) { if (++a.ju == 4) a.jst = Alt::J_STR; out.push_back(a); }
                break;
            case Alt::J_NEG:
                if (c == '0') { a.jst = Alt::J_ZERO; out.push_back(a); }
                else if (c >= '1' && c <= '9') { a.jst = Alt::J_INT; out.push_back(a); }
                break;
            case Alt::J_ZERO: case Alt::J_INT: case Alt::J_FRAC: case Alt::J_EXP:
                if (c >= '0' && c <= '9' && a.jst != Alt::J_ZERO) out.push_back(a);
                else if (c == '.' && (a.jst == Alt::J_ZERO || a.jst == Alt::J_INT)) { a.jst = Alt::J_DOT; out.push_back(a); }
                else if ((c == 'e' || c == 'E') && a.jst != Alt::J_EXP) { a.jst = Alt::J_E; out.push_back(a); }
                else finish_value(a);
                break;
            case Alt::J_DOT: if (c >= '0' && c <= '9') { a.jst = Alt::J_FRAC; out.push_back(a); } break;
            case Alt::J_E:
                if (c == '+' || c == '-') { a.jst = Alt::J_ESIGN; out.push_back(a); }
                else if (c >= '0' && c <= '9') { a.jst = Alt::J_EXP; out.push_back(a); }
                break;
            case Alt::J_ESIGN: if (c >= '0' && c <= '9') { a.jst = Alt::J_EXP; out.push_back(a); } break;
            case Alt::J_WORD:
                if ((unsigned char)a.jword[a.jwi] == c) {
                    if (++a.jwi == (int)a.jword.size()) value_done(a);
                    else out.push_back(a);
                }
                break;
            case Alt::J_AFTER:
                if (is_ws(c)) out.push_back(a);
                else if (c == ',') { a.jst = a.jstack.back() == '{' ? Alt::J_KEY : Alt::J_VALUE; out.push_back(a); }
                else if ((c == '}' && a.jstack.back() == '{') || (c == ']' && a.jstack.back() == '[')) { a.jstack.pop_back(); value_done(a); }
                break;
            case Alt::J_KEY_OR_END: case Alt::J_KEY:
                if (is_ws(c)) out.push_back(a);
                else if (c == '"') { a.jst = Alt::J_STR; a.jkey = true; out.push_back(a); }
                else if (c == '}' && a.jst == Alt::J_KEY_OR_END) { a.jstack.pop_back(); value_done(a); }
                break;
            case Alt::J_COLON:
                if (is_ws(c)) out.push_back(a);
                else if (c == ':') { a.jst = Alt::J_VALUE; out.push_back(a); }
                break;
            case Alt::J_VAL_OR_END:
                if (is_ws(c)) out.push_back(a);
                else if (c == ']') { a.jstack.pop_back(); value_done(a); }
                else start_value(a);
                break;
            }
            break;
        }
        }
    }
    // dedup
    std::set<std::string> seen;
    std::vector<Alt> uniq;
    for (auto& x : out)
        if (seen.insert(x.key()).second) uniq.push_back(std::move(x));
    out.swap(uniq);
}

static void spawn_calls(const std::vector<std::string>& names, std::vector<ToolGrammar::Alt>& out) {
    for (size_t i = 0; i < names.size(); i++) {
        ToolGrammar::Alt a;
        a.mode = ToolGrammar::Alt::LIT;
        a.lit = "\n<function=" + names[i] + ">\n";
        a.then = ToolGrammar::Alt::T_HEADER;
        a.fn = (int)i;
        out.push_back(a);
    }
}

bool ToolGrammar::feed(std::vector<Alt>& alts, int tok, const std::string& piece) const {
    std::vector<Alt> out;
    if (tok == tok_open_ || tok == tok_close_) {  // opaque: only token rules match
        std::vector<std::string> names;
        for (const auto& f : fns_) names.push_back(f.name);
        for (const auto& a : alts) {
            if (tok == tok_open_ && (a.mode == Alt::FREE || (a.mode == Alt::AFTER_CALL && parallel_))) spawn_calls(names, out);
            else if (tok == tok_close_ && a.mode == Alt::WANT_CLOSE_TOK) { Alt b = a; b.mode = Alt::AFTER_CALL; out.push_back(b); }
            else if (tok == tok_close_ && a.mode == Alt::FREE) out.push_back(a);
        }
    } else if (!piece.empty() && piece[0] != 0) {
        out = alts;
        for (unsigned char c : piece) {
            std::vector<Alt> nx;
            step_char(out, c, nx);
            out.swap(nx);
            if (out.empty()) break;
        }
    }
    std::set<std::string> seen;
    std::vector<Alt> uniq;
    for (auto& x : out)
        if (seen.insert(x.key()).second) uniq.push_back(std::move(x));
    alts.swap(uniq);
    return !alts.empty();
}

bool ToolGrammar::accepting(const std::vector<Alt>& alts) const {
    for (const auto& a : alts)
        if (a.mode == Alt::AFTER_CALL || (a.mode == Alt::FREE && !required_)) return true;
    return false;
}

bool ToolGrammar::allows(int tok, const std::string& piece, bool is_eog) const {
    if (is_eog) return accepting(alts_);
    std::vector<Alt> a = alts_;
    return feed(a, tok, piece);
}

void ToolGrammar::accept(int tok, const std::string& piece) {
    if (tok == tok_open_) triggered_ = true;
    feed(alts_, tok, piece);
}
