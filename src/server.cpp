// HTTP generation routes (PLAN.md 3.9): /v1/chat/completions, /v1/completions, /tokenize, /detokenize,
// /apply-template, /props, in llama-server b13171's JSON shapes (tests/golden/api.json). One generation at a time.
#include "server.h"

#include <chrono>
#include <cstring>
#include <ctime>
#include <mutex>
#include <random>

#include "chat.h"
#include "grammar.h"
#include "log.h"
#include "sampler.h"

using ojson = nlohmann::ordered_json;

namespace {
constexpr int kTokOpen = 248058, kTokClose = 248059, kThink = 248068, kThinkEnd = 248069;
bool is_eog(int t) { return t == 248044 || t == 248046 || t == 248063 || t == 248064 || t == 248065; }
// tokens rendered as text on the chat route (the Qwen3-Coder handler's preserved tokens)
bool preserved(int t) { return t == kTokOpen || t == kTokClose || t == kThink || t == kThinkEnd; }

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string rand_id(const char* prefix) {
    static std::mt19937_64 rng{std::random_device{}()};
    static const char al[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::string s = prefix;
    for (int i = 0; i < 32; i++) s += al[rng() % 62];
    return s;
}

void send_error(httplib::Response& res, int code, const char* type, const std::string& msg) {
    res.status = code;
    res.set_content(ojson{{"error", {{"code", code}, {"message", msg}, {"type", type}}}}.dump(-1, ' ', false, ojson::error_handler_t::replace),
                    "application/json; charset=utf-8");
}
void send_json(httplib::Response& res, const ojson& j) {
    res.set_content(j.dump(-1, ' ', false, ojson::error_handler_t::replace), "application/json; charset=utf-8");
}
// The body as JSON; else a 400 with nlohmann's parse message, as llama-server answers.
bool parse_body(const httplib::Request& req, httplib::Response& res, ojson& b) {
    try {
        b = ojson::parse(req.body);
        return true;
    } catch (const std::exception& e) {
        send_error(res, 400, "invalid_request_error", e.what());
        return false;
    }
}
std::string sse(const ojson& j) { return "data: " + j.dump(-1, ' ', false, ojson::error_handler_t::replace) + "\n\n"; }

// The longest prefix of s that cannot be the start of any stop string, for streaming (llama-server's partial stop).
size_t stop_safe_len(const std::string& s, const std::vector<std::string>& stops) {
    size_t keep = s.size();
    for (const auto& st : stops)
        for (size_t k = std::min(st.size() - 1, s.size()); k > 0; k--)
            if (s.compare(s.size() - k, k, st, 0, k) == 0) { keep = std::min(keep, s.size() - k); break; }
    return keep;
}
}  // namespace

struct Gen {  // one request's generation settings
    SampleParams sp;
    int n_predict = -1;
    std::vector<std::string> stop;
    bool chat = true;  // preserved tokens rendered
    ToolGrammar* grammar = nullptr;
};

struct GenResult {
    std::string text, finish = "stop";
    int n_prompt = 0, n_cached = 0, n_gen = 0, n_drafted = 0, n_drafted_ok = 0;
    bool spec = false;  // MTP drafts (timings draft_n / draft_n_accepted, as llama-server with a draft)
    double t_prompt = 0, t_gen = 0;
    bool aborted = false;
};

struct Server::Job {
    bool chat = true, stream = false, usage_chunk = false;
    std::string id, model;
    int64_t created = 0;
    Gen gen;
    ChatRequest req;
    std::unique_ptr<ToolGrammar> grammar;
    ojson parse_tools;  // tools the parser and grammar use (empty: none)
    std::vector<int32_t> tokens;
};

void Server::attach(EngineIface* e, const Tokenizer* tok, ojson info) {
    e_ = e;
    tok_ = tok;
    info_ = std::move(info);
    static const char an[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    std::mt19937 rng(std::random_device{}());
    media_marker_ = "<__media_";  // llama-server: a random marker per start
    for (int i = 0; i < 32; i++) media_marker_ += an[rng() % 62];
    media_marker_ += "__>";
    ready_ = true;
}

namespace {
struct MockEngine : EngineIface {
    const Tokenizer* tok;
    int ctx;
    std::vector<int32_t> script;
    size_t k = 0;
    bool prompt_tail = true, tools = false;
    MockEngine(const Tokenizer* t, int c) : tok(t), ctx(c) {}
    int n_ctx() const override { return ctx; }
    void reset() override { prompt_tail = true; tools = false; }
    size_t snap_bytes() const override { return 1; }
    void snap_save(void*) override {}
    void snap_load(const void*, const int32_t*, int) override { prompt_tail = true; }
    size_t kv_bytes(int) const override { return 0; }
    void kv_save(int, void*) override {}
    void kv_load(int, const void*) override {}
    void step(int token, int, float* logits) override {
        if (!logits) {
            prompt_tail = true;
            tools = tools || token == kTokOpen;  // the tools block of the system prompt names <tool_call>
            return;
        }
        if (prompt_tail) {  // the prompt's last token: thinking on (<think>) gets a reasoning part first; with tools, a call
            const std::string reply = tools ? "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
                                              "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
                                            : "Hello from the q4e mock engine.";
            script = tok->tokenize(token == kThink ? "Mock reasoning.</think>" + reply : reply, true);
            script.push_back(248046);
            k = 0;
            prompt_tail = false;
        }
        std::fill(logits, logits + kVocab, -30.f);
        logits[script[std::min(k, script.size() - 1)]] = 30.f;
        k++;
    }
};
}  // namespace

EngineIface* mock_engine(const Tokenizer* tok, int n_ctx) { return new MockEngine(tok, n_ctx); }

// Prompt + generation under the engine lock. on_text gets each new piece of output text (already free of a held-back
// stop-string prefix when streaming); returning false stops the generation (client gone).
GenResult Server::run(const std::vector<int32_t>& prompt, const Gen& g, const std::function<bool(const std::string&)>& on_text) {
    GenResult r;
    r.n_prompt = (int)prompt.size();
    std::vector<float> logits(kVocab);
    const double t0 = now_ms();
    const int n = (int)prompt.size();
    const int pos = restore(prompt);
    r.n_cached = pos;
    live_.assign(prompt.begin(), prompt.end());
    e_->prefill(prompt.data() + pos, n - 1 - pos, pos, [&](int p) { snapshot(p, false); });
    if (n > 1 && pos < n - 1) snapshot(n - 1, true);
    // MTP (PLAN.md 3.8): each step verifies [the sampled token, its drafts]; column c's candidates are the target's
    // distribution after the tokens before it, so every emitted token is sampled exactly as without drafts (one draw
    // each, same order): the output does not change, only the steps per token.
    // Drafts stay on with a tool grammar, waiting or triggered: emit() checks every column's token against the grammar
    // with that column's own logits, as the plain path does, and only emitted tokens reach the grammar, so the output
    // is the same (PLAN.md 3.8 needed the trigger cut for its GPU sampler only).
    const int max_draft = e_->max_drafts();  // the engine's cap (2: verify keeps 3 state copies)
    const bool spec = r.spec = max_draft > 0;
    float top_l[4 * kTop];
    int top_i[4 * kTop];
    int32_t seq[4] = {prompt[n - 1]};
    int nd = 0, vpos = n - 1;  // seq[0]'s position
    if (spec) e_->verify(seq, 1, vpos, top_l, top_i);
    else e_->step_top(prompt[n - 1], n - 1, top_l, top_i);
    r.t_prompt = now_ms() - t0;

    Sampler smp(g.sp);
    for (int t : prompt) smp.accept(t);
    const int limit = std::min(g.n_predict < 0 ? INT32_MAX : g.n_predict, e_->n_ctx() - n);
    std::vector<uint8_t> mask;
    size_t sent = 0;  // bytes of r.text already handed to on_text
    std::string pending_utf8;
    const double t1 = now_ms();
    r.finish = "length";
    // One token from verify column c (or the plain step); false: the generation ends here.
    auto emit = [&](int c, int& tok) {
        const float* tl = top_l + c * kTop;
        const int* ti = top_i + c * kTop;
        tok = smp.sample_cand(tl, ti, kTop, tl[kTop - 1]);  // -1: the candidates are not enough
        bool have_full = false;
        if (tok < 0) {
            e_->logits_col(c, logits.data());
            have_full = true;
            tok = smp.sample(logits.data(), kVocab);
        }
        if (g.grammar && !g.grammar->allows(tok, tok_->piece(tok, true), is_eog(tok))) {
            if (!have_full) e_->logits_col(c, logits.data());
            mask.assign(kVocab, 0);  // rejected: mask the full vocabulary by the grammar and sample again
            for (int v = 0; v < kVocab; v++) mask[v] = g.grammar->allows(v, tok_->piece(v, true), is_eog(v));
            tok = smp.sample(logits.data(), kVocab, mask.data());
        }
        if (g.grammar) g.grammar->accept(tok, tok_->piece(tok, true));
        smp.accept(tok);
        r.n_gen++;
        if (is_eog(tok)) { r.finish = "stop"; return false; }
        pending_utf8 += tok_->piece(tok, g.chat ? preserved(tok) : false);
        const size_t ok = utf8_complete_len(pending_utf8);
        r.text += pending_utf8.substr(0, ok);
        pending_utf8.erase(0, ok);
        bool stopped = false;
        for (const auto& st : g.stop) {
            const size_t at = r.text.find(st, sent > st.size() ? sent - st.size() : 0);
            if (!st.empty() && at != std::string::npos) { r.text.resize(at); stopped = true; }
        }
        const size_t safe = stopped ? r.text.size() : stop_safe_len(r.text, g.stop);
        if (safe > sent) {
            if (!on_text(r.text.substr(sent, safe - sent))) { r.aborted = true; return false; }
            sent = safe;
        }
        if (stopped) { r.finish = "stop"; return false; }
        return r.n_gen < limit;
    };
    for (bool more = limit > 0; more;) {
        int c = 0, tok = -1;
        for (; c < (spec ? 1 + nd : 1); c++) {
            more = emit(c, tok);
            if (!more || c == nd || tok != seq[c + 1]) break;  // a rejected draft: tok is the step's last token
            r.n_drafted_ok++;
        }
        if (spec) r.n_drafted += nd;
        if (!more) break;
        if (spec) {
            nd = e_->commit(c + 1, tok, seq + 1, std::min(max_draft, limit - r.n_gen - 1));
            vpos += c + 1;
            seq[0] = tok;
            e_->verify(seq, 1 + nd, vpos, top_l, top_i);
        } else {
            e_->step_top(tok, n - 1 + r.n_gen, top_l, top_i);
        }
    }
    r.t_gen = now_ms() - t1;
    return r;
}

// The longest usable start for this prompt: a live snapshot at or below the common prefix with the live sequence, or
// a host state whose tokens all start the prompt. Always at least one token short of the prompt (its last token is
// stepped for the logits). The live sequence's newest snapshot is kept as a host state when this would overwrite it.
int Server::restore(const std::vector<int32_t>& prompt) {
    const int lim = (int)prompt.size() - 1;
    int ll = 0;
    while (ll < std::min((int)live_.size(), lim) && live_[ll] == prompt[ll]) ll++;
    int bl = -1, bh = -1, top = -1;
    for (int i = 0; i < (int)snaps_.size(); i++) {
        if (snaps_[i].pos <= ll && (bl < 0 || snaps_[i].pos > snaps_[bl].pos)) bl = i;
        if (top < 0 || snaps_[i].pos > snaps_[top].pos) top = i;
    }
    for (int i = 0; i < (int)hosts_.size(); i++) {
        const Snap& h = hosts_[i];
        if (h.pos <= lim && std::equal(h.toks.begin(), h.toks.end(), prompt.begin()) && (bh < 0 || h.pos > hosts_[bh].pos)) bh = i;
    }
    const int pl = bl >= 0 ? snaps_[bl].pos : 0, ph = bh >= 0 ? hosts_[bh].pos : 0;
    if (top >= 0 && snaps_[top].pos > std::max(pl, ph) && snaps_[top].pos >= 256 && cfg_.cache_ram_mib > 0) {
        Snap& t = snaps_[top];
        void* kv = e_->host_alloc(e_->kv_bytes(t.pos));
        if (kv) {
            e_->kv_save(t.pos, kv);
            Snap h;
            h.pos = t.pos; h.end = true; h.rec = t.rec; h.kv = kv; h.bytes = t.bytes + e_->kv_bytes(t.pos); h.used = ++clock_;
            h.toks.assign(live_.begin(), live_.begin() + t.pos);
            t.rec = nullptr;
            hosts_.push_back(std::move(h));
        }
    }
    int pos = 0;
    if (ph > pl) {
        Snap& h = hosts_[bh];
        e_->kv_load(h.pos, h.kv);
        e_->snap_load(h.rec, h.toks.data(), h.pos);
        h.used = ++clock_;
        pos = h.pos;
    } else if (pl > 0) {
        e_->snap_load(snaps_[bl].rec, prompt.data(), pl);
        snaps_[bl].used = ++clock_;
        pos = pl;
    } else {
        e_->reset();
    }
    for (auto& s : snaps_)  // snapshots past the resume point belong to the old continuation
        if (s.pos > pos || ph > pl) release(s);
    snaps_.erase(std::remove_if(snaps_.begin(), snaps_.end(), [](const Snap& s) { return !s.rec; }), snaps_.end());
    trim_cache();
    return pos;
}

void Server::snapshot(int pos, bool end) {
    void* b = nullptr;
    if (!spare_.empty()) { b = spare_.back(); spare_.pop_back(); }
    else b = e_->host_alloc(e_->snap_bytes());
    if (!b) return;
    e_->snap_save(b);
    Snap s;
    s.pos = pos; s.end = end; s.rec = b; s.bytes = e_->snap_bytes(); s.used = ++clock_;
    snaps_.push_back(std::move(s));
    trim_cache();
}

void Server::release(Snap& s) {
    if (s.rec) spare_.push_back(s.rec);
    if (s.kv) e_->host_free(s.kv);
    s.rec = s.kv = nullptr;
}

// Within --cache-ram: spare buffers first, then the oldest mid-prompt live snapshots, then host states, least recently
// used first. The newest live snapshot always stays (the next chat turn resumes there).
void Server::trim_cache() {
    const size_t cap = cfg_.cache_ram_mib << 20, sb = e_->snap_bytes();
    auto total = [&] {
        size_t t = spare_.size() * sb;
        for (auto& s : snaps_) t += s.bytes;
        for (auto& h : hosts_) t += h.bytes;
        return t;
    };
    while (total() > cap) {
        if (!spare_.empty()) { e_->host_free(spare_.back()); spare_.pop_back(); continue; }
        auto pick = [](std::vector<Snap>& v, bool mid_only, int keep) {
            int o = -1;
            for (int i = 0; i < (int)v.size(); i++)
                if (i != keep && (!mid_only || !v[i].end) && (o < 0 || v[i].used < v[o].used)) o = i;
            return o;
        };
        const int newest = snaps_.empty() ? -1 : (int)snaps_.size() - 1;
        int i = pick(snaps_, true, newest);
        std::vector<Snap>* v = &snaps_;
        if (i < 0) { i = pick(hosts_, false, -1); v = &hosts_; }
        if (i < 0) { i = pick(snaps_, false, newest); v = &snaps_; }
        if (i < 0) break;
        release((*v)[i]);
        v->erase(v->begin() + i);
        while (!spare_.empty()) { e_->host_free(spare_.back()); spare_.pop_back(); }
    }
}

namespace {
ojson timings(const GenResult& r) {
    ojson t = {{"cache_n", r.n_cached}, {"prompt_n", r.n_prompt - r.n_cached}, {"prompt_ms", r.t_prompt},
               {"prompt_per_token_ms", r.t_prompt / std::max(1, r.n_prompt - r.n_cached)},
               {"prompt_per_second", 1e3 * (r.n_prompt - r.n_cached) / std::max(1e-9, r.t_prompt)}, {"predicted_n", r.n_gen},
               {"predicted_ms", r.t_gen}, {"predicted_per_token_ms", r.t_gen / std::max(1, r.n_gen)},
               {"predicted_per_second", 1e3 * r.n_gen / std::max(1e-9, r.t_gen)}};
    if (r.spec) {
        t["draft_n"] = r.n_drafted;
        t["draft_n_accepted"] = r.n_drafted_ok;
    }
    return t;
}
ojson usage(const GenResult& r) {
    return {{"completion_tokens", r.n_gen}, {"prompt_tokens", r.n_prompt}, {"total_tokens", r.n_prompt + r.n_gen},
            {"prompt_tokens_details", {{"cached_tokens", r.n_cached}}}};
}

// llama-server's request fields for sampling and length (params_from_json_cmpl).
bool read_gen(const ojson& b, Gen& g, std::string& err) {
    try {
        g.sp.temp = b.value("temperature", g.sp.temp);
        g.sp.top_k = b.value("top_k", g.sp.top_k);
        g.sp.top_p = b.value("top_p", g.sp.top_p);
        g.sp.min_p = b.value("min_p", g.sp.min_p);
        g.sp.repeat = b.value("repeat_penalty", g.sp.repeat);
        g.sp.penalty_last_n = b.value("repeat_last_n", g.sp.penalty_last_n);
        g.sp.freq = b.value("frequency_penalty", g.sp.freq);
        g.sp.present = b.value("presence_penalty", g.sp.present);
        g.sp.min_keep = b.value("min_keep", g.sp.min_keep);
        if (b.contains("seed") && b["seed"].is_number()) g.sp.seed = (uint32_t)b["seed"].get<int64_t>();
        g.n_predict = b.value("n_predict", b.value("max_completion_tokens", b.value("max_tokens", -1)));
        if (b.contains("stop") && b["stop"].is_string()) g.stop = {b["stop"].get<std::string>()};
        else if (b.contains("stop") && b["stop"].is_array())
            for (const auto& s : b["stop"]) g.stop.push_back(s.get<std::string>());
        if (b.contains("n") && b["n"] != 1) {
            err = "Field 'n': Value must be between 1 <= value <= 1, but got " + (b["n"].is_number_integer() ? std::to_string(b["n"].get<long long>()) : b["n"].dump());
            return false;
        }
        if (b.value("logprobs", false) || (b.contains("n_probs") && b["n_probs"].get<int>() > 0)) { err = "logprobs is not supported by q4e"; return false; }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}
}  // namespace

void Server::routes(httplib::Server& svr) {
    // every route here needs the model: 503 while loading, as llama-server answers
    auto guard = [this](auto h) {
        return [this, h](const httplib::Request& req, httplib::Response& res) {
            if (!ready_) return send_error(res, 503, "unavailable_error", "Loading model");
            h(req, res);
        };
    };
    svr.Post("/tokenize", guard([this](const httplib::Request& req, httplib::Response& res) {
        ojson b;
        if (!parse_body(req, res, b)) return;
        const std::string content = b.value("content", "");
        const bool with_pieces = b.value("with_pieces", false), parse_special = b.value("parse_special", true);
        const auto ids = tok_->tokenize(content, parse_special);
        ojson t = ojson::array();
        for (int id : ids) {
            if (!with_pieces) { t.push_back(id); continue; }
            const std::string& p = tok_->piece(id, true);
            if (utf8_complete_len(p) == p.size()) t.push_back({{"id", id}, {"piece", p}});
            else {
                ojson bytes = ojson::array();
                for (unsigned char c : p) bytes.push_back(c);
                t.push_back({{"id", id}, {"piece", bytes}});
            }
        }
        send_json(res, {{"tokens", t}});
    }));
    svr.Post("/detokenize", guard([this](const httplib::Request& req, httplib::Response& res) {
        ojson b;
        if (!parse_body(req, res, b)) return;
        std::vector<int32_t> ids;
        for (const auto& t : b.value("tokens", ojson::array())) ids.push_back(t.get<int32_t>());
        send_json(res, {{"content", tok_->detokenize(ids, true)}});
    }));
    svr.Post("/apply-template", guard([this](const httplib::Request& req, httplib::Response& res) {
        ojson b;
        if (!parse_body(req, res, b)) return;
        try {
            send_json(res, {{"prompt", map_chat_request(b, cfg_.cli_kwargs, cfg_.enable_thinking).prompt}});
        } catch (const std::invalid_argument& e) { send_error(res, 400, "invalid_request_error", e.what()); }
        catch (const std::exception& e) { send_error(res, 500, "server_error", e.what()); }
    }));
    // /props and /v1/models in llama-server b13171's shapes (tests/golden/api.json); the sampler fields q4e does not
    // implement report their off values, as llama-server's defaults do
    svr.Get("/props", guard([this](const httplib::Request&, httplib::Response& res) {
        SampleParams d;
        ojson params = {{"seed", 4294967295u}, {"temperature", d.temp}, {"dynatemp_range", 0.0f}, {"dynatemp_exponent", 1.0f},
            {"top_k", d.top_k}, {"top_p", d.top_p}, {"min_p", d.min_p}, {"top_n_sigma", -1.0f}, {"xtc_probability", 0.0f},
            {"xtc_threshold", 0.1f}, {"typical_p", 1.0f}, {"repeat_last_n", d.penalty_last_n}, {"repeat_penalty", d.repeat},
            {"presence_penalty", d.present}, {"frequency_penalty", d.freq}, {"dry_multiplier", 0.0f}, {"dry_base", 1.75f},
            {"dry_allowed_length", 2}, {"dry_penalty_last_n", 64}, {"mirostat", 0}, {"mirostat_tau", 5.0f}, {"mirostat_eta", 0.1f},
            {"adaptive_target", -1.0f}, {"adaptive_decay", 0.9f}, {"max_tokens", -1}, {"n_predict", -1}, {"n_keep", 0},
            {"n_discard", 0}, {"ignore_eos", false}, {"stream", false}, {"n_probs", 0}, {"min_keep", d.min_keep},
            {"chat_format", "Content-only"}, {"reasoning_format", "none"}, {"reasoning_in_content", false}, {"generation_prompt", ""},
            {"samplers", {"penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p", "min_p", "xtc", "temperature"}},
            {"speculative.types", "none"}, {"timings_per_token", false}, {"post_sampling_probs", false},
            {"backend_sampling", false}, {"lora", ojson::array()}};
        send_json(res, {{"default_generation_settings", {{"params", params}, {"n_ctx", e_->n_ctx()}}}, {"total_slots", 1},
            {"model_alias", cfg_.model_id}, {"model_ftype", info_.value("ftype", "")}, {"model_path", cfg_.model_path},
            {"modalities", {{"vision", false}, {"video", false}, {"audio", false}}}, {"media_marker", media_marker_},
            {"endpoint_slots", false}, {"endpoint_props", false}, {"endpoint_metrics", false}, {"ui", false},
            {"ui_settings", ojson::object()}, {"chat_template", info_.value("chat_template", "")},
            {"chat_template_caps", {{"supports_object_arguments", true}, {"supports_parallel_tool_calls", true},
                {"supports_preserve_reasoning", true}, {"supports_reasoning_effort", true}, {"supports_string_content", true},
                {"supports_system_role", true}, {"supports_tool_calls", true}, {"supports_tools", true},
                {"supports_typed_content", true}, {"reasoning_effort_levels", {"low", "high", "xhigh"}},
                {"reasoning_effort_rejected", {"minimal", "medium", "max"}}}},
            {"bos_token", tok_->piece(info_.value("bos_id", 0), true)}, {"eos_token", tok_->piece(info_.value("eos_id", 0), true)},
            {"build_info", "q4e"}, {"is_sleeping", false}, {"cors_proxy_enabled", false}});
    }));
    auto models = guard([this](const httplib::Request&, httplib::Response& res) {
        const std::string& id = cfg_.model_id;
        send_json(res, {{"models", {{{"name", id}, {"model", id}, {"modified_at", ""}, {"size", ""}, {"digest", ""}, {"type", "model"},
                {"description", ""}, {"tags", {""}}, {"capabilities", {"completion"}}, {"parameters", ""},
                {"details", {{"parent_model", ""}, {"format", "gguf"}, {"family", ""}, {"families", {""}}, {"parameter_size", ""},
                    {"quantization_level", ""}}}}}},
            {"object", "list"},
            {"data", {{{"id", id}, {"aliases", {id}}, {"tags", ojson::array()}, {"object", "model"},
                {"architecture", {{"input_modalities", {"text"}}, {"output_modalities", {"text"}}}}, {"created", (long long)time(nullptr)},
                {"owned_by", "llamacpp"},
                {"meta", {{"vocab_type", 2}, {"n_vocab", kVocab}, {"n_ctx", e_->n_ctx()}, {"n_ctx_train", info_.value("n_ctx_train", 0)},
                    {"n_embd", info_.value("n_embd", 0)}, {"n_params", info_.value("n_params", (long long)0)},
                    {"size", info_.value("size", (long long)0)}, {"ftype", info_.value("ftype", "")}}}}}}});
    });
    svr.Get("/models", models);
    svr.Get("/v1/models", models);
    auto chat = guard([this](const httplib::Request& req, httplib::Response& res) { completion(req, res, true); });
    svr.Post("/v1/chat/completions", chat);
    svr.Post("/chat/completions", chat);
    auto cmpl = guard([this](const httplib::Request& req, httplib::Response& res) { completion(req, res, false); });
    svr.Post("/v1/completions", cmpl);
    svr.Post("/completions", cmpl);
    svr.Post("/v1/embeddings", [](const httplib::Request&, httplib::Response& res) {
        send_error(res, 501, "not_supported_error", "This server does not support embeddings. Start it with `--embeddings`");
    });
}

void Server::completion(const httplib::Request& req, httplib::Response& res, bool is_chat) {
    ojson b;
    if (!parse_body(req, res, b)) return;
    if (!b.is_object()) return send_error(res, 400, "invalid_request_error", "Invalid JSON");
    auto job = std::make_shared<Job>();
    job->chat = is_chat;
    job->stream = b.value("stream", false);
    job->usage_chunk = b.contains("stream_options") && b["stream_options"].value("include_usage", false);
    job->model = b.value("model", cfg_.model_id);
    std::string err;
    if (!read_gen(b, job->gen, err)) return send_error(res, 400, "invalid_request_error", err);
    try {
        std::string prompt;
        if (is_chat) {
            job->req = map_chat_request(b, cfg_.cli_kwargs, cfg_.enable_thinking);
            prompt = job->req.prompt;
            for (const auto& s : job->req.stop) job->gen.stop.push_back(s);
            if (!job->req.tools.empty() && job->req.tool_choice != ChatRequest::NONE) {
                ojson tools = ojson::array();
                for (const auto& t : job->req.tools)
                    if (job->req.allowed.empty() || t["function"]["name"] == job->req.allowed[0]) tools.push_back(t);
                job->grammar = std::make_unique<ToolGrammar>(tools, job->req.parallel, job->req.tool_choice == ChatRequest::REQUIRED, kTokOpen, kTokClose);
                job->gen.grammar = job->grammar.get();
                job->parse_tools = tools;
            }
        } else {
            if (!b.contains("prompt") || !b["prompt"].is_string()) return send_error(res, 400, "invalid_request_error", "\"prompt\" must be a string");
            prompt = b["prompt"].get<std::string>();
            job->gen.chat = false;
        }
        job->tokens = tok_->tokenize(prompt, true);
    } catch (const std::invalid_argument& e) { return send_error(res, 400, "invalid_request_error", e.what()); }
    catch (const std::exception& e) { return send_error(res, 500, "server_error", e.what()); }
    if (job->tokens.empty()) return send_error(res, 400, "invalid_request_error", "the prompt is empty");
    if ((int)job->tokens.size() >= e_->n_ctx())
        return send_error(res, 400, "exceed_context_size_error",
                          "the request exceeds the available context size, try increasing it (" + std::to_string(job->tokens.size()) +
                              " prompt tokens, " + std::to_string(e_->n_ctx()) + " context)");
    job->id = rand_id("chatcmpl-");  // llama-server uses this prefix for /v1/completions too
    job->created = (int64_t)time(nullptr);
    if (!job->stream) {
        std::lock_guard<std::mutex> lk(mu_);
        if (req.is_connection_closed()) return;
        GenResult r = run(job->tokens, job->gen, [&](const std::string&) { return !req.is_connection_closed(); });
        log_request(*job, r);
        send_json(res, final_json(*job, r));
        return;
    }
    // Streams as llama-server b13171 does (tests/golden/api.json): the role chunk goes with the first streamed text, or
    // with the final chunks when nothing was streamed; the final chunks carry timings, or with include_usage only the
    // usage chunk does. Completion chunks put id after object, and the last one carries usage.
    res.set_chunked_content_provider("text/event-stream", [this, job](size_t, httplib::DataSink& sink) {
        std::lock_guard<std::mutex> lk(mu_);
        auto write = [&](const std::string& s) { return sink.is_writable() && sink.write(s.data(), s.size()); };
        auto chunk = [&](const ojson& choice) {
            ojson j = {{"choices", ojson::array({choice})}, {"created", job->created}};
            if (job->chat) j["id"] = job->id;
            j["model"] = job->model;
            j["system_fingerprint"] = "q4e";
            j["object"] = job->chat ? "chat.completion.chunk" : "text_completion";
            if (!job->chat) j["id"] = job->id;
            return j;
        };
        bool alive = true, role_sent = !job->chat;
        const ojson role = {{"finish_reason", nullptr}, {"index", 0}, {"delta", {{"role", "assistant"}, {"content", nullptr}}}};
        auto send_role = [&] {
            if (!role_sent) alive = alive && write(sse(chunk(role)));
            role_sent = true;
        };
        std::string text;
        ChatMsg prev;
        size_t n_calls = 0;
        auto emit = [&](bool final_parse) {  // the deltas between the last parse and this one
            ChatMsg m = parse_output(text, job->req.think_open, job->parse_tools.empty() ? ojson() : job->parse_tools, !final_parse);
            if (m.reasoning.size() > prev.reasoning.size() || m.content.size() > prev.content.size() || m.tool_calls.size() > n_calls) send_role();
            if (m.reasoning.size() > prev.reasoning.size())
                alive = alive && write(sse(chunk({{"finish_reason", nullptr}, {"index", 0}, {"delta", {{"reasoning_content", m.reasoning.substr(prev.reasoning.size())}}}})));
            if (m.content.size() > prev.content.size())
                alive = alive && write(sse(chunk({{"finish_reason", nullptr}, {"index", 0}, {"delta", {{"content", m.content.substr(prev.content.size())}}}})));
            for (; n_calls < m.tool_calls.size(); n_calls++)
                alive = alive && write(sse(chunk({{"finish_reason", nullptr}, {"index", 0}, {"delta", {{"tool_calls", ojson::array({{{"index", n_calls},
                    {"id", rand_id("")}, {"type", "function"}, {"function", {{"name", m.tool_calls[n_calls].name}, {"arguments", m.tool_calls[n_calls].arguments}}}}})}}}})));
            prev = m;
        };
        GenResult r = run(job->tokens, job->gen, [&](const std::string& piece) {
            if (!job->chat) {
                alive = alive && write(sse(chunk({{"text", piece}, {"index", 0}, {"logprobs", nullptr}, {"finish_reason", nullptr}})));
                return alive;
            }
            text += piece;
            emit(false);
            return alive;
        });
        log_request(*job, r);
        if (!alive) { sink.done(); return true; }
        if (job->chat) emit(true);
        const bool t_final = !(job->chat && job->usage_chunk);  // timings on the final chunks
        if (!role_sent) {
            ojson j = chunk(role);
            if (t_final) j["timings"] = timings(r);
            write(sse(j));
        }
        const std::string fin = job->chat && n_calls > 0 ? "tool_calls" : r.finish;
        ojson last;
        if (job->chat) {
            last = chunk({{"finish_reason", fin}, {"index", 0}, {"delta", ojson::object()}});
        } else {
            last = chunk({{"text", ""}, {"index", 0}, {"logprobs", nullptr}, {"finish_reason", fin}});
            last.erase("id");
            last["usage"] = usage(r);
            last["id"] = job->id;
        }
        if (t_final) last["timings"] = timings(r);
        write(sse(last));
        if (!t_final) {
            ojson u = chunk(ojson());
            u["choices"] = ojson::array();
            u["usage"] = usage(r);
            u["timings"] = timings(r);
            write(sse(u));
        }
        write("data: [DONE]\n\n");
        sink.done();
        return true;
    });
}

ojson Server::final_json(const Job& job, const GenResult& r) {
    ojson choice;
    std::string fin = r.finish;
    if (job.chat) {
        ChatMsg m = parse_output(r.text, job.req.think_open, job.parse_tools.empty() ? ojson() : job.parse_tools, false);
        ojson msg = {{"role", "assistant"}, {"content", m.content}};  // "" with tool calls too, as llama-server
        if (!m.reasoning.empty()) msg["reasoning_content"] = m.reasoning;
        if (!m.tool_calls.empty()) {
            ojson calls = ojson::array();
            for (const auto& tc : m.tool_calls)
                calls.push_back({{"type", "function"}, {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}, {"id", rand_id("")}});
            msg["tool_calls"] = calls;
            fin = "tool_calls";
        }
        choice = {{"finish_reason", fin}, {"index", 0}, {"message", msg}};
    } else {
        choice = {{"text", r.text}, {"index", 0}, {"logprobs", nullptr}, {"finish_reason", fin}};
    }
    return {{"choices", ojson::array({choice})}, {"created", job.created}, {"model", job.model}, {"system_fingerprint", "q4e"},
            {"object", job.chat ? "chat.completion" : "text_completion"}, {"usage", usage(r)}, {"id", job.id}, {"timings", timings(r)}};
}

void Server::log_request(const Job& job, const GenResult& r) {
    char dr[64] = "";
    if (r.spec) snprintf(dr, sizeof dr, " drafts %d/%d accepted", r.n_drafted_ok, r.n_drafted);
    logf("srv: %s n_prompt %d n_cached %d n_gen %d prompt %.1f tok/s decode %.1f tok/s%s finish %s%s %s", job.id.c_str(), r.n_prompt,
         r.n_cached, r.n_gen, 1e3 * (r.n_prompt - r.n_cached) / std::max(1e-9, r.t_prompt), 1e3 * r.n_gen / std::max(1e-9, r.t_gen),
         dr, r.finish.c_str(), r.aborted ? " (client gone)" : "", e_->stats().c_str());
}
