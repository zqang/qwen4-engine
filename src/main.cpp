// q4e: Qwen4 (qwen4exp) engine for alvin-desktop: command line, model check, memory plan, HTTP server.
//   q4e [llama-server flags]          serve (svc/llama-gpu's command line works unchanged)
//   q4e [llama-server flags] --dry-run  print the VRAM and commit plan, exit
//   q4e check-model -m FIRST_SHARD    validate the model file against the one q4e is built for
//   q4e kld|dump|bench ...            engine test modes (src/engine.cu)
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <regex>
#include <string>
#include <thread>
#include <vector>

#include "gguf.h"
#include "httplib.h"  // includes windows.h
#include "log.h"
#include "server.h"
#include "tok.h"

// The model q4e is built and tested for. A different file is refused, not run wrongly.
static const char* kTemplateSha = "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78";
static const std::map<std::string, int> kTypeCounts = {{"F32", 335}, {"Q8_0", 302}, {"Q6_K", 81}, {"IQ4_XS", 80},
                                                       {"Q5_K", 48}, {"Q4_K", 40},  {"BF16", 24}, {"F16", 1},
                                                       {"IQ4_NL", 1}};
static const int kTensors = 912;

struct Opts {
    std::string model, host = "127.0.0.1", alias, api_key, chat_kwargs = "{}", spec_type, moe_cache = "auto", path = "fused",
                check;
    int port = 8080, n_ctx = 32768, n_parallel = 1, threads = 6, ubatch = 2048, spec_n = 0, cache_ram = 2048;
    bool dry_run = false, mock = false;
    std::vector<std::string> ignored;
};

static bool to_int(const std::string& s, int lo, int hi, int& out) {
    char* end = nullptr;
    long v = strtol(s.c_str(), &end, 10);
    if (s.empty() || *end || v < lo || v > hi) return false;
    out = (int)v;
    return true;
}

// Parses svc/llama-gpu's llama-server flags. Unknown flags and unsupported values are errors (exit 1).
static bool parse_args(const std::vector<std::string>& a, Opts& o, std::string& err) {
    static const char* ignored_val[] = {"-ngl", "--n-gpu-layers", "-fa", "--flash-attn", "-ot", "--override-tensor", "-ncmoe",
                                        "--n-cpu-moe", "--moe-cache-cpu-share", "-b", "--batch-size"};
    static const char* ignored_flag[] = {"--jinja", "--no-webui"};
    for (size_t i = 0; i < a.size(); i++) {
        const std::string& f = a[i];
        auto val = [&](std::string& out) {
            if (i + 1 >= a.size()) { err = "missing value for " + f; return false; }
            out = a[++i];
            return true;
        };
        auto ival = [&](int lo, int hi, int& out) {
            std::string s;
            if (!val(s)) return false;
            if (!to_int(s, lo, hi, out)) { err = "bad value for " + f + ": " + s; return false; }
            return true;
        };
        bool ok = true, matched = true;
        if (f == "-m" || f == "--model") ok = val(o.model);
        else if (f == "--host") ok = val(o.host);
        else if (f == "--port") ok = ival(1, 65535, o.port);
        else if (f == "-c" || f == "--ctx-size") ok = ival(256, 262144, o.n_ctx);
        else if (f == "-np" || f == "--parallel") {
            ok = ival(1, 64, o.n_parallel);
            if (ok && o.n_parallel != 1) { err = "-np must be 1: q4e serves one sequence"; ok = false; }
        } else if (f == "-t" || f == "--threads") ok = ival(1, 64, o.threads);
        else if (f == "-ub" || f == "--ubatch-size") ok = ival(1, 2048, o.ubatch);
        else if (f == "--alias") ok = val(o.alias);
        else if (f == "--api-key") ok = val(o.api_key);
        else if (f == "--cache-ram") ok = ival(0, 1 << 20, o.cache_ram);
        else if (f == "--chat-template-kwargs") ok = val(o.chat_kwargs);
        else if (f == "--spec-type") {
            ok = val(o.spec_type);
            if (ok && o.spec_type != "draft-mtp") { err = "--spec-type must be draft-mtp"; ok = false; }
        } else if (f == "--spec-draft-n-max") ok = ival(0, 2, o.spec_n);
        else if (f == "--moe-cache-mib") {
            ok = val(o.moe_cache);
            int v;
            if (ok && o.moe_cache != "auto" && !to_int(o.moe_cache, 0, 1 << 20, v)) { err = "bad value for --moe-cache-mib: " + o.moe_cache; ok = false; }
        } else if (f == "--dry-run") o.dry_run = true;
        else if (f == "--mock") o.mock = true;
        else if (f == "--path") {
            ok = val(o.path);
            if (ok && o.path != "fused" && o.path != "ref") { err = "--path must be fused or ref"; ok = false; }
        } else if (f == "--check") {
            ok = val(o.check);
            if (ok && o.check != "ref") { err = "--check must be ref"; ok = false; }
        } else matched = false;
        if (!matched) {
            for (const char* g : ignored_val)
                if (f == g) {
                    std::string v;
                    ok = val(v);
                    o.ignored.push_back(f + " " + v);
                    matched = true;
                }
            for (const char* g : ignored_flag)
                if (f == g) { o.ignored.push_back(f); matched = true; }
        }
        if (!matched) { err = "unknown argument: " + f; return false; }
        if (!ok) return false;
    }
    if (o.model.empty() && !o.mock) { err = "-m is required"; return false; }
    if (o.spec_n > 0 && o.spec_type.empty()) o.spec_type = "draft-mtp";
    if (!o.spec_type.empty() && !o.spec_n) o.spec_n = 1;  // drafts a step, fixed (1 beat 2 on chat text: DESIGN.md 14 job 39)
    return true;
}

static double mib(uint64_t b) { return b / 1048576.0; }

struct Groups { uint64_t dense = 0, trunk_experts = 0, mtp_experts = 0, token_embd = 0, ple = 0; };

static Groups group_sizes(const Gguf& g) {
    static const std::regex exps(R"(blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight)");
    Groups s;
    for (const auto& t : g.tensors) {
        std::smatch m;
        if (std::regex_match(t.name, m, exps)) (std::stoi(m[1].str()) < 40 ? s.trunk_experts : s.mtp_experts) += t.nbytes;
        else if (t.name == "token_embd.weight") s.token_embd += t.nbytes;
        else if (t.name == "per_layer_token_embd.weight") s.ple += t.nbytes;
        else s.dense += t.nbytes;
    }
    return s;
}

// Checks the file against the model q4e is built for. Prints one line per check; false if any fails.
static bool check_model(const Gguf& g, bool verbose) {
    bool ok = true;
    auto check = [&](bool pass, const std::string& what) {
        if (!pass || verbose) logf("check_model: %s %s", pass ? "ok  " : "FAIL", what.c_str());
        ok = ok && pass;
    };
    check(g.str("general.architecture") == "qwen4exp", "architecture = " + g.str("general.architecture"));
    check(g.tensors.size() == (size_t)kTensors, "tensors = " + std::to_string(g.tensors.size()) + " (want " + std::to_string(kTensors) + ")");
    std::map<std::string, int> counts;
    for (const auto& t : g.tensors) counts[qtype_info(t.type)->name]++;
    std::string have;
    for (const auto& [k, v] : counts) have += k + " " + std::to_string(v) + ", ";
    check(counts == kTypeCounts, "tensor types: " + have.substr(0, have.size() - 2));
    struct { const char* key; int64_t want; } hp[] = {
        {"qwen4exp.block_count", 41}, {"qwen4exp.embedding_length", 2048}, {"qwen4exp.expert_count", 256},
        {"qwen4exp.expert_used_count", 8}, {"qwen4exp.attention.head_count", 16}, {"qwen4exp.attention.head_count_kv", 2}};
    for (const auto& h : hp) {
        int64_t v = g.i64(h.key, -1);
        check(v == h.want, std::string(h.key) + " = " + std::to_string(v) + " (want " + std::to_string(h.want) + ")");
    }
    std::string tmpl = g.str("tokenizer.chat_template");
    std::string sha = sha256_hex(tmpl.data(), tmpl.size());
    check(sha == kTemplateSha, "chat template sha256 " + sha + " (" + std::to_string(tmpl.size()) + " bytes)");
    struct { const char* name; const char* type; int64_t ne0, ne1, ne2; } ts[] = {
        {"token_embd.weight", "Q5_K", 2048, 248320, 1}, {"output.weight", "Q6_K", 2048, 248320, 1},
        {"per_layer_token_embd.weight", "IQ4_NL", 128, 160003584, 1},
        {"blk.0.ffn_gate_exps.weight", "IQ4_XS", 2048, 512, 256}, {"blk.39.ffn_up_exps.weight", "IQ4_XS", 2048, 512, 256},
        {"blk.39.ffn_down_exps.weight", "Q4_K", 512, 2048, 256}, {"blk.40.ffn_down_exps.weight", "Q5_K", 512, 2048, 256}};
    for (const auto& t : ts) {
        const GgufTensor* p = g.get(t.name);
        bool pass = p && std::string(qtype_info(p->type)->name) == t.type && p->ne[0] == t.ne0 && p->ne[1] == t.ne1 && p->ne[2] == t.ne2;
        check(pass, std::string(t.name) + " " + t.type + " [" + std::to_string(t.ne0) + ", " + std::to_string(t.ne1) + ", " + std::to_string(t.ne2) + "]");
    }
    return ok;
}

struct Plan {
    struct Item { const char* kind; double mib; };
    std::vector<Item> vram, commit;
    double vram_total = 0, commit_total = 0;
    std::string cache_note;
};

// The VRAM and commit plan of PLAN.md §3.4. Until the CUDA build reads free VRAM, the expert cache is the
// --moe-cache-mib cap (or the plan's 5,500 MiB for auto).
static Plan make_plan(const Gguf& g, const Opts& o) {
    Groups s = group_sizes(g);
    int attn_layers = 0;
    if (const GgufValue* rl = g.val("qwen4exp.attention.recurrent_layers"))
        for (uint64_t k = 0; k < rl->arr_n; k++) attn_layers += rl->arr_i(k) == 0;
    double kv = mib((uint64_t)attn_layers * o.n_ctx * 2 /*K,V*/ * 2 /*heads*/ * 256 * 2 /*f16*/);
    double idx = mib((uint64_t)attn_layers * o.n_ctx * 128 * 2 + (uint64_t)attn_layers * (o.n_ctx / 4) * 128 * 2);
    double rec = 3 * mib(30ull * 32 * 128 * 128 * 4 + 30ull * 3 * 8192 * 4 + 9ull * 8192 * 4) + 3.4;  // three copies (MTP verify)
    double scratch = 32 + (o.ubatch >= 512 ? 600.0 * o.ubatch / 2048 : 150.0);
    Plan p;
    double cache = 5500;
    if (o.moe_cache == "auto") p.cache_note = "auto: the CUDA build sizes it from free VRAM; planned at 5500 MiB";
    else cache = atof(o.moe_cache.c_str()), p.cache_note = "--moe-cache-mib " + o.moe_cache;
    p.vram = {{"context", 300}, {"model", mib(s.dense)}, {"KV", kv}, {"indexer", idx}, {"recurrent", rec},
              {"compute", scratch}};
    if (!o.spec_type.empty()) p.vram.push_back({"mtp-experts", mib(s.mtp_experts)});  // all 256 blk.40 experts in VRAM
    p.vram.push_back({"moe-cache", cache});
    p.commit = {{"expert-slab", mib(s.trunk_experts + (o.spec_type.empty() ? s.mtp_experts : 0) + s.token_embd)}, {"transfer", 140},
                {"process", 900},
                {"prompt-cache", (double)o.cache_ram}};
    for (auto& i : p.vram) p.vram_total += i.mib;
    p.commit.push_back({"vram", p.vram_total});  // WDDM charges every cudaMalloc to the process commit in full (DESIGN.md §10)
    for (auto& i : p.commit) p.commit_total += i.mib;
    return p;
}

static void print_plan(const Plan& p, const Groups& s, bool buffer_lines) {
    for (const auto& i : p.vram) {
        if (buffer_lines) logf("q4e_load: CUDA0 %s buffer size = %.2f MiB (planned)", i.kind, i.mib);
        else logf("dry_run: vram   %-12s %9.2f MiB", i.kind, i.mib);
    }
    logf("q4e_load: vram planned %.0f MiB (%s)", p.vram_total, p.cache_note.c_str());
    if (buffer_lines) return;
    for (const auto& i : p.commit) logf("dry_run: commit %-12s %9.2f MiB", i.kind, i.mib);
    logf("dry_run: commit planned %.0f MiB (set the service's mem_mb above it); file-backed, no commit: PLE table %.0f MiB", p.commit_total, mib(s.ple));
}

static int check_model_cmd(const std::vector<std::string>& a) {
    std::string path;
    for (size_t i = 0; i < a.size(); i++)
        if ((a[i] == "-m" || a[i] == "--model") && i + 1 < a.size()) path = a[++i];
        else path = a[i];
    if (path.empty()) { logf("usage: q4e check-model -m FIRST_SHARD.gguf"); return 1; }
    Gguf g;
    std::string err;
    if (!g.open(path, err)) { logf("check_model: %s", err.c_str()); return 1; }
    Groups s = group_sizes(g);
    logf("check_model: %zu shards, %zu tensors, %.0f MiB mapped", g.paths.size(), g.tensors.size(), mib(g.mapped_bytes));
    logf("check_model: groups MiB: dense %.2f, trunk experts %.2f, mtp experts %.2f, token_embd %.2f, ple table %.2f",
         mib(s.dense), mib(s.trunk_experts), mib(s.mtp_experts), mib(s.token_embd), mib(s.ple));
    for (const auto& [k, v] : g.kv)
        if (k.rfind("qwen4exp.", 0) == 0 && v.type != V_ARR && v.type != V_STR)
            logf("check_model: %s = %s", k.c_str(), v.type == V_F32 || v.type == V_F64 ? std::to_string(v.f).c_str() : std::to_string(v.i).c_str());
    bool ok = check_model(g, true);
    logf("check_model: %s", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

static void json_error(httplib::Response& res, int code, const char* type, const std::string& msg) {
    res.status = code;
    res.set_content("{\"error\":{\"code\":" + std::to_string(code) + ",\"message\":\"" + msg + "\",\"type\":\"" + type + "\"}}",
                    "application/json; charset=utf-8");
}

static int serve(const Opts& o) {
    httplib::Server svr;
    std::atomic<bool> ready{false};
    std::string model_id = o.alias.empty() ? o.model : o.alias;
    svr.set_payload_max_length(4 << 20);
    svr.set_pre_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
        static const char* open_paths[] = {"/health", "/v1/health", "/models", "/v1/models"};  // no API key needed
        if (o.api_key.empty()) return httplib::Server::HandlerResponse::Unhandled;
        for (const char* p : open_paths)
            if (req.path == p) return httplib::Server::HandlerResponse::Unhandled;
        if (req.get_header_value("Authorization") == "Bearer " + o.api_key) return httplib::Server::HandlerResponse::Unhandled;
        json_error(res, 401, "authentication_error", "Invalid API Key");
        return httplib::Server::HandlerResponse::Handled;
    });
    auto health = [&](const httplib::Request&, httplib::Response& res) {
        if (ready) res.set_content("{\"status\":\"ok\"}", "application/json; charset=utf-8");
        else json_error(res, 503, "unavailable_error", "Loading model");
    };
    svr.Get("/health", health);
    svr.Get("/v1/health", health);
    ServerCfg cfg;
    cfg.model_id = model_id;
    cfg.model_path = o.model;
    cfg.cache_ram_mib = (size_t)o.cache_ram;
    cfg.cli_kwargs = nlohmann::ordered_json::parse(o.chat_kwargs, nullptr, false);
    if (!cfg.cli_kwargs.is_object()) { logf("error: --chat-template-kwargs must be a JSON object"); return 1; }
    Server gen(cfg);
    gen.routes(svr);
    svr.set_error_handler([](const httplib::Request&, httplib::Response& res) {
        if (res.status == 404) json_error(res, 404, "not_found_error", "File Not Found");
    });
    if (!svr.bind_to_port(o.host, o.port)) { logf("main: couldn't bind HTTP server socket, hostname: %s, port: %d", o.host.c_str(), o.port); return 1; }
    std::thread http([&] { svr.listen_after_bind(); });
    logf("main: HTTP server is listening, hostname: %s, port: %d, loading model", o.host.c_str(), o.port);
    if (const char* d = getenv("Q4E_TEST_LOAD_DELAY_MS")) Sleep((DWORD)atoi(d));  // test-only: makes the 503 window observable
    Gguf g;
    std::string err;
    if (!g.open(o.model, err) || !check_model(g, false)) {
        if (!err.empty()) logf("q4e_load: %s", err.c_str());
        logf("main: exiting due to model loading error");
        svr.stop();
        http.join();
        return 1;
    }
    Tokenizer tok;
    if (!tok.load(g, err)) { logf("q4e_load: tokenizer: %s", err.c_str()); svr.stop(); http.join(); return 1; }
    std::unique_ptr<EngineIface> eng;
    if (o.mock) eng.reset(mock_engine(&tok, o.n_ctx));
    else {
        print_plan(make_plan(g, o), group_sizes(g), true);
        eng.reset(engine_open(o.model, o.n_ctx, o.moe_cache == "auto" ? 1 << 20 : atoi(o.moe_cache.c_str()), err, o.ubatch,
                              o.spec_type.empty() ? 0 : o.spec_n));
        if (!eng) {
            logf("q4e_load: %s", err.c_str());
            logf("main: exiting due to model loading error");
            svr.stop();
            http.join();
            return 1;
        }
    }
    nlohmann::ordered_json info;  // /v1/models and /props (llama-server's values for the same file)
    long long n_params = 0, size = 0;
    for (const auto& t : g.tensors) {
        n_params += t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
        size += (long long)t.nbytes;
    }
    const std::string arch = g.str("general.architecture");
    std::string tmpl = g.str("tokenizer.chat_template");
    if (!tmpl.empty() && tmpl.back() == '\n') tmpl.pop_back();  // llama-server drops one trailing newline (Jinja's default)
    info["chat_template"] = tmpl;
    info["ftype"] = g.i64("general.file_type", -1) == 30 ? "IQ4_XS - 4.25 bpw" : "unknown";  // ponytail: the one file q4e serves
    info["n_params"] = n_params;
    info["size"] = size;
    info["n_ctx_train"] = g.i64(arch + ".context_length", 0);
    info["n_embd"] = g.i64(arch + ".embedding_length", 0);
    info["bos_id"] = g.i64("tokenizer.ggml.bos_token_id", 11);  // llama.cpp's BPE default when the file names none
    info["eos_id"] = g.i64("tokenizer.ggml.eos_token_id", 11);
    gen.attach(eng.get(), &tok, info);
    ready = true;
    logf("main: model loaded%s", o.mock ? " (mock engine)" : "");
    logf("main: server is listening on http://%s:%d - starting the main loop", o.host.c_str(), o.port);
    http.join();
    return 0;
}

int engine_main(const std::vector<std::string>& a);  // src/engine.cu

int main(int argc, char** argv) {
    std::vector<std::string> a(argv + 1, argv + argc);
    if (!a.empty() && a[0] == "check-model") return check_model_cmd({a.begin() + 1, a.end()});
    if (!a.empty() && (a[0] == "kld" || a[0] == "dump" || a[0] == "bench" || a[0] == "gemmtest" || a[0] == "resume" || a[0] == "ntcheck" || a[0] == "mtpbench" || a[0] == "predict")) return engine_main(a);
    Opts o;
    std::string err;
    if (!parse_args(a, o, err)) { logf("error: %s", err.c_str()); return 1; }
    if (!o.ignored.empty()) {
        std::string s;
        for (const auto& i : o.ignored) s += " " + i;
        logf("main: ignored llama.cpp flags:%s", s.c_str());
    }
    if (o.dry_run) {
        Gguf g;
        if (!g.open(o.model, err)) { logf("dry_run: %s", err.c_str()); return 1; }
        bool ok = check_model(g, false);
        print_plan(make_plan(g, o), group_sizes(g), false);
        logf("dry_run: n_ctx %d, ubatch %d, threads %d, spec %s n_max %d, path %s, model check %s", o.n_ctx, o.ubatch, o.threads,
             o.spec_type.empty() ? "off" : o.spec_type.c_str(), o.spec_n, o.path.c_str(), ok ? "ok" : "FAIL");
        return ok ? 0 : 1;
    }
    return serve(o);
}
