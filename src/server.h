// Generation routes (src/server.cpp). main.cpp owns the httplib server, /health and /v1/models.
#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "chat.h"
#include "engine.h"
#include "grammar.h"
#include "httplib.h"
#include "tok.h"

struct ServerCfg {
    std::string model_id, model_path;
    nlohmann::ordered_json cli_kwargs = nlohmann::ordered_json::object();  // --chat-template-kwargs
    bool enable_thinking = true;                                            // llama-server's default
    size_t cache_ram_mib = 2048;                                            // --cache-ram: prompt cache cap
};

struct Gen;
struct GenResult;

class Server {
public:
    explicit Server(ServerCfg cfg) : cfg_(std::move(cfg)) {}
    void routes(httplib::Server& svr);                  // before listen; they answer 503 until attach()
    // the model is loaded. info (main.cpp, from the GGUF): chat_template, ftype, n_params, size, n_ctx_train, n_embd,
    // bos_id, eos_id; for /v1/models and /props
    void attach(EngineIface* e, const Tokenizer* tok, nlohmann::ordered_json info);

private:
    struct Job;
    EngineIface* e_ = nullptr;
    const Tokenizer* tok_ = nullptr;
    std::atomic<bool> ready_{false};
    ServerCfg cfg_;
    nlohmann::ordered_json info_;
    std::string media_marker_;
    std::mutex mu_;                // one generation at a time
    // Prompt cache (PLAN.md 3.9): snapshots of the live sequence (after each prefill chunk and at each prompt end) and
    // host states of earlier sequences (a snapshot plus the KV rows below it), in one LRU within cfg_.cache_ram_mib.
    struct Snap {
        int pos = 0;
        bool end = false;           // taken at a prompt end (mid-prompt ones are dropped first)
        void* rec = nullptr;        // the engine's snap_bytes()
        void* kv = nullptr;         // host states: KV and indexer rows below pos
        size_t bytes = 0;
        uint64_t used = 0;
        std::vector<int32_t> toks;  // host states: the pos tokens it covers (the live sequence's are live_)
    };
    std::vector<int32_t> live_;     // the live sequence's last prompt (its KV rows back every live snapshot)
    std::vector<Snap> snaps_, hosts_;
    std::vector<void*> spare_;      // snapshot buffers to reuse (pinning a new one costs ~10 ms)
    uint64_t clock_ = 0;
    int restore(const std::vector<int32_t>& prompt);
    void snapshot(int pos, bool end);
    void release(Snap& s);
    void trim_cache();

    GenResult run(const std::vector<int32_t>& prompt, const Gen& g, const std::function<bool(const std::string&)>& on_text);
    void completion(const httplib::Request& req, httplib::Response& res, bool is_chat);
    nlohmann::ordered_json final_json(const Job& job, const GenResult& r);
    void log_request(const Job& job, const GenResult& r);
};

// --mock: a GPU-free engine that answers every prompt with a fixed reply (server tests).
EngineIface* mock_engine(const Tokenizer* tok, int n_ctx);
