// The engine as the server sees it (PLAN.md 3.9): one sequence, one token per step, plus prompt-cache snapshots.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

constexpr int kVocab = 248320;
constexpr int kTop = 64;  // candidates per step from step_top

struct EngineIface {
    virtual ~EngineIface() = default;
    virtual int n_ctx() const = 0;
    virtual void reset() = 0;                                // empty sequence
    virtual void step(int token, int pos, float* logits) = 0;  // logits: kVocab floats, or null (prompt tokens)
    // n prompt tokens at positions pos0.. without output (the CUDA engine batches them, PLAN.md 3.6). chunk_end(p):
    // called between its chunks with the position reached, where a snapshot may be taken.
    virtual void prefill(const int32_t* toks, int n, int pos0, const std::function<void(int)>& chunk_end = nullptr) {
        (void)chunk_end;
        for (int i = 0; i < n; i++) step(toks[i], pos0 + i, nullptr);
    }
    // Prompt cache. A snapshot is the recurrent state (GDN, conv, PLE history, MTP h_last) after the tokens consumed
    // so far. With the KV and indexer rows below its position (positional, so still in VRAM for the live sequence, or
    // copied out with kv_save for another one) it resumes the sequence there. Buffers come from host_alloc.
    virtual size_t snap_bytes() const = 0;
    virtual void snap_save(void* dst) = 0;
    virtual void snap_load(const void* src, const int32_t* toks, int n) = 0;  // toks: the n tokens it covers
    virtual size_t kv_bytes(int n) const = 0;
    virtual void kv_save(int n, void* dst) = 0;
    virtual void kv_load(int n, const void* src) = 0;
    virtual void* host_alloc(size_t bytes) { return malloc(bytes); }
    virtual void host_free(void* p) { free(p); }
    virtual std::string stats() { return ""; }                // cache hit line for the request log
    // The kTop largest logits of this step, descending (ties: lower id first); every other logit is <= top_logit[kTop-1].
    // logits() then gives all kVocab of them. The default works from step(); the CUDA engine selects on the GPU.
    virtual void step_top(int token, int pos, float* top_logit, int* top_id) {
        full_.resize(kVocab);
        step(token, pos, full_.data());
        std::vector<int> ix(kVocab);
        for (int i = 0; i < kVocab; i++) ix[i] = i;
        std::partial_sort(ix.begin(), ix.begin() + kTop, ix.end(),
                          [&](int a, int b) { return full_[a] > full_[b] || (full_[a] == full_[b] && a < b); });
        for (int i = 0; i < kTop; i++) top_logit[i] = full_[ix[i]], top_id[i] = ix[i];
    }
    virtual void logits(float* out) { memcpy(out, full_.data(), sizeof(float) * kVocab); }
    // MTP drafting (PLAN.md 3.8), when max_drafts() > 0. verify: toks[0] is the sampled token at pos, toks[1..nt-1] its
    // drafts; the kTop candidates of every column (nt rows of kTop), and logits_col(c) gives column c's full logits.
    // commit: the first n_keep columns' tokens are the sequence and `next` (sampled from column n_keep - 1) is at
    // pos + n_keep; returns up to max_d drafts for the positions after next.
    virtual int max_drafts() const { return 0; }  // 0: no MTP drafting
    virtual void verify(const int32_t* toks, int nt, int pos, float* top_logit, int* top_id) { (void)toks; (void)nt; (void)pos; (void)top_logit; (void)top_id; }
    virtual void logits_col(int c, float* out) { (void)c; logits(out); }
    virtual int commit(int n_keep, int next, int32_t* drafts, int max_d) { (void)n_keep; (void)next; (void)drafts; (void)max_d; return 0; }

protected:
    std::vector<float> full_;
};

// src/engine.cu. cache_mib: the expert cache cap (the engine also keeps 600 MiB of VRAM free); ubatch: prefill chunk
// (0: prompts run as decode steps).
// max_drafts: MTP drafts per step (0: none; --spec-draft-n-max).
EngineIface* engine_open(const std::string& model, int n_ctx, int cache_mib, std::string& err, int ubatch = 0, int max_drafts = 0);
