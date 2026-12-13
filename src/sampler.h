// Host sampler: llama.cpp b13171's default chain (common/sampling.cpp common_sampler_init, src/llama-sampling.cpp):
//   penalties -> top_k -> top_p -> min_p -> temperature -> dist (greedy when temperature == 0)
// DRY, typical, XTC and top-n-sigma are off in llama-server's defaults and are not offered. The distribution is
// llama.cpp's; the random stream is not (PLAN.md §3.9).
// ponytail: full-vocab host path (partial sort of 248,320 logits, ~1 ms); the GPU candidate path comes in M2.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <random>
#include <unordered_map>
#include <vector>

struct SampleParams {
    int top_k = 20;           // GGUF default (general.sampling.top_k)
    float top_p = 0.95f;      // GGUF default
    float min_p = 0.05f;      // llama.cpp default
    float temp = 1.0f;        // GGUF default
    int penalty_last_n = 64;  // llama.cpp default; < 0 = the whole history
    float repeat = 1.0f, freq = 0.0f, present = 0.0f;
    int min_keep = 0;
    uint32_t seed = 0xFFFFFFFFu;  // LLAMA_DEFAULT_SEED: random
};

class Sampler {
public:
    explicit Sampler(const SampleParams& p) : p_(p), rng_(p.seed == 0xFFFFFFFFu ? std::random_device{}() : p.seed) {}

    // Every token the sequence consumed, prompt included (server-context.cpp init_sampler accepts the prompt).
    void accept(int tok) {
        if (p_.penalty_last_n == 0) return;
        prev_.push_back(tok);
        count_[tok]++;
        if (p_.penalty_last_n > 0 && (int)prev_.size() > p_.penalty_last_n) {
            auto it = count_.find(prev_.front());
            if (--it->second == 0) count_.erase(it);
            prev_.pop_front();
        }
    }

    // One token from full logits. `allowed` (optional, n_vocab bytes) masks tokens to -inf first (grammar resample).
    int sample(const float* logits, int n_vocab, const uint8_t* allowed = nullptr) {
        c_.resize(n_vocab);
        for (int i = 0; i < n_vocab; i++) c_[i] = {allowed && !allowed[i] ? -INFINITY : logits[i], i, 0.f};
        size_ = n_vocab;
        sorted_ = false;
        penalties();
        return finish();
    }

    // The same pick from the vocabulary's top n logits (the engine's GPU candidates; every other logit is <= floor).
    // Exact when top_k is in [1, n] and, after penalties, at least top_k candidates are still >= floor (penalties only
    // lower logits). Otherwise -1: the caller samples from the full logits.
    int sample_cand(const float* logit, const int* id, int n, float floor) {
        if (p_.top_k <= 0 || p_.top_k > n) return -1;
        const bool pen = !(p_.penalty_last_n == 0 || (p_.repeat == 1.0f && p_.freq == 0.0f && p_.present == 0.0f));
        c_.resize(n);
        int above = 0;
        for (int i = 0; i < n; i++) {
            float l = logit[i];
            if (pen) {
                auto it = count_.find(id[i]);
                if (it != count_.end()) {
                    l = l <= 0 ? l * p_.repeat : l / p_.repeat;
                    l -= float(it->second) * p_.freq + float(it->second > 0) * p_.present;
                }
            }
            c_[i] = {l, id[i], 0.f};
            above += l >= floor;
        }
        if (above < p_.top_k) return -1;
        size_ = n;
        sorted_ = false;
        return finish();
    }

private:
    int finish() {
        top_k();
        top_p();
        min_p();
        if (p_.temp <= 0.0f) {  // greedy (temp == 0) or temp_impl's argmax-only then dist (temp < 0): the same pick
            size_t best = 0;
            for (size_t i = 1; i < size_; i++)
                if (c_[i].logit > c_[best].logit) best = i;
            return c_[best].id;
        }
        for (size_t i = 0; i < size_; i++) c_[i].logit /= p_.temp;
        return dist();
    }

    struct Cand { float logit; int id; float p; };
    SampleParams p_;
    std::mt19937 rng_;
    std::deque<int> prev_;
    std::unordered_map<int, int> count_;
    std::vector<Cand> c_;
    size_t size_ = 0;
    bool sorted_ = false;

    static bool desc(const Cand& a, const Cand& b) { return a.logit > b.logit; }
    void sort_prefix(size_t k) {
        std::partial_sort(c_.begin(), c_.begin() + k, c_.begin() + size_, desc);
        sorted_ = true;
    }

    void penalties() {  // llama_sampler_penalties_apply; candidates are still id-indexed here
        if (p_.penalty_last_n == 0 || (p_.repeat == 1.0f && p_.freq == 0.0f && p_.present == 0.0f)) return;
        for (const auto& [id, n] : count_) {
            float& l = c_[id].logit;
            l = l <= 0 ? l * p_.repeat : l / p_.repeat;
            l -= float(n) * p_.freq + float(n > 0) * p_.present;
        }
    }
    void top_k() {
        if (p_.top_k <= 0) return;
        size_t k = std::min<size_t>(p_.top_k, size_);
        if (!sorted_) sort_prefix(k);
        size_ = k;
    }
    void softmax() {
        float mx = c_[0].logit;
        for (size_t i = 1; i < size_; i++) mx = std::max(mx, c_[i].logit);
        float sum = 0.f;
        for (size_t i = 0; i < size_; i++) sum += c_[i].p = expf(c_[i].logit - mx);
        for (size_t i = 0; i < size_; i++) c_[i].p /= sum;
    }
    void top_p() {
        if (p_.top_p >= 1.0f) return;
        softmax();
        if (!sorted_) sort_prefix(size_);
        float cum = 0.f;
        size_t last = size_;
        for (size_t i = 0; i < size_; i++) {
            cum += c_[i].p;
            if (cum >= p_.top_p && i + 1 >= (size_t)p_.min_keep) { last = i + 1; break; }
        }
        size_ = last;
    }
    void min_p() {
        if (p_.min_p <= 0.0f || !size_) return;
        if (!sorted_) {  // unsorted path: keep order, filter by logit
            float mx = -INFINITY;
            for (size_t i = 0; i < size_; i++) mx = std::max(mx, c_[i].logit);
            const float lo = mx + logf(p_.min_p);
            size_t n = 0;
            for (size_t i = 0; i < size_; i++)
                if (c_[i].logit >= lo) n++;
            if (n && n >= (size_t)p_.min_keep) {
                size_t j = 0;
                for (size_t i = 0; i < size_; i++)
                    if (c_[i].logit >= lo) c_[j++] = c_[i];
                size_ = j;
                return;
            }
            sort_prefix(size_);
        }
        const float lo = c_[0].logit + logf(p_.min_p);
        size_t i = 1;
        for (; i < size_; i++)
            if (c_[i].logit < lo && i >= (size_t)p_.min_keep) break;
        size_ = i;
    }
    int dist() {  // llama_sampler_dist_apply: one pass over unnormalized probabilities, double sums
        if (size_ == 1) return c_[0].id;
        float mx = c_[0].logit;
        for (size_t i = 1; i < size_; i++) mx = std::max(mx, c_[i].logit);
        double sum = 0.0;
        for (size_t i = 0; i < size_; i++) sum += c_[i].p = expf(c_[i].logit - mx);
        const double target = sum * std::uniform_real_distribution<double>(0.0, 1.0)(rng_);
        double run = 0.0;
        for (size_t i = 0; i < size_; i++)
            if ((run += c_[i].p) >= target) return c_[i].id;
        return c_[size_ - 1].id;
    }
};
