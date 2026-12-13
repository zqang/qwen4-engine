// llama-perplexity's .kld log-prob packing (tools/perplexity/perplexity.cpp 72-106, 1736-1776), shared by q4e's kld
// mode and refdump so one comparator (ref/kld.py) reads both.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

inline int kld_nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

// One scored token: f32 scale, f32 min log-prob, then n_vocab uint16 over [max(min, max - 16), max] (+ padding).
inline void kld_pack(int n_vocab, const float* logits, uint16_t* log_prob) {
    float max_logit = logits[0], min_logit = logits[0];
    for (int i = 1; i < n_vocab; ++i) { max_logit = std::max(max_logit, logits[i]); min_logit = std::min(min_logit, logits[i]); }
    min_logit = std::max(min_logit, max_logit - 16);
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = (float)log(sum_exp);  // perplexity.cpp converts implicitly
    const float min_log_prob = min_logit - max_logit - log_sum_exp;
    const float scale = (max_logit - min_logit) / 65535.f;
    float* d = (float*)log_prob;
    d[0] = scale;
    d[1] = min_log_prob;
    log_prob += 4;
    if (scale) {
        const float inv_scale = 1 / scale;
        for (int i = 0; i < n_vocab; ++i) log_prob[i] = logits[i] > min_logit ? kld_nearest_int(inv_scale * (logits[i] - min_logit)) : 0;
    } else {
        memset(log_prob, 0, n_vocab * sizeof(uint16_t));
    }
}

inline int kld_row_u16(int n_vocab) { return 2 * ((n_vocab + 1) / 2) + 4; }

inline void kld_header(FILE* f, int n_ctx, int n_vocab, int n_chunk, const int32_t* tokens) {
    fwrite("_logits_", 1, 8, f);
    fwrite(&n_ctx, 4, 1, f);
    fwrite(&n_vocab, 4, 1, f);
    fwrite(&n_chunk, 4, 1, f);
    fwrite(tokens, 4, (size_t)n_chunk * n_ctx, f);
}
