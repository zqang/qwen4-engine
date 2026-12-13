// GGUF block formats used by the Qwen4 file, decoded to f32. Shared by host code (cl) and CUDA kernels (nvcc), so
// the GPU decodes a block with the same operations, in the same order, as the host check. ref/gguf.py (the vendored
// gguf-py quants) is the spec: every expression here keeps its rounding order (no FMA contraction in either).
#pragma once
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define Q4E_HD __host__ __device__ __forceinline__
#else
#define Q4E_HD inline
#endif

enum GgmlType : int { T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ4_NL = 20,
                      T_IQ4_XS = 23, T_BF16 = 30 };

Q4E_HD uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }

Q4E_HD float bits_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

// Exact IEEE half -> float, subnormals included.
Q4E_HD float f16_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0) {
        if (m == 0) return bits_f32(s);
        e = 113;
        while (!(m & 0x400u)) { m <<= 1; e--; }
        return bits_f32(s | (e << 23) | ((m & 0x3ffu) << 13));
    }
    if (e == 31) return bits_f32(s | 0x7f800000u | (m << 13));
    return bits_f32(s | ((e + 112) << 23) | (m << 13));
}

Q4E_HD float bf16_f32(uint16_t h) { return bits_f32((uint32_t)h << 16); }

// Q4_K / Q5_K 6-bit scale and min of sub-block j (ggml get_scale_min_k4).
Q4E_HD void k4_scale_min(const uint8_t* q, int j, int& sc, int& m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

Q4E_HD float iq4_kvalue(int i) {
    const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return (float)kv[i];
}

// One block -> 32 (Q8_0, IQ4_NL) or 256 (K and XS types) floats.
Q4E_HD void dq_q8_0(const uint8_t* b, float* y) {
    float d = f16_f32(ld16(b));
    for (int i = 0; i < 32; i++) y[i] = (float)(int8_t)b[2 + i] * d;
}

Q4E_HD void dq_q4_k(const uint8_t* b, float* y) {
    float d = f16_f32(ld16(b)), dmin = f16_f32(ld16(b + 2));
    const uint8_t *sc6 = b + 4, *qs = b + 16;
    for (int j = 0; j < 8; j++) {
        int sc, m;
        k4_scale_min(sc6, j, sc, m);
        float dl = d * (float)sc, ml = dmin * (float)m;
        const uint8_t* q = qs + (j / 2) * 32;
        int sh = (j & 1) * 4;
        for (int i = 0; i < 32; i++) y[j * 32 + i] = dl * (float)((q[i] >> sh) & 15) - ml;
    }
}

Q4E_HD void dq_q5_k(const uint8_t* b, float* y) {
    float d = f16_f32(ld16(b)), dmin = f16_f32(ld16(b + 2));
    const uint8_t *sc6 = b + 4, *qh = b + 16, *qs = b + 48;
    for (int j = 0; j < 8; j++) {
        int sc, m;
        k4_scale_min(sc6, j, sc, m);
        float dl = d * (float)sc, ml = dmin * (float)m;
        const uint8_t* q = qs + (j / 2) * 32;
        int sh = (j & 1) * 4;
        for (int i = 0; i < 32; i++)
            y[j * 32 + i] = dl * (float)(((q[i] >> sh) & 15) | (((qh[i] >> j) & 1) << 4)) - ml;
    }
}

Q4E_HD void dq_q6_k(const uint8_t* b, float* y) {
    const uint8_t *ql = b, *qh = b + 128;
    const int8_t* sc = (const int8_t*)(b + 192);
    float d = f16_f32(ld16(b + 208));
    for (int e = 0; e < 256; e++) {
        int r = e / 32, i = e % 32, h = r / 4, rr = r % 4;
        int lo = (ql[h * 64 + (rr & 1) * 32 + i] >> (4 * (rr >> 1))) & 15;
        int hi = (qh[h * 32 + i] >> (2 * rr)) & 3;
        y[e] = (d * (float)sc[e / 16]) * (float)((int8_t)(lo | (hi << 4)) - 32);
    }
}

Q4E_HD void dq_iq4_nl(const uint8_t* b, float* y) {
    float d = f16_f32(ld16(b));
    for (int i = 0; i < 16; i++) {
        y[i] = d * iq4_kvalue(b[2 + i] & 15);
        y[16 + i] = d * iq4_kvalue(b[2 + i] >> 4);
    }
}

Q4E_HD void dq_iq4_xs(const uint8_t* b, float* y) {
    float d = f16_f32(ld16(b));
    uint16_t sh = ld16(b + 2);
    const uint8_t *sl = b + 4, *qs = b + 8;
    for (int j = 0; j < 8; j++) {
        int ls = ((sl[j / 2] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint8_t* q = qs + 16 * j;
        for (int i = 0; i < 16; i++) {
            y[32 * j + i] = dl * iq4_kvalue(q[i] & 15);
            y[32 * j + 16 + i] = dl * iq4_kvalue(q[i] >> 4);
        }
    }
}

// n values (a whole number of blocks) of one row. False for a type this file does not decode.
Q4E_HD bool dequant_row(int type, const uint8_t* src, float* y, int64_t n) {
    switch (type) {
    case T_F32: memcpy(y, src, (size_t)n * 4); return true;
    case T_F16: for (int64_t i = 0; i < n; i++) y[i] = f16_f32(ld16(src + 2 * i)); return true;
    case T_BF16: for (int64_t i = 0; i < n; i++) y[i] = bf16_f32(ld16(src + 2 * i)); return true;
    case T_Q8_0: for (int64_t i = 0; i < n / 32; i++) dq_q8_0(src + 34 * i, y + 32 * i); return true;
    case T_IQ4_NL: for (int64_t i = 0; i < n / 32; i++) dq_iq4_nl(src + 18 * i, y + 32 * i); return true;
    case T_Q4_K: for (int64_t i = 0; i < n / 256; i++) dq_q4_k(src + 144 * i, y + 256 * i); return true;
    case T_Q5_K: for (int64_t i = 0; i < n / 256; i++) dq_q5_k(src + 176 * i, y + 256 * i); return true;
    case T_Q6_K: for (int64_t i = 0; i < n / 256; i++) dq_q6_k(src + 210 * i, y + 256 * i); return true;
    case T_IQ4_XS: for (int64_t i = 0; i < n / 256; i++) dq_iq4_xs(src + 136 * i, y + 256 * i); return true;
    }
    return false;
}
