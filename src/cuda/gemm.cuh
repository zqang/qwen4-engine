// Prefill GEMM (PLAN.md 3.6): Y[m][n] = sum_k X[m][k] * W[n][k] for many tokens at once. X is f16 [rows][ldx], W
// GGUF rows of any type quant.h decodes, Y f32. k_gemm2 (used): tiles of BM (128 or 64) tokens x 128 rows x 32 k,
// 256 threads (2 x 4 warps), two stages: the X tile of step s + 1 comes by cp.async and the raw W bytes into registers
// before the WMMA of step s, and are decoded to f16 in shared memory after it (quant.h's arithmetic, the same f16
// values as dq32). The accumulation runs over k in steps of 16 in order, as in k_gemm, so both give the same bits.
// GLU mode (Yh set): a block takes 64 gate rows and the 64 matching up rows (at up_off bytes), and writes
// f16(silu(gate) * up) [rows][N / 2] (the rounding of llama.cpp's swiglu output to the next GEMM's f16 input).
// k_gemm: the first version (64 x 64 x 128 tiles, no pipelining), kept for gemmtest's bit-exact check.
// ponytail: no int8 mma (llama.cpp's MMQ).
//
// Groups (MoE): grid.z = group g, rows grp[g].x .. grp[g].x + grp[g].y - 1 of the pair list. Token row of list entry
// i = xidx[i] (or i), output row = i; weights wptr[g] + woff (or W). One launch covers many experts; blocks past a
// group's row count exit at once.
// XM = 1 (MoE down): the X row is silu(Xs[row][k]) * Xs[row][K + k] (gate | up, f32, row stride ldx floats), the
// rounding of llama.cpp's swiglu output to the f16 GEMM input.
#pragma once
#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <mma.h>
#include <stddef.h>
#include <stdint.h>

#include "quant.h"

struct GemmArgs {
    const __half* X;
    int ldx;
    const int* xidx;             // token row per list entry, or null
    const float* Xs;             // XM = 1 input
    const uint8_t* W;            // one weight (no groups)
    const uint8_t* const* wptr;  // per group, or null
    size_t woff, row_bytes;
    int type, N, K;              // K % 32 == 0 (k_gemm: K % 128 == 0)
    float* Y;
    int ldy;
    const int2* grp;             // per group {first row, rows}, or null: one group of M rows
    int M;
    ptrdiff_t up_off;            // GLU: bytes from a gate row to its up row
    __half* Yh;                  // GLU output, or null
};

constexpr int GT_M = 64, GT_N = 64, GT_K = 128, GT_PAD = 8;

// Sub-block j (32 values) of one row -> f16, in quant.h's arithmetic.
__device__ __forceinline__ void dq32(int type, const uint8_t* row, int j, __half* out) {
    float y[32];
    switch (type) {
    case T_Q8_0: {
        const uint8_t* b = row + (size_t)j * 34;
        const float d = f16_f32(ld16(b));
        for (int i = 0; i < 32; i++) y[i] = (float)(int8_t)b[2 + i] * d;
        break;
    }
    case T_Q4_K:
    case T_Q5_K: {
        const bool q5 = type == T_Q5_K;
        const uint8_t* b = row + (size_t)(j >> 3) * (q5 ? 176 : 144);
        const int s = j & 7;
        const float d = f16_f32(ld16(b)), dmin = f16_f32(ld16(b + 2));
        int sc, m;
        k4_scale_min(b + 4, s, sc, m);
        const float dl = d * (float)sc, ml = dmin * (float)m;
        const uint8_t* q = b + (q5 ? 48 : 16) + (s / 2) * 32;
        const int sh = (s & 1) * 4;
        for (int i = 0; i < 32; i++) {
            int v = (q[i] >> sh) & 15;
            if (q5) v |= ((b[16 + i] >> s) & 1) << 4;
            y[i] = dl * (float)v - ml;
        }
        break;
    }
    case T_Q6_K: {
        const uint8_t* b = row + (size_t)(j >> 3) * 210;
        const int r = j & 7, h = r / 4, rr = r % 4;
        const uint8_t *ql = b, *qh = b + 128;
        const int8_t* sc = (const int8_t*)(b + 192);
        const float d = f16_f32(ld16(b + 208));
        for (int i = 0; i < 32; i++) {
            const int lo = (ql[h * 64 + (rr & 1) * 32 + i] >> (4 * (rr >> 1))) & 15;
            const int hi = (qh[h * 32 + i] >> (2 * rr)) & 3;
            y[i] = (d * (float)sc[(r * 32 + i) / 16]) * (float)((int8_t)(lo | (hi << 4)) - 32);
        }
        break;
    }
    case T_IQ4_XS: {
        const uint8_t* b = row + (size_t)(j >> 3) * 136;
        const int s = j & 7;
        const float d = f16_f32(ld16(b));
        const uint16_t sh = ld16(b + 2);
        const int ls = ((b[4 + s / 2] >> (4 * (s & 1))) & 15) | (((sh >> (2 * s)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        const uint8_t* q = b + 8 + 16 * s;
        for (int i = 0; i < 16; i++) {
            y[i] = dl * iq4_kvalue(q[i] & 15);
            y[16 + i] = dl * iq4_kvalue(q[i] >> 4);
        }
        break;
    }
    case T_F32:
        for (int i = 0; i < 32; i++) y[i] = ((const float*)row)[j * 32 + i];
        break;
    case T_F16:
        for (int i = 0; i < 32; i++) y[i] = f16_f32(ld16(row + 2 * (j * 32 + i)));
        break;
    case T_BF16:
        for (int i = 0; i < 32; i++) y[i] = bf16_f32(ld16(row + 2 * (j * 32 + i)));
        break;
    default:
        for (int i = 0; i < 32; i++) y[i] = 0.f;
    }
    __align__(16) __half h[32];
    for (int i = 0; i < 32; i++) h[i] = __float2half(y[i]);
    const uint4* s4 = (const uint4*)h;
    uint4* o4 = (uint4*)out;
    for (int i = 0; i < 4; i++) o4[i] = s4[i];
}

template <int XM>
__global__ void __launch_bounds__(128) k_gemm(GemmArgs g) {
    using namespace nvcuda;
    __shared__ __align__(32) __half xs[GT_M][GT_K + GT_PAD];
    __shared__ __align__(32) __half ws[GT_N][GT_K + GT_PAD];
    const int grp = blockIdx.z, t = threadIdx.x, warp = t >> 5;
    const int2 gi = g.grp ? g.grp[grp] : make_int2(0, g.M);
    const int r0 = gi.x, cnt = gi.y;
    const int m0 = blockIdx.y * GT_M, n0 = blockIdx.x * GT_N;
    if (m0 >= cnt) return;
    const uint8_t* W = g.wptr ? g.wptr[grp] + g.woff : g.W;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) wmma::fill_fragment(c[i][j], 0.f);
    const int wm = (warp & 1) * 32, wn = (warp >> 1) * 32;
    for (int k0 = 0; k0 < g.K; k0 += GT_K) {
        // X tile: 64 rows x 128 halves, 16 bytes per load, 8 per thread
        for (int i = t; i < GT_M * GT_K / 8; i += 128) {
            const int r = i / (GT_K / 8), c8 = i % (GT_K / 8), m = m0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m < cnt) {
                const int e = r0 + m, row = g.xidx ? g.xidx[e] : e;
                if (XM == 0) v = *(const uint4*)(g.X + (size_t)row * g.ldx + k0 + c8 * 8);
                else {
                    const float* gp = g.Xs + (size_t)row * g.ldx + k0 + c8 * 8;
                    __align__(16) __half h[8];
                    for (int q = 0; q < 8; q++) {
                        const float x = gp[q];
                        h[q] = __float2half(x / (1.f + expf(-x)) * gp[g.K + q]);
                    }
                    v = *(const uint4*)h;
                }
            }
            *(uint4*)&xs[r][c8 * 8] = v;
        }
        // W tile: 64 rows x 4 sub-blocks
        for (int i = t; i < GT_N * (GT_K / 32); i += 128) {
            const int r = i / (GT_K / 32), sb = i % (GT_K / 32), n = n0 + r;
            if (n < g.N) dq32(g.type, W + (size_t)n * g.row_bytes, k0 / 32 + sb, &ws[r][sb * 32]);
            else {
                uint4* o4 = (uint4*)&ws[r][sb * 32];
                for (int q = 0; q < 4; q++) o4[q] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        for (int kk = 0; kk < GT_K; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
            for (int i = 0; i < 2; i++) wmma::load_matrix_sync(a[i], &xs[wm + 16 * i][kk], GT_K + GT_PAD);
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], &ws[wn + 16 * j][kk], GT_K + GT_PAD);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
    // through shared memory (the tiles are free now) to Y with edge checks
    float* st = (float*)&xs[0][0];  // 64 x 68 floats fit in xs + ws
    constexpr int LDS = GT_N + 4;
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) wmma::store_matrix_sync(st + (wm + 16 * i) * LDS + wn + 16 * j, c[i][j], LDS, wmma::mem_row_major);
    __syncthreads();
    for (int i = t; i < GT_M * GT_N; i += 128) {
        const int r = i / GT_N, c = i % GT_N, m = m0 + r, n = n0 + c;
        if (m < cnt && n < g.N) g.Y[(size_t)(r0 + m) * g.ldy + n] = st[r * LDS + c];
    }
}

// W bytes of one thread's 16 values (row, half hb of sub-block j) for k_gemm2, loaded before the WMMA of the step.
struct WRaw {
    uint4 a, b, c, d;
};

__device__ __forceinline__ uint4 ld8x16(const uint8_t* p) {  // 16 bytes at a 2-byte aligned address
    const uint16_t* q = (const uint16_t*)p;
    return make_uint4(q[0] | (uint32_t)q[1] << 16, q[2] | (uint32_t)q[3] << 16, q[4] | (uint32_t)q[5] << 16, q[6] | (uint32_t)q[7] << 16);
}

__device__ __forceinline__ void wfetch(int type, const uint8_t* row, int j, int hb, WRaw& w) {
    switch (type) {
    case T_Q8_0: {
        const uint8_t* b = row + (size_t)j * 34;
        w.a.x = *(const uint16_t*)b;
        w.b = ld8x16(b + 2 + 16 * hb);
        break;
    }
    case T_Q4_K: {
        const uint8_t* b = row + (size_t)(j >> 3) * 144;
        w.a = *(const uint4*)b;
        w.b = *(const uint4*)(b + 16 + ((j & 7) >> 1) * 32 + 16 * hb);
        break;
    }
    case T_Q5_K: {
        const uint8_t* b = row + (size_t)(j >> 3) * 176;
        w.a = *(const uint4*)b;
        w.c = *(const uint4*)(b + 16 + 16 * hb);
        w.b = *(const uint4*)(b + 48 + ((j & 7) >> 1) * 32 + 16 * hb);
        break;
    }
    case T_Q6_K: {
        const uint8_t* b = row + (size_t)(j >> 3) * 210;
        const int r = j & 7, h = r / 4, rr = r % 4;
        w.b = ld8x16(b + h * 64 + (rr & 1) * 32 + 16 * hb);
        w.c = ld8x16(b + 128 + h * 32 + 16 * hb);
        w.a.x = b[192 + 2 * r + hb];
        w.a.y = *(const uint16_t*)(b + 208);
        break;
    }
    case T_IQ4_XS: {
        const uint8_t* b = row + (size_t)(j >> 3) * 136;
        const uint2 h = *(const uint2*)b, q0 = *(const uint2*)(b + 8 + 16 * (j & 7)), q1 = *(const uint2*)(b + 16 + 16 * (j & 7));
        w.a.x = h.x;
        w.a.y = h.y;
        w.b = make_uint4(q0.x, q0.y, q1.x, q1.y);
        break;
    }
    case T_F32: {
        const uint4* p = (const uint4*)(row + 4 * (32 * (size_t)j + 16 * hb));
        w.a = p[0]; w.b = p[1]; w.c = p[2]; w.d = p[3];
        break;
    }
    default: {  // F16, BF16
        const uint4* p = (const uint4*)(row + 2 * (32 * (size_t)j + 16 * hb));
        w.a = p[0]; w.b = p[1];
    }
    }
}

__device__ __forceinline__ uint32_t wword(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
// byte e of word, plus 2^23, as a float: (float)byte = this - 8388608 (exact)
__device__ __forceinline__ float wmag(uint32_t word, int e) { return __int_as_float(__byte_perm(word, 0x4B000000u, 0x7540 | e)); }
__device__ __forceinline__ int wbyte(const uint4& a, int i) {  // byte i of the 12 K-quant scale bytes (a.y, a.z, a.w)
    const uint32_t w = i < 4 ? a.y : i < 8 ? a.z : a.w;
    return (w >> (8 * (i & 3))) & 255;
}

// The 16 values to f16 (out: 16 halves, 16-byte aligned); dq32's arithmetic per value.
__device__ __forceinline__ void wdecode(int type, const WRaw& w, int j, int hb, __half* out) {
    float y[16];
    switch (type) {
    case T_Q8_0: {
        const float d = f16_f32((uint16_t)w.a.x);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint32_t v = wword(w.b, q) ^ 0x80808080u;  // byte + 128
#pragma unroll
            for (int e = 0; e < 4; e++) y[4 * q + e] = (wmag(v, e) - 8388736.f) * d;
        }
        break;
    }
    case T_Q4_K:
    case T_Q5_K: {
        const int s = j & 7, sh = (s & 1) * 4;
        const float d = f16_f32((uint16_t)w.a.x), dmin = f16_f32((uint16_t)(w.a.x >> 16));
        int sc, m;
        if (s < 4) { sc = wbyte(w.a, s) & 63; m = wbyte(w.a, s + 4) & 63; }
        else { sc = (wbyte(w.a, s + 4) & 0xF) | ((wbyte(w.a, s - 4) >> 6) << 4); m = (wbyte(w.a, s + 4) >> 4) | ((wbyte(w.a, s) >> 6) << 4); }
        const float dl = d * (float)sc, ml = dmin * (float)m;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t v = (wword(w.b, q) >> sh) & 0x0F0F0F0Fu;
            if (type == T_Q5_K) v |= ((wword(w.c, q) >> s) & 0x01010101u) << 4;
#pragma unroll
            for (int e = 0; e < 4; e++) y[4 * q + e] = dl * (wmag(v, e) - 8388608.f) - ml;
        }
        break;
    }
    case T_Q6_K: {
        const int rr = (j & 7) % 4;
        const float dsc = f16_f32((uint16_t)w.a.y) * (float)(int8_t)w.a.x;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint32_t v = ((wword(w.b, q) >> (4 * (rr >> 1))) & 0x0F0F0F0Fu) | (((wword(w.c, q) >> (2 * rr)) & 0x03030303u) << 4);
#pragma unroll
            for (int e = 0; e < 4; e++) y[4 * q + e] = dsc * (wmag(v, e) - 8388640.f);  // (float)(q6 - 32)
        }
        break;
    }
    case T_IQ4_XS: {
        const int s = j & 7;
        const float d = f16_f32((uint16_t)w.a.x);
        const int ls = ((((w.a.y >> (8 * (s / 2))) & 255) >> (4 * (s & 1))) & 15) | ((((w.a.x >> 16) >> (2 * s)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint32_t n = (wword(w.b, q) >> (4 * hb)) & 0x0F0F0F0Fu, x = n & 0x07070707u, t = x | (x >> 4);
            const uint32_t sel = (t & 0xFF) | ((t >> 8) & 0xFF00), mask = ((n >> 3) & 0x01010101u) * 0xFF;
            // kvalues_iq4nl + 128, bytes 0..15
            const uint32_t v = (__byte_perm(0xA6998D81u, 0xF1D9C5B5u, sel) & mask) | (__byte_perm(0x3F2D1801u, 0x766A5D4Fu, sel) & ~mask);
#pragma unroll
            for (int e = 0; e < 4; e++) y[4 * q + e] = dl * (wmag(v, e) - 8388736.f);
        }
        break;
    }
    case T_F32:
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const uint4 v = q == 0 ? w.a : q == 1 ? w.b : q == 2 ? w.c : w.d;
            y[4 * q] = __uint_as_float(v.x); y[4 * q + 1] = __uint_as_float(v.y); y[4 * q + 2] = __uint_as_float(v.z); y[4 * q + 3] = __uint_as_float(v.w);
        }
        break;
    default:  // F16, BF16
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint32_t v = wword(i < 4 ? w.a : w.b, i & 3);
            y[2 * i] = type == T_F16 ? f16_f32((uint16_t)v) : bf16_f32((uint16_t)v);
            y[2 * i + 1] = type == T_F16 ? f16_f32((uint16_t)(v >> 16)) : bf16_f32((uint16_t)(v >> 16));
        }
    }
    __half2 h[8];
#pragma unroll
    for (int i = 0; i < 8; i++) h[i] = __floats2half2_rn(y[2 * i], y[2 * i + 1]);
    ((uint4*)out)[0] = *(const uint4*)&h[0];
    ((uint4*)out)[1] = *(const uint4*)&h[4];
}

template <int BM, bool GLU>
__global__ void __launch_bounds__(256) k_gemm2(GemmArgs g) {
    using namespace nvcuda;
    constexpr int BN = 128, BK = 32, LD = BK + 8, WM = BM / 2, FM = WM / 16, XR = BM * 4 / 256;
    __shared__ __align__(32) __half xs[2][BM][LD];
    __shared__ __align__(32) __half ws[2][BN][LD];
    const int grp = blockIdx.z, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int2 gi = g.grp ? g.grp[grp] : make_int2(0, g.M);
    const int r0 = gi.x, cnt = gi.y, m0 = blockIdx.y * BM;
    if (m0 >= cnt) return;
    const int NO = GLU ? g.N / 2 : g.N, n0 = blockIdx.x * (GLU ? BN / 2 : BN);
    const uint8_t* W = g.wptr ? g.wptr[grp] + g.woff : g.W;
    const int wr = t >> 1, hb = t & 1, nr = GLU ? n0 + (wr & 63) : n0 + wr;
    const bool wv = nr < NO;
    const uint8_t* wrow = W + (GLU && wr >= 64 ? g.up_off : 0) + (size_t)nr * g.row_bytes;
    const __half* xrow[XR];
    bool xok[XR];
#pragma unroll
    for (int q = 0; q < XR; q++) {
        const int m = m0 + ((t + 256 * q) >> 2);
        xok[q] = m < cnt;
        const int e = r0 + (xok[q] ? m : 0);
        xrow[q] = g.X + (size_t)(g.xidx ? g.xidx[e] : e) * g.ldx + ((t + 256 * q) & 3) * 8;
    }
    auto load_x = [&](int s, int buf) {
#pragma unroll
        for (int q = 0; q < XR; q++) {
            const int i = t + 256 * q;
            __pipeline_memcpy_async(&xs[buf][i >> 2][(i & 3) * 8], xrow[q] + s * BK, 16, xok[q] ? 0 : 16);
        }
        __pipeline_commit();
    };
    auto store_w = [&](int s, int buf, const WRaw& raw) {
        if (wv) wdecode(g.type, raw, s, hb, &ws[buf][wr][16 * hb]);
        else ((uint4*)&ws[buf][wr][16 * hb])[0] = ((uint4*)&ws[buf][wr][16 * hb])[1] = make_uint4(0, 0, 0, 0);
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[FM][2];
#pragma unroll
    for (int i = 0; i < FM; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) wmma::fill_fragment(c[i][j], 0.f);
    const int wm = (warp & 1) * WM, wn = warp >> 1;
    const int ns = g.K / BK;
    WRaw raw{};
    if (wv) wfetch(g.type, wrow, 0, hb, raw);
    load_x(0, 0);
    store_w(0, 0, raw);
    for (int s = 0; s < ns; s++) {
        const int buf = s & 1;
        __pipeline_wait_prior(0);
        __syncthreads();  // stage buf is complete; everyone is done with stage buf ^ 1
        if (s + 1 < ns) {
            if (wv) wfetch(g.type, wrow, s + 1, hb, raw);
            load_x(s + 1, buf ^ 1);
        }
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[FM];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < FM; i++) wmma::load_matrix_sync(a[i], &xs[buf][wm + 16 * i][kk], LD);
#pragma unroll
            for (int j = 0; j < 2; j++) wmma::load_matrix_sync(b[j], &ws[buf][GLU ? 64 * j + 16 * wn : 32 * wn + 16 * j][kk], LD);
#pragma unroll
            for (int i = 0; i < FM; i++)
#pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
        if (s + 1 < ns) store_w(s + 1, buf ^ 1, raw);
    }
    __syncthreads();
    float* stg = (float*)&xs[0][0][0] + warp * 256;  // a warp's 16 x 16 staging tile (8 KB of xs in all)
#pragma unroll
    for (int i = 0; i < FM; i++) {
#pragma unroll
        for (int j = 0; j < (GLU ? 1 : 2); j++) {
            if (GLU) {
#pragma unroll
                for (int e = 0; e < c[i][0].num_elements; e++) {
                    const float x = c[i][0].x[e];
                    c[i][0].x[e] = x / (1.f + expf(-x)) * c[i][1].x[e];
                }
            }
            wmma::store_matrix_sync(stg, c[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int m = m0 + wm + 16 * i + e / 16, n = GLU ? n0 + 16 * wn + e % 16 : n0 + 32 * wn + 16 * j + e % 16;
                if (m < cnt && n < NO) {
                    if (GLU) g.Yh[(size_t)(r0 + m) * g.ldy + n] = __float2half(stg[e]);
                    else g.Y[(size_t)(r0 + m) * g.ldy + n] = stg[e];
                }
            }
            __syncwarp();
        }
    }
}

// rows_max: the largest group's row count (or M); ngroups: grid.z. Yh set: GLU mode (N = gate + up rows).
inline void gemm(const GemmArgs& g, int rows_max, int ngroups, cudaStream_t st) {
    if (rows_max <= 0 || ngroups <= 0) return;
    const bool glu = g.Yh != nullptr, big = !g.grp && rows_max > 64;
    const int bm = big ? 128 : 64;
    const dim3 grid((unsigned)(glu ? (g.N / 2 + 63) / 64 : (g.N + 127) / 128), (unsigned)((rows_max + bm - 1) / bm), (unsigned)ngroups);
    if (big) {
        if (glu) k_gemm2<128, true><<<grid, 256, 0, st>>>(g);
        else k_gemm2<128, false><<<grid, 256, 0, st>>>(g);
    } else {
        if (glu) k_gemm2<64, true><<<grid, 256, 0, st>>>(g);
        else k_gemm2<64, false><<<grid, 256, 0, st>>>(g);
    }
}

// The first kernel, for gemmtest's bit-exact check of k_gemm2.
inline void gemm1(const GemmArgs& g, int rows_max, int ngroups, cudaStream_t st, bool silu_x = false) {
    if (rows_max <= 0 || ngroups <= 0) return;
    const dim3 grid((unsigned)((g.N + GT_N - 1) / GT_N), (unsigned)((rows_max + GT_M - 1) / GT_M), (unsigned)ngroups);
    if (silu_x) k_gemm<1><<<grid, 128, 0, st>>>(g);
    else k_gemm<0><<<grid, 128, 0, st>>>(g);
}
