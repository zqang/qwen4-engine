// Matrix x vector for the GGUF weight types, one token (NT = 1), with q8_1 activations and dp4a integer dots, as
// llama.cpp's mmvq does. Element order per block is the order of src/quant.h (checked against ref/gguf.py), so a
// host emulation over the same q8_1 values reproduces these sums up to float accumulation order.
//
// Every type is split into 4 parts per block, one thread each: Q8_0 8 values per part, the 256-value types 64.
// A row is handled by TPR threads (4..128); a CTA has 128 threads, so 128/TPR rows. Optional expert indirection:
// grid.y = expert slot, weights at W + ids[slot] * expert_bytes, activation at act + slot * act_stride.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "quant.h"

// q8_1 activation vector, per 32 values: q int8, d = amax / 127 and s = sum of the original values, both rounded to
// f16 as llama.cpp's block_q8_1 stores them. mmvq's K-quant dots use d and the sum of q, not s.
struct Q8Act {
    int8_t* q;
    float* d;
    float* s;
};

template <int TYPE> struct QT;
template <> struct QT<T_Q8_0>   { static constexpr int QK = 32,  BYTES = 34;  };
template <> struct QT<T_Q4_K>   { static constexpr int QK = 256, BYTES = 144; };
template <> struct QT<T_Q5_K>   { static constexpr int QK = 256, BYTES = 176; };
template <> struct QT<T_Q6_K>   { static constexpr int QK = 256, BYTES = 210; };
template <> struct QT<T_IQ4_XS> { static constexpr int QK = 256, BYTES = 136; };

// Repacked layouts for the two 2-byte-aligned types (spike comparison): per row, nb blocks of quants (Q8_0 32 B,
// Q6_K ql|qh|scales 208 B), then nb halves of d. Lossless, 16-byte aligned rows.
template <int TYPE> struct RP;
template <> struct RP<T_Q8_0> { static constexpr int QBYTES = 32;  };
template <> struct RP<T_Q6_K> { static constexpr int QBYTES = 208; };

__device__ __forceinline__ float h2f(const uint8_t* p) { return __half2float(__ushort_as_half(*(const uint16_t*)p)); }
__device__ __forceinline__ int ld_i32_a2(const uint8_t* p) {
    const uint16_t* q = (const uint16_t*)p;
    return (int)((uint32_t)q[0] | ((uint32_t)q[1] << 16));
}

// 8 nibbles of v -> {low nibbles of bytes 0..3, high nibbles of bytes 0..3} looked up in the IQ4 table, as int8x4.
__device__ __forceinline__ int2 iq4_lookup(uint32_t v) {
    const uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;  // -127 .. 113
    const uint32_t idx = v & 0x77777777u, big = (v & 0x88888888u) >> 1;  // big: 4 in each nibble that is >= 8
    uint32_t t[2];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const uint32_t s = idx >> (16 * h);
        const uint32_t lo = __byte_perm(T0, T1, s), hi = __byte_perm(T2, T3, s);
        t[h] = __byte_perm(lo, hi, 0x3210u | ((big >> (16 * h)) & 0x4444u));
    }
    return make_int2((int)__byte_perm(t[0], t[1], 0x6420u), (int)__byte_perm(t[0], t[1], 0x7531u));
}

// 32 activation bytes (16-byte aligned) as 8 words in two 16-byte loads. A row's threads read their parts 64 bytes
// apart, so 4-byte loads cost one L1 wavefront per line per word: the matvecs were bound by that, not by DRAM.
__device__ __forceinline__ void ld_act32(const int8_t* a, int* w) {
    const int4 x = ((const int4*)a)[0], y = ((const int4*)a)[1];
    w[0] = x.x; w[1] = x.y; w[2] = x.z; w[3] = x.w; w[4] = y.x; w[5] = y.y; w[6] = y.z; w[7] = y.w;
}

// Part p (0..3) of one weight block, unpacked into registers once; dot() takes one column's activation of that
// block (aq: QK values, ad/as: QK/32 entries). A batched step (PLAN.md 3.3) unpacks a part once for all its columns;
// dot() keeps the arithmetic of the NT = 1 code, so every column's sums are the NT = 1 sums.
template <int TYPE> struct Part;

template <> struct Part<T_Q8_0> {
    int w0, w1, p;
    float d;
    __device__ __forceinline__ Part(const uint8_t* b, int p_) : w0(ld_i32_a2(b + 2 + 8 * p_)), w1(ld_i32_a2(b + 6 + 8 * p_)), p(p_), d(h2f(b)) {}
    __device__ __forceinline__ Part(const uint8_t* q, const uint8_t* dq, int p_) : p(p_), d(h2f(dq)) {  // repacked
        const int2 w = *(const int2*)(q + 8 * p_);
        w0 = w.x; w1 = w.y;
    }
    __device__ __forceinline__ float dot(const int8_t* aq, const float* ad, const float*) const {
        const int2 a = *(const int2*)(aq + 8 * p);  // activations 16-byte aligned (one wide load, not two)
        return d * ad[0] * (float)__dp4a(w1, a.y, __dp4a(w0, a.x, 0));
    }
};

// Q4_K and Q5_K: sub-blocks 2p (lo) and 2p + 1 (hi), 32 values each as unsigned ints in int8 lanes.
struct PartK4 {
    int lo[8], hi[8], sc0, m0, sc1, m1, p;
    float d, dmin;
    __device__ __forceinline__ void scales(const uint8_t* b, int p_) {
        k4_scale_min(b + 4, 2 * p_, sc0, m0);
        k4_scale_min(b + 4, 2 * p_ + 1, sc1, m1);
        p = p_; d = h2f(b); dmin = h2f(b + 2);
    }
    __device__ __forceinline__ float dot(const int8_t* aq, const float* ad, const float*) const {
        int alo[8], ahi[8];
        ld_act32(aq + 64 * p, alo);
        ld_act32(aq + 64 * p + 32, ahi);
        int slo = 0, shi = 0, ulo = 0, uhi = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            slo = __dp4a(lo[k], alo[k], slo);
            shi = __dp4a(hi[k], ahi[k], shi);
            ulo = __dp4a(0x01010101, alo[k], ulo);
            uhi = __dp4a(0x01010101, ahi[k], uhi);
        }
        return d * ((float)sc0 * ad[2 * p] * (float)slo + (float)sc1 * ad[2 * p + 1] * (float)shi) -
               dmin * ((float)m0 * ad[2 * p] * (float)ulo + (float)m1 * ad[2 * p + 1] * (float)uhi);
    }
};

template <> struct Part<T_Q4_K> : PartK4 {
    __device__ __forceinline__ Part(const uint8_t* b, int p_) {
        const int4* q = (const int4*)(b + 16 + 32 * p_);
        const int4 q0 = q[0], q1 = q[1];
        const int v[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int k = 0; k < 8; k++) { lo[k] = v[k] & 0x0F0F0F0F; hi[k] = (v[k] >> 4) & 0x0F0F0F0F; }
        scales(b, p_);
    }
};

template <> struct Part<T_Q5_K> : PartK4 {
    __device__ __forceinline__ Part(const uint8_t* b, int p_) {
        const int4* q = (const int4*)(b + 48 + 32 * p_);
        const int4* h = (const int4*)(b + 16);
        const int4 q0 = q[0], q1 = q[1], h0 = h[0], h1 = h[1];
        const int v[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
        const int hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            lo[k] = (v[k] & 0x0F0F0F0F) | (((hv[k] >> (2 * p_)) & 0x01010101) << 4);
            hi[k] = ((v[k] >> 4) & 0x0F0F0F0F) | (((hv[k] >> (2 * p_ + 1)) & 0x01010101) << 4);
        }
        scales(b, p_);
    }
};

// Q6_K part p: half h = p / 2, ql bytes h*64 + (p&1)*32: low nibbles are row r = 4h + (p&1), high nibbles r + 2;
// values - 32 as signed ints in int8 lanes.
template <> struct Part<T_Q6_K> {
    int lo[8], hi[8], sc[4], rlo, rhi;
    float d;
    __device__ __forceinline__ void init(const int* ql, const int* qh, const int8_t* scl, float d_, int p) {
        const int h = p >> 1, odd = p & 1;
        rlo = 4 * h + odd; rhi = rlo + 2;
#pragma unroll
        for (int k = 0; k < 8; k++) {
            lo[k] = (int)__vsubss4((ql[k] & 0x0F0F0F0F) | (((qh[k] >> (2 * odd)) & 0x03030303) << 4), 0x20202020);
            hi[k] = (int)__vsubss4(((ql[k] >> 4) & 0x0F0F0F0F) | (((qh[k] >> (2 * odd + 4)) & 0x03030303) << 4), 0x20202020);
        }
        sc[0] = scl[2 * rlo]; sc[1] = scl[2 * rlo + 1]; sc[2] = scl[2 * rhi]; sc[3] = scl[2 * rhi + 1];
        d = d_;
    }
    __device__ __forceinline__ Part(const uint8_t* b, int p) {
        const int h = p >> 1, odd = p & 1;
        int ql[8], qh[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            ql[k] = ld_i32_a2(b + h * 64 + odd * 32 + 4 * k);
            qh[k] = ld_i32_a2(b + 128 + h * 32 + 4 * k);
        }
        init(ql, qh, (const int8_t*)(b + 192), h2f(b + 208), p);
    }
    __device__ __forceinline__ Part(const uint8_t* q, const uint8_t* dq, int p) {  // repacked
        const int h = p >> 1, odd = p & 1;
        const int4* l4 = (const int4*)(q + h * 64 + odd * 32);
        const int4* h4 = (const int4*)(q + 128 + h * 32);
        const int4 l0 = l4[0], l1 = l4[1], g0 = h4[0], g1 = h4[1];
        const int ql[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const int qh[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
        init(ql, qh, (const int8_t*)(q + 192), h2f(dq), p);
    }
    __device__ __forceinline__ float dot(const int8_t* aq, const float* ad, const float*) const {
        int alo[8], ahi[8];
        ld_act32(aq + 32 * rlo, alo);
        ld_act32(aq + 32 * rhi, ahi);
        int s[4] = {0, 0, 0, 0};
#pragma unroll
        for (int k = 0; k < 8; k++) {
            s[k >> 2] = __dp4a(lo[k], alo[k], s[k >> 2]);
            s[2 + (k >> 2)] = __dp4a(hi[k], ahi[k], s[2 + (k >> 2)]);
        }
        return d * (ad[rlo] * ((float)sc[0] * (float)s[0] + (float)sc[1] * (float)s[1]) +
                    ad[rhi] * ((float)sc[2] * (float)s[2] + (float)sc[3] * (float)s[3]));
    }
};

template <> struct Part<T_IQ4_XS> {
    int2 w[8];  // sub-block 2p: w[0..3], 2p + 1: w[4..7]
    int ls[2], p;
    float d;
    __device__ __forceinline__ Part(const uint8_t* b, int p_) : p(p_), d(h2f(b)) {
        const uint2* q = (const uint2*)(b + 8 + 32 * p_);
        const uint2 q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
        const uint32_t v[8] = {q0.x, q0.y, q1.x, q1.y, q2.x, q2.y, q3.x, q3.y};
#pragma unroll
        for (int k = 0; k < 8; k++) w[k] = iq4_lookup(v[k]);
        const uint16_t sh = *(const uint16_t*)(b + 2);
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
            const int j = 2 * p_ + jj;
            ls[jj] = (((b[4 + j / 2] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4)) - 32;
        }
    }
    __device__ __forceinline__ float dot(const int8_t* aq, const float* ad, const float*) const {
        float r = 0.f;
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
            const int j = 2 * p + jj;
            int a[8];
            ld_act32(aq + 32 * j, a);
            int s = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s = __dp4a(w[4 * jj + k].x, a[k], s);
                s = __dp4a(w[4 * jj + k].y, a[4 + k], s);
            }
            r += (float)ls[jj] * ad[j] * (float)s;
        }
        return d * r;
    }
};

template <int TYPE>
__device__ __forceinline__ float dot_part(const uint8_t* b, int p, const int8_t* aq, const float* ad, const float* as) {
    return Part<TYPE>(b, p).dot(aq, ad, as);
}

template <int TPR>
__device__ __forceinline__ float row_reduce(float acc) {
    if constexpr (TPR <= 32) {
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o, TPR);
        return acc;
    } else {
        __shared__ float part[4];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = acc;
        __syncthreads();
        const int w0 = (threadIdx.x / TPR) * (TPR / 32);
        float s = 0.f;
        for (int w = 0; w < TPR / 32; w++) s += part[w0 + w];
        return s;
    }
}

// row_reduce for NT columns at once, each in the same order as row_reduce (NT = 1 is the same code path).
template <int TPR, int NT>
__device__ __forceinline__ void row_reduce_n(float* acc) {
    if constexpr (TPR <= 32) {
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], o, TPR);
    } else {
        __shared__ float part[NT][4];
#pragma unroll
        for (int j = 0; j < NT; j++) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], o);
            if ((threadIdx.x & 31) == 0) part[j][threadIdx.x >> 5] = acc[j];
        }
        __syncthreads();
        const int w0 = (threadIdx.x / TPR) * (TPR / 32);
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float s = 0.f;
            for (int w = 0; w < TPR / 32; w++) s += part[j][w0 + w];
            acc[j] = s;
        }
    }
}

struct MvArgs {
    const uint8_t* W;       // native: rows of nb blocks; repacked: rows of nb quant blocks, then the d table
    const uint8_t* Wd;      // repacked only: nrows x nb halves
    size_t row_bytes;       // native row bytes, or repacked quant bytes per row
    int nb, nrows;
    const int32_t* ids;     // expert ids per slot, or null
    size_t expert_bytes;    // bytes per expert (native) or quant bytes per expert (repacked)
    size_t expert_d;        // repacked: d entries per expert
    int act_stride;         // values between slots' activations (0: one shared activation)
    Q8Act a;
    float* y;               // y[slot * ystride + row]
    int ystride;            // 0: nrows
    float* hc_r;            // optional HC post (one slot, nrows == 2048): hc_r[s*2048 + row] += y * 2 sigmoid(hc_inject[s])
    const float* hc_inject;
    // NT > 1 columns (batched decode, PLAN.md 3.3): column j's activation at value offset j * acol, its output at
    // y + j * ycol, its HC post at hc_r + j * 8192 with hc_inject + j * 4. Each column's sums are the NT = 1 sums.
    int acol, ycol;
    // nseg > 0: up to 4 weights of the same type and nb in one launch (no slots, no ids, no HC post). Blocks
    // [sblk[s], sblk[s+1]) compute rows 0..srows[s]-1 of sW[s] into sy[s].
    int nseg;
    const uint8_t* sW[4];
    float* sy[4];
    int srows[4], sblk[5], sycol[4];  // sycol: segment output column stride (NT > 1)
};

template <int TYPE, int TPR, bool REPACK, int NT = 1>
__global__ void __launch_bounds__(128) k_mv(MvArgs m) {
    constexpr int QK = QT<TYPE>::QK;
    // Locals, never writes to m and constant indices only: either would move the whole MvArgs to local memory.
    const uint8_t* W = m.W;
    float* y = m.y;
    int nrows = m.nrows, bx = blockIdx.x, ycol = m.ycol;
    if (m.nseg) {
        int base = 0;
#pragma unroll
        for (int k = 0; k < 4; k++)
            if (k < m.nseg && bx >= m.sblk[k]) { W = m.sW[k]; y = m.sy[k]; nrows = m.srows[k]; base = m.sblk[k]; ycol = m.sycol[k]; }
        bx -= base;
    }
    const int t = threadIdx.x % TPR, row = bx * (128 / TPR) + threadIdx.x / TPR, slot = blockIdx.y;
    const int e = m.ids ? m.ids[slot] : 0;
    const int8_t* aq = m.a.q + (size_t)slot * m.act_stride;
    const float* ad = m.a.d + (size_t)slot * m.act_stride / 32;
    float acc[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j] = 0.f;
    if (row < nrows) {
        if constexpr (!REPACK) {
            const float* as = m.a.s + (size_t)slot * m.act_stride / 32;
            const uint8_t* wr = W + (size_t)e * m.expert_bytes + (size_t)row * m.row_bytes;
            for (int i = t; i < m.nb * 4; i += TPR) {
                const int b = i >> 2;
                const Part<TYPE> w(wr + (size_t)b * QT<TYPE>::BYTES, i & 3);
#pragma unroll
                for (int j = 0; j < NT; j++)
                    acc[j] += w.dot(aq + j * m.acol + b * QK, ad + (j * m.acol + b * QK) / 32, as + (j * m.acol + b * QK) / 32);
            }
        } else {
            const uint8_t* wr = W + (size_t)e * m.expert_bytes + (size_t)row * m.row_bytes;
            const uint8_t* wd = m.Wd + ((size_t)e * m.expert_d + (size_t)row * m.nb) * 2;
            for (int i = t; i < m.nb * 4; i += TPR) {
                const int b = i >> 2;
                const Part<TYPE> w(wr + (size_t)b * RP<TYPE>::QBYTES, wd + 2 * b, i & 3);
#pragma unroll
                for (int j = 0; j < NT; j++) acc[j] += w.dot(aq + j * m.acol + b * QK, ad + (j * m.acol + b * QK) / 32, nullptr);
            }
        }
    }
    row_reduce_n<TPR, NT>(acc);
    if (t == 0 && row < nrows)
#pragma unroll
        for (int j = 0; j < NT; j++) {
            y[(size_t)j * ycol + (size_t)slot * (m.ystride ? m.ystride : nrows) + row] = acc[j];
            if (m.hc_r)  // k_hc_combine's arithmetic
                for (int s = 0; s < 4; s++)
                    m.hc_r[j * 8192 + s * 2048 + row] += acc[j] * (2.f * (1.f / (1.f + expf(-m.hc_inject[j * 4 + s]))));
        }
}

// x (n floats, n % 32 == 0) -> q8_1; one warp per 32 values.
__global__ void k_quant_q8_1(const float* x, Q8Act a, int n) {
    const int blk = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (blk * 32 >= n) return;
    const float xi = x[blk * 32 + lane];
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = amax / 127.f;
    a.q[blk * 32 + lane] = amax == 0.f ? 0 : (int8_t)roundf(xi / d);
    if (lane == 0) { a.d[blk] = __half2float(__float2half(d)); a.s[blk] = __half2float(__float2half(sum)); }
}

// Threads per row: enough parts for one pass where the row is short, at most 128.
inline int mv_tpr(int nb) {
    int t = 4;
    while (t < 128 && t < nb * 4) t *= 2;
    return t;
}

template <int TYPE, bool REPACK, int NT>
inline bool mv_launch_nt(const MvArgs& m, int tpr, dim3 grid, cudaStream_t st) {
    switch (tpr) {  // the TPRs of the decode's dense weights (nb 8: 32; nb 16: 64; nb 32 or more: 128)
    case 32:  k_mv<TYPE, 32, REPACK, NT><<<grid, 128, 0, st>>>(m); return true;
    case 64:  k_mv<TYPE, 64, REPACK, NT><<<grid, 128, 0, st>>>(m); return true;
    case 128: k_mv<TYPE, 128, REPACK, NT><<<grid, 128, 0, st>>>(m); return true;
    default:  return false;
    }
}

template <int TYPE, bool REPACK>
inline void mv_launch(const MvArgs& m, int slots, cudaStream_t st, int nt = 1) {
    const int tpr = mv_tpr(m.nb);
    const dim3 grid((unsigned)((m.nrows + 128 / tpr - 1) / (128 / tpr)), (unsigned)slots);
    if (nt > 1) {
        const bool ok = nt == 2 ? mv_launch_nt<TYPE, REPACK, 2>(m, tpr, grid, st)
                      : nt == 3 ? mv_launch_nt<TYPE, REPACK, 3>(m, tpr, grid, st)
                                : mv_launch_nt<TYPE, REPACK, 4>(m, tpr, grid, st);
        if (!ok) { fprintf(stderr, "q4e: no NT=%d matvec for TPR %d\n", nt, tpr); exit(1); }
        return;
    }
    switch (tpr) {
    case 4:   k_mv<TYPE, 4, REPACK><<<grid, 128, 0, st>>>(m); break;
    case 8:   k_mv<TYPE, 8, REPACK><<<grid, 128, 0, st>>>(m); break;
    case 16:  k_mv<TYPE, 16, REPACK><<<grid, 128, 0, st>>>(m); break;
    case 32:  k_mv<TYPE, 32, REPACK><<<grid, 128, 0, st>>>(m); break;
    case 64:  k_mv<TYPE, 64, REPACK><<<grid, 128, 0, st>>>(m); break;
    default:  k_mv<TYPE, 128, REPACK><<<grid, 128, 0, st>>>(m); break;
    }
}
