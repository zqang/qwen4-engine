// q4e engine. M1: one simple kernel per op of PLAN.md 3.1, matvecs over quantized weights with q8_1 activations as
// llama.cpp's mmvq does, one token per step (teacher-forced decode). M2a (in progress): each step is one CUDA graph
// (pos and token read from a device StepState), trunk experts come from a VRAM LRU cache filled from the pinned slab
// (k_router + k_xfill, PLAN.md 3.5); token_embd and the MTP experts stay zero-copy.
//   q4e kld  -m MODEL --base BASE.kld --out OUT.kld [--mtp-out MTP.kld]   llama-perplexity-format log-probs
//   q4e dump -m MODEL --tokens T.i32 --dump REGEX --dump-dir DIR [--feed DIR] [--logits OUT.f32] [--mtp]
// --feed DIR (a refdump dump of the same tokens) replaces the residual at every layer start with llama.cpp's own
// (hc_init, l_last-(il-1), h_nextn), so an error in one layer does not hide behind an earlier one (PLAN.md 4.3).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <regex>
#include <string>
#include <map>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_pipeline.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include "cuda/gemm.cuh"
#include "cuda/matvec.cuh"
#include "gguf.h"
#include "engine.h"
#include "kld.h"
#include "log.h"

#define CK(x)                                                                                        \
    do {                                                                                             \
        cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                     \
            logf("q4e: CUDA error %s at %s:%d", cudaGetErrorString(e_), __FILE__, __LINE__);         \
            exit(1);                                                                                 \
        }                                                                                            \
    } while (0)

namespace {

constexpr int D = 2048, HC = 4, R8 = HC * D, NL = 40, NEXP = 256, TOPK = 8, FF = 512, NVOCAB = 248320;
constexpr int GK = 16, GV = 32, GS = 128;              // GDN: k heads, v heads, head size
constexpr int NH = 16, NKV = 2, HD = 256, NROT = 64;   // attention
constexpr float EPS = 1e-6f;
constexpr int PLE_EOS = 248044, PLE_HEADS = 16, PLE_DIM = 128;
constexpr int IDX_H = 4, IDX_D = 128, QSA_POOL = 4, QSA_TOPK = 512;  // QSA indexer: heads, head size, pool, picked pools
constexpr int QSA_DENSE_MAX = QSA_POOL * QSA_TOPK + QSA_POOL - 1;    // 2051: up to here every pool is picked
// Trunk expert slot (PLAN.md 3.2): gate IQ4_XS | up IQ4_XS | down Q4_K, the same layout in the slab and the VRAM cache.
constexpr size_t SLOT = 1703936, UP_OFF = 557056, DOWN_OFF = 1114112;

// Batched decode (PLAN.md 3.3): a step runs NT <= NTMAX consecutive tokens ("columns"); every per-token buffer holds
// NTMAX columns (q8_1 activations QCOL values apart), and each column's arithmetic is the NT = 1 arithmetic.
constexpr int NTMAX = 4, QCOL = 16384;
// Written by the host before each step, copied to the device by the step's first node. Recurrent states (GDN, conv,
// PLE history) keep 1 or 3 copies: rot = 0 writes the state after the last column into copy cur; rot = 1 (MTP verify)
// writes the state after column j into copy (cur + 1 + j) % 3, and the host moves cur to the accepted column's copy.
struct StepState { int pos, tok, nt, cur, rot, pad; int toks[NTMAX]; };

// f(std::integral_constant<int, nt>) for nt in 1..NTMAX: the NT template kernels from the step's run-time column count.
template <class F> void nt_dispatch(int nt, F&& f) {
    switch (nt) {
    case 1: f(std::integral_constant<int, 1>{}); break;
    case 2: f(std::integral_constant<int, 2>{}); break;
    case 3: f(std::integral_constant<int, 3>{}); break;
    default: f(std::integral_constant<int, 4>{}); break;
    }
}

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// ------------------------------------------------------------------------------------------------- kernels
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.f + expf(-x)); }

// Sum (or max) over the block; every thread gets the result. blockDim.x is a multiple of 32, at most 1024.
__device__ float block_reduce(float v, bool is_max) {
    __shared__ float sh[32];
    for (int o = 16; o; o >>= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, u) : v + u;
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    v = l < nw ? sh[l] : (is_max ? -INFINITY : 0.f);
    for (int o = 16; o; o >>= 1) {
        const float u = __shfl_xor_sync(0xffffffffu, v, o);
        v = is_max ? fmaxf(v, u) : v + u;
    }
    return v;
}

// y[r][i] = x[r][i] * rsqrt(mean_r(x^2) + eps) * w[(r*n + i) % wn] * post; one block per row. In place is fine.
__global__ void k_rms(const float* x, const float* w, int wn, float* y, int n, float eps, float post) {
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = y + (size_t)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_reduce(s, false);
    const float sc = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] * sc;
        if (w) v *= w[((size_t)blockIdx.x * n + i) % wn];
        yr[i] = v * post;
    }
}

// q8_1 of one value by a warp that holds 32 consecutive values (k_quant_q8_1's arithmetic, so results are equal).
__device__ __forceinline__ void q8_store(float xi, Q8Act a, int idx) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = amax / 127.f;
    a.q[idx] = amax == 0.f ? 0 : (int8_t)roundf(xi / d);
    if ((idx & 31) == 0) { a.d[idx >> 5] = __half2float(__float2half(d)); a.s[idx >> 5] = __half2float(__float2half(sum)); }
}

// k_rms, plus the q8_1 of y (blockDim and n multiples of 32).
__global__ void k_rms_q8(const float* x, const float* w, int wn, float* y, int n, float eps, float post, Q8Act a) {
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = y + (size_t)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
    s = block_reduce(s, false);
    const float sc = rsqrtf(s / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] * sc;
        if (w) v *= w[((size_t)blockIdx.x * n + i) % wn];
        v *= post;
        yr[i] = v;
        q8_store(v, a, blockIdx.x * n + i);
    }
}

// The first half of an HC mix in one kernel (k_rms_q8 + the Q8_0 hc_down matvec [R8 -> rows]): every block takes the
// 4 stream RMS scales of R and the q8_1 of xn = R * scale * w into shared memory and writes its 128-value slice of
// xn; then 4 rows of the matvec, 64 threads per row. 256 threads, grid (rows + 3) / 4, at least R8 / 128 blocks;
// blockIdx.z: the column (its hc_down rows come from L2 for the columns after the first).
__global__ void __launch_bounds__(256) k_hc_down_rms(const float* R, const float* w, const uint8_t* W, size_t row_bytes, int rows,
                                                     float* xn, float* y) {
    const int z = blockIdx.z;  // column (batched decode): R and xn by R8, y by 512
    R += z * R8; xn += z * R8; y += z * 512;
    __shared__ __align__(16) int8_t q[R8];
    __shared__ float qd[R8 / 32], ssq[8][1], part[8];
    const int t = threadIdx.x, lane = t & 31, wp = t >> 5;
    // Thread t owns q8_1 block t (32 consecutive values, stream t / 64) in registers: no shuffles in the quantization.
    static_assert(R8 / 32 == 256 && D / 32 == 64, "one q8_1 block per thread");
    float v[32];
    const float4* r4 = (const float4*)(R + t * 32);
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const float4 f = r4[k];
        v[4 * k] = f.x; v[4 * k + 1] = f.y; v[4 * k + 2] = f.z; v[4 * k + 3] = f.w;
    }
    float sq = 0.f;
#pragma unroll
    for (int k = 0; k < 32; k++) sq += v[k] * v[k];
    for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    if (lane == 0) ssq[wp][0] = sq;  // warps 2s and 2s+1 hold stream s
    __syncthreads();
    const float sc = rsqrtf((ssq[(t >> 6) * 2][0] + ssq[(t >> 6) * 2 + 1][0]) / D + EPS);
    const float4* w4 = (const float4*)(w + t * 32);
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        const float4 f = w4[k];
        v[4 * k] *= sc * f.x; v[4 * k + 1] *= sc * f.y; v[4 * k + 2] *= sc * f.z; v[4 * k + 3] *= sc * f.w;
    }
#pragma unroll
    for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(v[k]));
    const float d = amax / 127.f;
    int qw[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        uint32_t u = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) u |= (uint32_t)(uint8_t)(amax == 0.f ? 0 : (int8_t)roundf(v[4 * k + j] / d)) << (8 * j);
        qw[k] = (int)u;
    }
    int4* q4 = (int4*)(q + t * 32);
    q4[0] = make_int4(qw[0], qw[1], qw[2], qw[3]);
    q4[1] = make_int4(qw[4], qw[5], qw[6], qw[7]);
    qd[t] = __half2float(__float2half(d));
    if ((t >> 2) == (int)blockIdx.x) {
        float4* x4 = (float4*)(xn + t * 32);
#pragma unroll
        for (int k = 0; k < 8; k++) x4[k] = make_float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
    }
    __syncthreads();
    const int r = blockIdx.x * 4 + (t >> 6), p0 = t & 63;
    float acc = 0.f;
    if (r < rows)
        for (int i = p0; i < (R8 / 32) * 4; i += 64) {
            const int b = i >> 2;
            acc += dot_part<T_Q8_0>(W + (size_t)r * row_bytes + (size_t)b * 34, i & 3, q + b * 32, qd + b, nullptr);
        }
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) part[wp] = acc;
    __syncthreads();
    if ((t & 63) == 0 && r < rows) y[r] = part[wp] + part[wp + 1];
}

// The second half of an HC mix in one kernel (k_hc_lo + hc_up matvec + k_hc_mixed, same arithmetic): lo = silu(y / 4)
// and its q8_1 in shared memory, inject = y[256..] / 4 (block 0); then the hc_up rows (Q6_K [256 -> 8192], one block per
// row, 4 threads per row with k_mv's TPR = 4 reduction, so gate is bit-equal) of 32 channels for all 4 streams; then
// mixed = mean over streams of xn * sigmoid(gate) and its q8_1. 512 threads, grid D / 32.
__global__ void __launch_bounds__(512) k_hc_up_mix(const uint8_t* W, size_t row_bytes, const float* y, int n_all, const float* xn,
                                                   float* inject, float* gate, float* mixed, Q8Act a) {
    const int z = blockIdx.z;  // column: y by 512, inject by HC, xn and gate by R8, mixed by D, the q8_1 by QCOL
    y += z * 512; inject += z * HC; xn += z * R8; gate += z * R8; mixed += z * D;
    a.q += z * QCOL; a.d += z * QCOL / 32; a.s += z * QCOL / 32;
    __shared__ __align__(16) int8_t lq[256];
    __shared__ float ld[8], ls[8], g[HC][32];
    const int t = threadIdx.x;
    if (t < 256) {
        const float v = silu_f(y[t] * 0.25f);
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = amax / 127.f;
        lq[t] = amax == 0.f ? 0 : (int8_t)roundf(v / d);
        if ((t & 31) == 0) { ld[t >> 5] = __half2float(__float2half(d)); ls[t >> 5] = __half2float(__float2half(sum)); }
    } else if (blockIdx.x == 0 && t < n_all) inject[t - 256] = y[t] * 0.25f;
    __syncthreads();
    const int r = t >> 2, p = t & 3, sidx = r >> 5, c = blockIdx.x * 32 + (r & 31);
    float acc = dot_part<T_Q6_K>(W + (size_t)(sidx * D + c) * row_bytes, p, lq, ld, ls);
    acc = row_reduce<4>(acc);
    if (p == 0) { g[sidx][r & 31] = acc; gate[sidx * D + c] = acc; }
    __syncthreads();
    if (t < 32) {
        const int i = blockIdx.x * 32 + t;
        float sm = 0.f;
        for (int h = 0; h < HC; h++) sm += xn[h * D + i] * sigm(g[h][t]);
        mixed[i] = sm * 0.25f;
        q8_store(sm * 0.25f, a, i);
    }
}

// nblk blocks of one GGUF type -> f32 (one thread per block).
__global__ void k_dequant(int type, const uint8_t* src, int blk_bytes, int qk, float* y, int nblk) {  // blockIdx.z: column
    src += (size_t)blockIdx.z * nblk * blk_bytes;
    y += (size_t)blockIdx.z * nblk * qk;
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < nblk) dequant_row(type, src + (size_t)b * blk_bytes, y + (size_t)b * qk, qk);
}

// Step start: token_embd row of st->toks[column] (Q5_K, zero-copy) -> x and the 4 residual streams; LRU clock + 1.
// 256 threads, block per column.
__global__ void k_embed(const StepState* st, const uint8_t* emb, size_t row_bytes, float* x, float* r, uint32_t* clock) {
    __shared__ float xs[D];
    const int z = blockIdx.x;
    x += z * D;
    r += z * R8;
    if (threadIdx.x < D / 256) dequant_row(T_Q5_K, emb + (size_t)st->toks[z] * row_bytes + threadIdx.x * 176, xs + threadIdx.x * 256, 256);
    if (clock && threadIdx.x == 0 && z == 0) (*clock)++;
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        x[i] = xs[i];
        for (int s = 0; s < HC; s++) r[s * D + i] = xs[i];
    }
}

// Float-weight matvec (F32, F16, BF16) with f32 activations, one warp per row (llama.cpp mmvf keeps f32 src1).
// W2 (optional, same type, cols and row bytes): rows2 more rows into y2, in the same launch.
// NT columns: x by xcol, y by ycol, y2 by y2col; each weight row is read once for all columns.
template <int NT>
__global__ void k_mvf(const uint8_t* W, int type, size_t row_bytes, int cols, int rows, const float* x, float* y,
                      const uint8_t* W2, float* y2, int rows2, int xcol, int ycol, int y2col) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= rows + (W2 ? rows2 : 0)) return;
    if (row >= rows) { W = W2; y = y2; ycol = y2col; row -= rows; }
    const uint8_t* wr = W + (size_t)row * row_bytes;
    float acc[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j] = 0.f;
    for (int c = lane; c < cols; c += 32) {
        const float w = type == T_F32 ? ((const float*)wr)[c] : type == T_BF16 ? bf16_f32(((const uint16_t*)wr)[c])
                                                                                : f16_f32(((const uint16_t*)wr)[c]);
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j] += w * x[j * xcol + c];
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int o = 16; o; o >>= 1) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], o);
        if (lane == 0) y[j * ycol + row] = acc[j];
    }
}

// HC: lo_inj / 4 -> silu(rows 0..n_lo-1) and inject (the rest).
__global__ void k_hc_lo(const float* y, int n_lo, int n_all, float* lo, float* inject, Q8Act a) {  // n_lo % 32 == 0
    const int i = threadIdx.x;
    if (i < n_lo) {
        const float v = silu_f(y[i] * 0.25f);
        lo[i] = v;
        q8_store(v, a, i);
    } else if (i < n_all) inject[i - n_lo] = y[i] * 0.25f;
}

__global__ void k_hc_mixed(const float* xn, const float* gate, float* mixed, Q8Act a) {  // grid D / 256; also q8_1(mixed)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    float s = 0.f;
    for (int h = 0; h < HC; h++) s += xn[h * D + i] * sigm(gate[h * D + i]);
    mixed[i] = s * 0.25f;
    q8_store(s * 0.25f, a, i);
}

__global__ void k_hc_combine(float* r, const float* out, const float* inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= R8) return;
    r[i] += out[i % D] * (2.f * sigm(inject[i / D]));
}

// GDN gates: beta = sigmoid(ba[0..31]); g = softplus(ba[32..63] + dt) * a (ggml_softplus: x above 20 passes).
__global__ void k_gdn_gates(const float* ba, const float* dt, const float* a, float* beta, float* g) {
    const int h = threadIdx.x;
    if (h >= GV) return;
    beta[h] = sigm(ba[h]);
    const float x = ba[GV + h] + dt[h];
    g[h] = (x > 20.f ? x : log1pf(expf(x))) * a[h];
}

// Causal conv over [3 history | current] (tap 3 is the current input), then silu; the history shifts by one.
__global__ void k_gdn_conv(const float* qkv, const float* w, float* st, float* raw, float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= R8) return;
    const float x0 = st[c], x1 = st[R8 + c], x2 = st[2 * R8 + c], x3 = qkv[c];
    const float v = x0 * w[4 * c] + x1 * w[4 * c + 1] + x2 * w[4 * c + 2] + x3 * w[4 * c + 3];
    raw[c] = v;
    out[c] = silu_f(v);
    st[c] = x1;
    st[R8 + c] = x2;
    st[2 * R8 + c] = x3;
}

// k_gdn_conv in blocks 0..R8/256-1, and the Q8_0 beta/alpha matvec (64 rows on q8_1(mixed)) in 8 more blocks, a warp
// per row: one launch for both. 256 threads. NT columns in order (qkv by 12288, raw/out by R8, ba by 64); the conv
// state (3 rows) is copy st->cur of st0 + copy * cstr, written per StepState::rot.
template <int NT>
__global__ void k_gdn_conv_ba(const float* qkv, const float* w, float* st0, size_t cstr, const StepState* sst, float* raw, float* out,
                              const uint8_t* Wba, size_t ba_row_bytes, Q8Act a, float* ba) {
    if (blockIdx.x < R8 / 256) {
        const int c = blockIdx.x * blockDim.x + threadIdx.x, cur = sst->cur, rot = sst->rot;
        const float* st = st0 + cur * cstr;
        float x0 = st[c], x1 = st[R8 + c], x2 = st[2 * R8 + c];
#pragma unroll
        for (int j = 0; j < NT; j++) {
            const float x3 = qkv[j * 12288 + c];
            const float v = x0 * w[4 * c] + x1 * w[4 * c + 1] + x2 * w[4 * c + 2] + x3 * w[4 * c + 3];
            raw[j * R8 + c] = v;
            out[j * R8 + c] = silu_f(v);
            x0 = x1;
            x1 = x2;
            x2 = x3;
            if (rot || j == NT - 1) {
                float* d = st0 + (rot ? (cur + 1 + j) % 3 : cur) * cstr;
                d[c] = x0;
                d[R8 + c] = x1;
                d[2 * R8 + c] = x2;
            }
        }
        return;
    }
    const int row = (blockIdx.x - R8 / 256) * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint8_t* wr = Wba + (size_t)row * ba_row_bytes;
    float acc[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j] = 0.f;
    for (int i = lane; i < (D / 32) * 4; i += 32) {
        const int b = i >> 2;
        const Part<T_Q8_0> w(wr + (size_t)b * 34, i & 3);
#pragma unroll
        for (int j = 0; j < NT; j++) acc[j] += w.dot(a.q + j * QCOL + b * 32, a.d + j * QCOL / 32 + b, nullptr);
    }
#pragma unroll
    for (int j = 0; j < NT; j++) {
        for (int o = 16; o; o >>= 1) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], o);
        if (lane == 0) ba[j * 64 + row] = acc[j];
    }
}

// One token of the gated delta rule for v-head blockIdx.x; thread j owns state row j (s[j*128 + i]).
__global__ void k_gdn_step(float* state, const float* q, const float* k, const float* v, const float* g, const float* beta,
                           float* out) {
    const int h = blockIdx.x, j = threadIdx.x;
    __shared__ float ks[GS], qs[GS];
    ks[j] = k[(h % GK) * GS + j];
    qs[j] = q[(h % GK) * GS + j];
    __syncthreads();
    float* sj = state + (size_t)h * GS * GS + (size_t)j * GS;
    const float eg = expf(g[h]);
    float kv = 0.f;
    for (int i = 0; i < GS; i++) {
        const float s = sj[i] * eg;
        sj[i] = s;
        kv += s * ks[i];
    }
    const float delta = (v[h * GS + j] - kv) * beta[h];
    float o = 0.f;
    for (int i = 0; i < GS; i++) {
        const float s = sj[i] + delta * ks[i];
        sj[i] = s;
        o += s * qs[i];
    }
    out[h * GS + j] = o * rsqrtf((float)GS);
}

// One token of the gated delta rule, one warp per state row j of v-head h (lane l holds s[j][4l..4l+3]): coalesced,
// one read and one write of the 2 MiB state. Also k_gdn_gates (beta, g) and the q/k L2 norms of k_rms (x / sqrt(sum x^2
// + eps)), folded into scales: k by ks, q by qs (which includes the output's 1/sqrt(128)). Sums in warp order, so not
// bit-equal to k_gdn_step (the KLD gate covers it). 256 threads = 8 rows per block, grid GV * GS / 8.
// NT columns in order with the state row in registers (cv by R8, ba by 64, out by GV * GS); the state is copy st->cur
// of state0 + copy * sstr, written per StepState::rot.
template <int NT>
__global__ void __launch_bounds__(256) k_gdn_step2(float* state0, size_t sstr, const StepState* sst, const float* cv, const float* ba,
                                                   const float* dt, const float* a, float* out) {
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int h = w / GS, j = w % GS, kh = h % GK, cur = sst->cur, rot = sst->rot;
    const size_t so = (size_t)h * GS * GS + (size_t)j * GS;
    float4 s4 = reinterpret_cast<const float4*>(state0 + cur * sstr + so)[lane];
#pragma unroll
    for (int z = 0; z < NT; z++) {
        const float* cz = cv + z * R8;
        const float4 q4 = reinterpret_cast<const float4*>(cz + kh * GS)[lane];
        const float4 k4 = reinterpret_cast<const float4*>(cz + GK * GS + kh * GS)[lane];
        float qq = q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w, kk = k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w;
#pragma unroll
        for (int o = 16; o; o >>= 1) { qq += __shfl_xor_sync(0xffffffffu, qq, o); kk += __shfl_xor_sync(0xffffffffu, kk, o); }
        const float qs = rsqrtf(qq / GS + EPS / GS) / sqrtf((float)GS) / sqrtf((float)GS), ks = rsqrtf(kk / GS + EPS / GS) / sqrtf((float)GS);
        const float beta = sigm(ba[z * 64 + h]);
        const float x = ba[z * 64 + GV + h] + dt[h];
        const float eg = expf((x > 20.f ? x : log1pf(expf(x))) * a[h]);
        s4.x *= eg; s4.y *= eg; s4.z *= eg; s4.w *= eg;
        float kv = (s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w) * ks;
#pragma unroll
        for (int o = 16; o; o >>= 1) kv += __shfl_xor_sync(0xffffffffu, kv, o);
        const float delta = (cz[2 * GK * GS + h * GS + j] - kv) * beta * ks;
        s4.x += delta * k4.x; s4.y += delta * k4.y; s4.z += delta * k4.z; s4.w += delta * k4.w;
        if (rot || z == NT - 1) reinterpret_cast<float4*>(state0 + (rot ? (cur + 1 + z) % 3 : cur) * sstr + so)[lane] = s4;
        float o = s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w;
#pragma unroll
        for (int d = 16; d; d >>= 1) o += __shfl_xor_sync(0xffffffffu, o, d);
        if (lane == 0) out[z * GV * GS + h * GS + j] = o * qs;
    }
}

// Gated RMSNorm per v-head: rms(o) * ssm_norm * sigmoid(z).
__global__ void k_gdn_norm(const float* o, const float* w, const float* z, float* y) {
    const int h = blockIdx.x, j = threadIdx.x;
    const float x = o[h * GS + j];
    const float s = block_reduce(x * x, false);
    y[h * GS + j] = x * rsqrtf(s / GS + EPS) * w[j] * sigm(z[h * GS + j]);
}

// k_gdn_norm plus q8_1 of y (for ssm_out). blockIdx.z: column (o, y by GV * GS, z by 12288, the q8_1 by QCOL).
__global__ void k_gdn_norm_q8(const float* o, const float* w, const float* z, float* y, Q8Act a) {
    const int h = blockIdx.x, j = threadIdx.x, col = blockIdx.z;
    o += col * GV * GS;
    z += col * 12288;
    y += col * GV * GS;
    a.q += col * QCOL; a.d += col * QCOL / 32; a.s += col * QCOL / 32;
    const float x = o[h * GS + j];
    const float s = block_reduce(x * x, false);
    const float v = x * rsqrtf(s / GS + EPS) * w[j] * sigm(z[h * GS + j]);
    y[h * GS + j] = v;
    q8_store(v, a, h * GS + j);
}

// Head top-k (kTop = 64 of NVOCAB): keys = orderable(logit) << 32 | ~id, so a descending sort gives logit desc, id asc.
// Three rounds of the same kernel: each block sorts 1,024 keys in shared memory (bitonic, 256 threads) and keeps its
// top 64: 243 blocks over the logits, 16 over their 15,552 survivors, 1 over the last 1,024, which it decodes.
constexpr int TOPN = 64, TK_CH = 1024, TK_N1 = (NVOCAB + TK_CH - 1) / TK_CH, TK_N2 = (TK_N1 * TOPN + TK_CH - 1) / TK_CH;
static_assert(TOPN == kTop && TK_N2 * TOPN <= TK_CH, "top-k sizes");
__global__ void __launch_bounds__(256) k_head_topk(const float* x, const unsigned long long* in, int n_in, unsigned long long* out,
                                                   float* top_l, int* top_i) {
    __shared__ unsigned long long s[TK_CH];
    for (int i = threadIdx.x; i < TK_CH; i += 256) {
        const int id = blockIdx.x * TK_CH + i;
        unsigned long long key = 0;  // padding sorts last
        if (id < n_in) {
            if (x) {
                const unsigned u = __float_as_uint(x[id]);
                key = (unsigned long long)(u ^ ((u >> 31) ? 0xFFFFFFFFu : 0x80000000u)) << 32 | (0xFFFFFFFFu - (unsigned)id);
            } else key = in[id];
        }
        s[i] = key;
    }
    __syncthreads();
    for (int k = 2; k <= TK_CH; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < TK_CH; i += 256) {
                const int p = i ^ j;
                if (p > i) {
                    const unsigned long long a = s[i], b = s[p];
                    if (((i & k) == 0) ? a < b : a > b) { s[i] = b; s[p] = a; }
                }
            }
            __syncthreads();
        }
    if (threadIdx.x >= TOPN) return;
    const unsigned long long k = s[threadIdx.x];
    if (!top_l) { out[blockIdx.x * TOPN + threadIdx.x] = k; return; }
    const unsigned o = (unsigned)(k >> 32);
    top_l[threadIdx.x] = __uint_as_float((o >> 31) ? o ^ 0x80000000u : ~o);
    top_i[threadIdx.x] = (int)(0xFFFFFFFFu - (unsigned)k);
}

// Attention prep, 256 threads: blocks 0..15 q heads, 16..17 k heads. RMS norm, NEOX rope on the first 64 dims
// (ggml: theta = pos * theta_scale^(i0/2)), K and V written to the f16 cache cell `pos`. Prefill: blockIdx.z = token
// z of the chunk ([U][size] rows, pos = st->pos + z).
__global__ void k_attn_prep(const float* qf, const float* kin, const float* vin, const float* qn, const float* kn, const StepState* st,
                            float theta_scale, float* qout, float* gate, float* knorm_out, __half* Kc, __half* Vc) {
    const int z = blockIdx.z, h = blockIdx.x, i = threadIdx.x, pos = st->pos + z;
    qf += (size_t)z * 2 * NH * HD; kin += z * NKV * HD; vin += z * NKV * HD;
    qout += (size_t)z * NH * HD; gate += (size_t)z * NH * HD; knorm_out += z * NKV * HD;
    __shared__ float xs[HD];
    float x;
    if (h < NH) {
        x = qf[h * 2 * HD + i];
        gate[h * HD + i] = qf[h * 2 * HD + HD + i];
    } else {
        x = kin[(h - NH) * HD + i];
    }
    const float s = block_reduce(x * x, false);
    x = x * rsqrtf(s / HD + EPS) * (h < NH ? qn[i] : kn[i]);
    xs[i] = x;
    __syncthreads();
    if (i < NROT) {
        const int j = i % (NROT / 2);
        const float th = (float)pos * powf(theta_scale, (float)j);
        const float c = cosf(th), sn = sinf(th);
        x = i < NROT / 2 ? xs[i] * c - xs[i + NROT / 2] * sn : xs[i - NROT / 2] * sn + xs[i] * c;
    }
    if (h < NH) {
        qout[h * HD + i] = x;
    } else {
        const int g = h - NH;
        knorm_out[g * HD + i] = x;
        Kc[((size_t)pos * NKV + g) * HD + i] = __float2half(x);
        Vc[((size_t)pos * NKV + g) * HD + i] = __float2half(vin[g * HD + i]);
    }
}

// Attention, split-K: block (h, sp) takes cells [sp*ACH, sp*ACH + ACH) of the n visible ones (QSA dense: 0..pos; else
// the selected cells), and writes its max m, sum l and unnormalized output o. k_attn_red merges the splits in split
// order, so the result does not depend on timing. ASPL = 33 splits cover the 2,051-cell maximum (dense and selected).
constexpr int ACH = 64, ASPL = (QSA_DENSE_MAX + ACH - 1) / ACH;
__global__ void __launch_bounds__(256) k_attn_part(const float* q, const __half* Kc, const __half* Vc, const int* cells_sel,
                                                   const int* n_sel, const StepState* st, float scale, float* pm, float* pl, float* po) {
    const int h = blockIdx.x, sp = blockIdx.y, g = h / (NH / NKV), t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int z = blockIdx.z, pos = st->pos + z;  // prefill: token z
    q += (size_t)z * NH * HD; cells_sel += (size_t)z * (QSA_DENSE_MAX + 1); n_sel += z;
    pm += (size_t)z * NH * ASPL; pl += (size_t)z * NH * ASPL; po += (size_t)z * NH * ASPL * HD;
    const bool dense = pos + 1 <= QSA_DENSE_MAX;
    const int n = dense ? pos + 1 : *n_sel, c0 = sp * ACH, nc = min(ACH, n - c0);
    const size_t pi = (size_t)h * ASPL + sp;
    if (nc <= 0) {
        if (t == 0) pm[pi] = -INFINITY;
        return;
    }
    __shared__ float sc[ACH];
    __shared__ int cell[ACH];
    if (t < nc) cell[t] = dense ? c0 + t : cells_sel[c0 + t];
    const float4 q0 = reinterpret_cast<const float4*>(q + h * HD)[2 * lane], q1 = reinterpret_cast<const float4*>(q + h * HD)[2 * lane + 1];
    __syncthreads();
    for (int c = warp; c < nc; c += 8) {  // warp per cell; lane holds dims 8*lane .. 8*lane+7
        const uint4 kv = *reinterpret_cast<const uint4*>(Kc + ((size_t)cell[c] * NKV + g) * HD + 8 * lane);
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x)), k1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kv.z)), k3 = __half22float2(*reinterpret_cast<const __half2*>(&kv.w));
        float a = q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y + q1.x * k2.x + q1.y * k2.y + q1.z * k3.x + q1.w * k3.y;
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) sc[c] = a * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int c = 0; c < nc; c++) m = fmaxf(m, sc[c]);
    __syncthreads();
    if (t < nc) sc[t] = expf(sc[t] - m);
    __syncthreads();
    float o = 0.f;
    for (int c = 0; c < nc; c++) o += sc[c] * __half2float(Vc[((size_t)cell[c] * NKV + g) * HD + t]);
    po[pi * HD + t] = o;
    if (t == 0) {
        float l = 0.f;
        for (int c = 0; c < nc; c++) l += sc[c];
        pm[pi] = m;
        pl[pi] = l;
    }
}

// Merges the splits in split order (NH blocks, HD threads) into out; gate (optional): also y = out * sigmoid(gate) and
// q8_1(y) (k_gate_mul's arithmetic), or with y16 (prefill, token blockIdx.z) y as f16 only.
__global__ void k_attn_red(const float* pm, const float* pl, const float* po, float* out, const float* gate, float* y, Q8Act a,
                           __half* y16) {
    const int h = blockIdx.x, t = threadIdx.x, z = blockIdx.z;
    pm += (size_t)z * NH * ASPL; pl += (size_t)z * NH * ASPL; po += (size_t)z * NH * ASPL * HD; out += (size_t)z * NH * HD;
    if (gate) gate += (size_t)z * NH * HD;
    float M = -INFINITY;
    for (int sp = 0; sp < ASPL; sp++) M = fmaxf(M, pm[h * ASPL + sp]);
    float L = 0.f, O = 0.f;
    for (int sp = 0; sp < ASPL; sp++) {
        const float m = pm[h * ASPL + sp];
        if (m == -INFINITY) continue;  // empty split: l and o not written
        const float w = expf(m - M);
        L += pl[h * ASPL + sp] * w;
        O += po[((size_t)h * ASPL + sp) * HD + t] * w;
    }
    const int i = h * HD + t;
    out[i] = O / L;
    if (!gate) return;
    const float v = out[i] * sigm(gate[i]);
    if (y16) { y16[(size_t)z * NH * HD + i] = __float2half(v); return; }
    y[(size_t)z * NH * HD + i] = v;  // decode column z
    q8_store(v, a, z * QCOL + i);
}

// QSA indexer (PLAN.md 3.7), 128 threads. Raw key (no norm, no rope) -> f16 cache cell `pos`; when `pos` completes
// pool j = pos / 4: mean of its 4 f16 raw keys (added in member order, then / 4), RMS * k_norm, rope at 4j -> f16.
// mode 1 (prefill, all tokens of a chunk first): the raw key only; mode 2: the pool only.
__device__ void idx_key(const float* kraw, const float* kn, int pos, float theta_scale, __half* KR, __half* KP, int mode) {
    const int i = threadIdx.x;
    if (mode != 2) KR[(size_t)pos * IDX_D + i] = __float2half(kraw[i]);
    if (mode == 1 || (pos + 1) % QSA_POOL) return;
    const int j = pos / QSA_POOL;
    __syncthreads();
    float x = __half2float(KR[(size_t)(4 * j) * IDX_D + i]);
    for (int m = 1; m < QSA_POOL; m++) x += __half2float(KR[(size_t)(4 * j + m) * IDX_D + i]);
    x *= 1.f / QSA_POOL;
    const float s = block_reduce(x * x, false);
    x = x * rsqrtf(s / IDX_D + EPS) * kn[i];
    __shared__ float xs[IDX_D];
    xs[i] = x;
    __syncthreads();
    if (i < NROT) {
        const int r = i % (NROT / 2);
        const float th = (float)(QSA_POOL * j) * powf(theta_scale, (float)r);
        const float c = cosf(th), sn = sinf(th);
        x = i < NROT / 2 ? xs[i] * c - xs[i + NROT / 2] * sn : xs[i - NROT / 2] * sn + xs[i] * c;
    }
    KP[(size_t)j * IDX_D + i] = __float2half(x);
}

// Indexer query, block per head (4), 128 threads: RMS * q_norm, rope at pos (in place). Nothing while QSA is dense.
__device__ void idx_query(float* q, const float* qn, int pos, float theta_scale) {
    const int h = blockIdx.x, i = threadIdx.x;
    if (pos + 1 <= QSA_DENSE_MAX) return;
    float x = q[h * IDX_D + i];
    const float s = block_reduce(x * x, false);
    x = x * rsqrtf(s / IDX_D + EPS) * qn[i];
    __shared__ float xs[IDX_D];
    xs[i] = x;
    __syncthreads();
    if (i < NROT) {
        const int r = i % (NROT / 2);
        const float th = (float)pos * powf(theta_scale, (float)r);
        const float c = cosf(th), sn = sinf(th);
        x = i < NROT / 2 ? xs[i] * c - xs[i + NROT / 2] * sn : xs[i - NROT / 2] * sn + xs[i] * c;
    }
    q[h * IDX_D + i] = x;
}

// Indexer key and query in one launch: blocks 0..IDX_H-1 the query heads, block IDX_H the key. IDX_D threads.
// Prefill: token blockIdx.z; mode 1 = raw keys and queries, then mode 2 = the pools (they read other tokens' keys).
__global__ void k_idx_kq(const float* kraw, const float* kn, float* q, const float* qn, const StepState* st, float theta_scale,
                         __half* KR, __half* KP, int mode) {
    const int z = blockIdx.z, pos = st->pos + z;
    if (blockIdx.x == IDX_H) idx_key(kraw + z * IDX_D, kn, pos, theta_scale, KR, KP, mode);
    else if (mode != 2) idx_query(q + z * IDX_H * IDX_D, qn, pos, theta_scale);
}

// score_j = sum_h max(q_h . k_j, 0) / sqrt(128) over the visible pools, one warp per pool. Nothing while dense.
__global__ void k_idx_score(const float* q, const __half* KP, const StepState* st, float* score, int sstride) {
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int z = blockIdx.z, pos = st->pos + z;  // prefill: token z, score row stride sstride
    q += z * IDX_H * IDX_D; score += (size_t)z * sstride;
    const int n_vis = (pos + 1) / QSA_POOL;
    if (pos + 1 <= QSA_DENSE_MAX || j >= n_vis) return;
    float tot = 0.f;
    for (int h = 0; h < IDX_H; h++) {
        float a = 0.f;
        for (int d = lane; d < IDX_D; d += 32) a += q[h * IDX_D + d] * __half2float(KP[(size_t)j * IDX_D + d]);
        for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        tot += fmaxf(a, 0.f) * rsqrtf((float)IDX_D);
    }
    if (lane == 0) score[j] = tot;
}

// Top-K pools by score (ties: lower index), K = min(n_vis, 512), as a cell list in ascending order plus the tail
// (the (pos+1) % 4 newest cells). One block of 1024 threads: radix search for the K-th largest score (scores are
// >= 0, so their bits order as unsigned), then thread 0 writes the list. *n_out = cell count.
__global__ void k_idx_select(const float* score, const StepState* st, int* cells, int* n_out, int sstride) {
    const int z = blockIdx.z, pos = st->pos + z, n_vis = (pos + 1) / QSA_POOL;  // prefill: token z
    score += (size_t)z * sstride; cells += (size_t)z * (QSA_DENSE_MAX + 1); n_out += z;
    if (pos + 1 <= QSA_DENSE_MAX) return;
    const int K = min(n_vis, QSA_TOPK);
    const uint32_t* bits = (const uint32_t*)score;
    __shared__ uint32_t T;
    if (threadIdx.x == 0) T = 0;
    __syncthreads();
    for (int b = 31; b >= 0; b--) {
        const uint32_t cand = T | (1u << b);
        float c = 0.f;
        for (int j = threadIdx.x; j < n_vis; j += blockDim.x) c += bits[j] >= cand;
        c = block_reduce(c, false);
        if (threadIdx.x == 0 && c >= (float)K) T = cand;
        __syncthreads();
    }
    if (threadIdx.x) return;
    int n_gt = 0;
    for (int j = 0; j < n_vis; j++) n_gt += bits[j] > T;
    int eq_left = K - n_gt, n = 0;
    for (int j = 0; j < n_vis; j++) {
        const bool pick = bits[j] > T || (bits[j] == T && eq_left-- > 0);
        if (pick)
            for (int m = 0; m < QSA_POOL; m++) cells[n++] = QSA_POOL * j + m;
    }
    for (int c = (pos + 1) - (pos + 1) % QSA_POOL; c <= pos; c++) cells[n++] = c;
    *n_out = n;
}

// Top-8 of the probabilities p (this thread's p = p_e, NEXP threads) into ids (shared), by keys (p bits << 32 |
// NEXP - e): p >= 0, so the largest key is the largest p, then the lowest index, and keys are unique. Each warp takes
// its own top 8 (8 shuffle argmax rounds), then warp 0 takes the top 8 of those 64.
__device__ void top8(float p, int* ids) {
    __shared__ unsigned long long cand[NEXP / 32][TOPK];
    static_assert(NEXP == 256, "64 candidates: 2 per lane of warp 0");
    const int e = threadIdx.x, lane = e & 31, wp = e >> 5;
    unsigned long long key = ((unsigned long long)__float_as_uint(p) << 32) | (unsigned)(NEXP - e);
    for (int k = 0; k < TOPK; k++) {
        unsigned long long b = key;
        for (int o = 16; o; o >>= 1) b = max(b, __shfl_xor_sync(0xffffffffu, b, o));
        if (lane == 0) cand[wp][k] = b;
        if (key == b) key = 0;
    }
    __syncthreads();
    if (wp == 0) {
        unsigned long long c0 = cand[lane >> 3][lane & 7], c1 = cand[4 + (lane >> 3)][lane & 7];
        for (int k = 0; k < TOPK; k++) {
            unsigned long long b = max(c0, c1);
            for (int o = 16; o; o >>= 1) b = max(b, __shfl_xor_sync(0xffffffffu, b, o));
            if (lane == 0) ids[k] = NEXP - (int)(b & 0xffffffffu);
            if (c0 == b) c0 = 0;
            else if (c1 == b) c1 = 0;
        }
    }
    __syncthreads();
}

// Router for blk.40 (MTP, experts not cached): softmax, top-8, weights / max(sum, 6.1e-5). NEXP threads.
__global__ void k_topk(const float* logits, int* ids, float* wn, float* probs) {
    const int e = threadIdx.x, b = blockIdx.x;  // prefill: block b = token b; probs may be null
    logits += b * NEXP; ids += b * TOPK; wn += b * TOPK;
    if (probs) probs += b * NEXP;
    const float l = logits[e];
    const float m = block_reduce(l, true);
    const float p0 = expf(l - m);
    const float s = block_reduce(p0, false);
    __shared__ float ps[NEXP];
    __shared__ int sel[TOPK];
    ps[e] = p0 / s;
    if (probs) probs[e] = ps[e];
    top8(ps[e], sel);
    if (e == 0) {
        float w[TOPK], tot = 0.f;
        for (int k = 0; k < TOPK; k++) {
            ids[k] = sel[k];
            w[k] = ps[sel[k]];
            tot += w[k];
        }
        for (int k = 0; k < TOPK; k++) wn[k] = w[k] / fmaxf(tot, 6.103515625e-5f);
    }
}

// Expert cache tables (PLAN.md 3.2): key = layer * 256 + expert.
struct Cache {
    uint8_t* slots = nullptr;  // nslots x SLOT bytes, VRAM
    int* slot_of = nullptr;    // [40 * 256], -1 = absent
    int* key_of = nullptr;     // [nslots], -1 = empty
    uint32_t* last_use = nullptr;  // [nslots]: clock * 64 + layer of the last use
    uint32_t* clock = nullptr;     // + 1 per step (k_embed)
    int* miss = nullptr;           // [0] = count, [1..8] = keys, [9..16] = slots
    int* plan = nullptr;           // [0..TOPK]: slot order for k_moe_gu/k_moe_down (misses first, the shared expert
                                   // last); [TOPK+1+k]: key of rank k when it missed (its blocks copy it), else -1
    unsigned long long* stats = nullptr;  // [0] hits, [1] misses
    int nslots = 0;
};

// The router for trunk layer `layer` on this thread's logit (NEXP threads, all of the block): softmax, top-8 (ties:
// lower index), weights / max(sum, 6.1e-5) as k_topk; then the VRAM expert cache: a hit refreshes its slot's last use,
// a miss takes the least recently used slot not used in this step (ties: lower slot) and is listed in c.miss for
// k_xfill. sids = slots (or expert ids when there is no cache).
__device__ void router_body(float l, int* eids, int* sids, float* wn, float* probs, int layer, Cache c) {
    const int e = threadIdx.x;
    const float m = block_reduce(l, true);
    const float p0 = expf(l - m);
    const float s = block_reduce(p0, false);
    __shared__ float ps[NEXP];
    __shared__ int ids[TOPK], miss_k[TOPK], n_miss;
    __shared__ unsigned long long wbest[32];
    ps[e] = p0 / s;
    probs[e] = ps[e];
    top8(ps[e], ids);
    const uint32_t now = c.nslots ? *c.clock * 64u + (uint32_t)layer : 0u;
    if (e < 32) {  // one lane per rank: the 8 cache lookups in parallel
        bool miss = false;
        if (e < TOPK) {
            const int id = ids[e];
            float tot = 0.f;
            for (int k = 0; k < TOPK; k++) tot += ps[ids[k]];  // rank order, as before
            eids[e] = id;
            wn[e] = ps[id] / fmaxf(tot, 6.103515625e-5f);
            if (!c.nslots) sids[e] = id;
            else {
                const int sl = c.slot_of[layer * NEXP + id];
                if (sl >= 0) { c.last_use[sl] = now; sids[e] = sl; }
                else miss = true;
            }
        }
        const unsigned mm = __ballot_sync(0xffffffffu, miss), below = (1u << e) - 1u;
        if (miss) miss_k[__popc(mm & below)] = e;
        if (c.nslots && e < TOPK) {
            c.plan[miss ? __popc(mm & below) : __popc(mm) + __popc(~mm & below)] = e;
            c.plan[TOPK + 1 + e] = miss ? layer * NEXP + ids[e] : -1;
        }
        if (e == 0) {
            if (c.nslots) c.plan[TOPK] = TOPK;
            n_miss = __popc(mm);
            if (c.nslots) { c.stats[0] += TOPK - n_miss; c.stats[1] += n_miss; c.miss[0] = n_miss; }
        }
    }
    __syncthreads();
    for (int mi = 0; mi < n_miss; mi++) {
        unsigned long long best = ~0ull;  // (last_use << 32) | slot: the min is the oldest, then the lowest slot
        for (int sl = e; sl < c.nslots; sl += blockDim.x) {
            const uint32_t u = c.last_use[sl];
            if (u != now) best = min(best, ((unsigned long long)u << 32) | (unsigned)sl);
        }
        for (int o = 16; o; o >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
        if ((e & 31) == 0) wbest[e >> 5] = best;
        __syncthreads();
        if (e == 0) {
            for (int w = 1; w < (int)(blockDim.x >> 5); w++) best = min(best, wbest[w]);
            best = min(best, wbest[0]);
            const int v = (int)(best & 0xffffffffu), key = layer * NEXP + ids[miss_k[mi]];
            if (c.key_of[v] >= 0) c.slot_of[c.key_of[v]] = -1;
            c.key_of[v] = key;
            c.slot_of[key] = v;
            c.last_use[v] = now;
            sids[miss_k[mi]] = v;
            c.miss[1 + mi] = key;
            c.miss[1 + TOPK + mi] = v;
        }
        __syncthreads();
    }
}

__global__ void k_router(const float* logits, int* eids, int* sids, float* wn, float* probs, int layer, Cache c) {
    router_body(logits[threadIdx.x], eids, sids, wn, probs, layer, c);
}

// The experts of one decode step (NT columns): the unique cache slots they route to, misses first (their blocks copy
// them from the slab), and each one's rank in each column (-1: not picked there).
struct MoePlan {
    int nu;
    int slot[TOPK * NTMAX], fill[TOPK * NTMAX];  // fill: the key to copy from the slab, or -1 (a hit)
    int8_t rank[TOPK * NTMAX][NTMAX];
};

// router_body for nt columns in order, sharing one LRU time (a slot used by any column of the step is no victim),
// then the step's MoePlan. Column j: logits by NEXP, eids and wn by TOPK, probs by NEXP. NEXP threads.
// block_reduce and top8 for NT columns at once (one barrier pair each, not NT), each column in the NT = 1 order.
template <int NT>
__device__ void block_reduce_n(float* v, bool is_max) {
    __shared__ float sh[NT][32];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
#pragma unroll
    for (int j = 0; j < NT; j++)
        for (int o = 16; o; o >>= 1) {
            const float u = __shfl_xor_sync(0xffffffffu, v[j], o);
            v[j] = is_max ? fmaxf(v[j], u) : v[j] + u;
        }
    __syncthreads();
    if (l == 0)
#pragma unroll
        for (int j = 0; j < NT; j++) sh[j][w] = v[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NT; j++) {
        float x = l < nw ? sh[j][l] : (is_max ? -INFINITY : 0.f);
        for (int o = 16; o; o >>= 1) {
            const float u = __shfl_xor_sync(0xffffffffu, x, o);
            x = is_max ? fmaxf(x, u) : x + u;
        }
        v[j] = x;
    }
}

template <int NT>
__device__ void top8_n(const float* p, int (*ids)[TOPK]) {  // p: this thread's probability in each column
    __shared__ unsigned long long cand[NT][NEXP / 32][TOPK];
    static_assert(NEXP == 256 && NT <= NEXP / 32, "warp j merges column j");
    const int e = threadIdx.x, lane = e & 31, wp = e >> 5;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        unsigned long long key = ((unsigned long long)__float_as_uint(p[j]) << 32) | (unsigned)(NEXP - e);
        for (int k = 0; k < TOPK; k++) {
            unsigned long long b = key;
            for (int o = 16; o; o >>= 1) b = max(b, __shfl_xor_sync(0xffffffffu, b, o));
            if (lane == 0) cand[j][wp][k] = b;
            if (key == b) key = 0;
        }
    }
    __syncthreads();
    if (wp < NT) {
        unsigned long long c0 = cand[wp][lane >> 3][lane & 7], c1 = cand[wp][4 + (lane >> 3)][lane & 7];
        for (int k = 0; k < TOPK; k++) {
            unsigned long long b = max(c0, c1);
            for (int o = 16; o; o >>= 1) b = max(b, __shfl_xor_sync(0xffffffffu, b, o));
            if (lane == 0) ids[wp][k] = NEXP - (int)(b & 0xffffffffu);
            if (c0 == b) c0 = 0;
            else if (c1 == b) c1 = 0;
        }
    }
    __syncthreads();
}

template <int NT>
__device__ void router_union(const float* logits, int* eids, float* wn, float* probs, int layer, Cache c, MoePlan* P) {
    constexpr int nt = NT;
    const int e = threadIdx.x;
    __shared__ float ps[NT][NEXP];
    __shared__ int idn[NT][TOPK], miss_k[TOPK], n_miss, sl_of[NTMAX][TOPK], filled[NTMAX][TOPK];
    __shared__ unsigned long long wbest[32];
    const uint32_t now = c.nslots ? *c.clock * 64u + (uint32_t)layer : 0u;
    float l[NT], m[NT], p0[NT];  // softmax and top-8 of every column first (they do not touch the cache)
#pragma unroll
    for (int j = 0; j < NT; j++) m[j] = l[j] = __ldcg(logits + j * NEXP + e);
    block_reduce_n<NT>(m, true);
#pragma unroll
    for (int j = 0; j < NT; j++) p0[j] = expf(l[j] - m[j]);
    float sum[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) sum[j] = p0[j];
    block_reduce_n<NT>(sum, false);
#pragma unroll
    for (int j = 0; j < NT; j++) {
        l[j] = ps[j][e] = p0[j] / sum[j];
        probs[j * NEXP + e] = l[j];
    }
    top8_n<NT>(l, idn);
    for (int j = 0; j < nt; j++) {  // the cache, column after column (a later column sees the earlier fills)
        const int* ids = idn[j];
        if (e < 32) {  // one lane per rank: the 8 cache lookups in parallel
            bool miss = false;
            if (e < TOPK) {
                const int id = ids[e];
                float tot = 0.f;
                for (int k = 0; k < TOPK; k++) tot += ps[j][ids[k]];  // rank order, as router_body
                eids[j * TOPK + e] = id;
                wn[j * TOPK + e] = ps[j][id] / fmaxf(tot, 6.103515625e-5f);
                filled[j][e] = -1;
                if (!c.nslots) sl_of[j][e] = id;
                else {
                    const int sl = c.slot_of[layer * NEXP + id];
                    if (sl >= 0) { c.last_use[sl] = now; sl_of[j][e] = sl; }
                    else miss = true;
                }
            }
            const unsigned mm = __ballot_sync(0xffffffffu, miss), below = (1u << e) - 1u;
            if (miss) miss_k[__popc(mm & below)] = e;
            if (e == 0) {
                n_miss = __popc(mm);
                if (c.nslots) { c.stats[0] += TOPK - n_miss; c.stats[1] += n_miss; }
            }
        }
        __syncthreads();
        for (int mi = 0; mi < n_miss; mi++) {
            unsigned long long best = ~0ull;  // (last_use << 32) | slot: the min is the oldest, then the lowest slot
            for (int sl = e; sl < c.nslots; sl += blockDim.x) {
                const uint32_t u = c.last_use[sl];
                if (u != now) best = min(best, ((unsigned long long)u << 32) | (unsigned)sl);
            }
            for (int o = 16; o; o >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
            if ((e & 31) == 0) wbest[e >> 5] = best;
            __syncthreads();
            if (e == 0) {
                for (int w = 1; w < (int)(blockDim.x >> 5); w++) best = min(best, wbest[w]);
                best = min(best, wbest[0]);
                const int v = (int)(best & 0xffffffffu), key = layer * NEXP + ids[miss_k[mi]];
                if (c.key_of[v] >= 0) c.slot_of[c.key_of[v]] = -1;
                c.key_of[v] = key;
                c.slot_of[key] = v;
                c.last_use[v] = now;
                sl_of[j][miss_k[mi]] = v;
                filled[j][miss_k[mi]] = key;
            }
            __syncthreads();
        }
    }
    if (e == 0) {  // a slot filled in this step is no victim again, so every slot appears once; fills first
        int nu = 0;
        for (int pass = 0; pass < 2; pass++)
            for (int j = 0; j < nt; j++)
                for (int k = 0; k < TOPK; k++) {
                    const bool f = filled[j][k] >= 0;
                    if (f != (pass == 0)) continue;
                    int u = 0;
                    while (u < nu && P->slot[u] != sl_of[j][k]) u++;
                    if (u == nu) {
                        nu++;
                        P->slot[u] = sl_of[j][k];
                        P->fill[u] = f ? filled[j][k] : -1;
                        for (int jj = 0; jj < NTMAX; jj++) P->rank[u][jj] = -1;
                    }
                    P->rank[u][j] = (int8_t)k;
                }
        P->nu = nu;
    }
}

// F32 router logits (NEXP rows) and the shexp gate (one row) on x, 4 warps per row (a quarter of the columns each,
// float4 loads), 2 rows per block; the last block to finish then runs the router on the logits (`done` counts
// finished blocks and is left at 0). 256 threads. NT columns (x by D, logits by NEXP, shg by 1): the router rows are
// read once; the last block routes the columns in order (router_union).
constexpr int RMV_BLOCKS = (NEXP + 1 + 1) / 2;
template <int NT>
__global__ void __launch_bounds__(256) k_router_mv(const float* W, const float* Wsh, const float* x, float* logits, float* shg,
                                                   unsigned* done, int* eids, float* wn, float* probs, int layer, Cache c, MoePlan* P) {
    __shared__ float part[NT][8];
    const int wp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + (wp >> 2), qt = wp & 3;
    float acc[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j] = 0.f;
    if (row <= NEXP) {
        const float4* wr = (const float4*)(row < NEXP ? W + (size_t)row * D : Wsh) + qt * (D / 16);
#pragma unroll
        for (int i = lane; i < D / 16; i += 32) {
            const float4 a = wr[i];
#pragma unroll
            for (int j = 0; j < NT; j++) {
                const float4 v = ((const float4*)(x + j * D) + qt * (D / 16))[i];
                acc[j] += a.x * v.x + a.y * v.y + a.z * v.z + a.w * v.w;
            }
        }
#pragma unroll
        for (int j = 0; j < NT; j++)
            for (int o = 16; o; o >>= 1) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], o);
    }
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < NT; j++) part[j][wp] = acc[j];
    __syncthreads();
    if ((wp & 3) == 0 && lane == 0 && row <= NEXP)
#pragma unroll
        for (int j = 0; j < NT; j++)
            *(row < NEXP ? logits + j * NEXP + row : shg + j) = part[j][wp] + part[j][wp + 1] + part[j][wp + 2] + part[j][wp + 3];
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    if (threadIdx.x == 0) *done = 0u;
    router_union<NT>(logits, eids, wn, probs, layer, c, P);
}

// Copies the listed misses from the slab (mapped host memory, key * SLOT) into their VRAM slots, 16-byte words,
// 4 loads in flight per thread. Exits at once when there is no miss.
__global__ void k_xfill(const int* miss, const uint4* slab, uint4* slots) {
    const int n = miss[0];
    if (!n) return;
    constexpr size_t W = SLOT / 16;
    const size_t total = (size_t)n * W, step = (size_t)gridDim.x * blockDim.x;
    for (size_t i0 = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i0 < total; i0 += 4 * step) {
        uint4 v[4];
        size_t idx[4];
        #pragma unroll
        for (int u = 0; u < 4; u++) {
            idx[u] = i0 + u * step;
            if (idx[u] < total) v[u] = slab[(size_t)miss[1 + idx[u] / W] * W + idx[u] % W];
        }
        #pragma unroll
        for (int u = 0; u < 4; u++)
            if (idx[u] < total) slots[(size_t)miss[1 + TOPK + idx[u] / W] * W + idx[u] % W] = v[u];
    }
}

// h = silu(gate) * up over [slot][gate FF | up FF] rows, and q8_1(h). n = slots * FF, a multiple of 256.
__global__ void k_silu_mul(const float* gu, float* h, Q8Act a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, k = i / FF, r = i % FF;
    const float v = silu_f(gu[k * 2 * FF + r]) * gu[k * 2 * FF + FF + r];
    h[i] = v;
    q8_store(v, a, i);
}

// MoE gate|up for the 8 routed experts and the shared expert in one launch (grid.y = slot, TOPK = shared): rows
// 0..FF-1 gate, FF..2FF-1 up, into gy[slot][2 FF]. Expert rows are GGUF rows of type T1 in a slot (up follows gate);
// the shared expert's are type T2 in two tensors. TPR threads per row, as k_mv.
// A missed expert's block copies its own rows from the slab into the slot first (the cache's k_xfill, spread over
// the blocks that need the bytes): plan (Cache::plan, or null) orders the slots misses first, so their PCIe reads
// start first and the hits compute meanwhile.
__device__ __forceinline__ void slot_fill(const uint8_t* slab, int key, uint8_t* dst, size_t off, int bytes) {
    const uint4* s = (const uint4*)(slab + (size_t)key * SLOT + off);
    uint4* d = (uint4*)(dst + off);
    for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x) d[i] = s[i];
    __syncthreads();
}

// NT columns: block (x, u) computes unique expert u of the MoePlan (u == nu: the shared expert, u > nu: nothing) for
// every column that picked it, reading its rows once; column j's rank k goes to gy[(j * (TOPK + 1) + k) * 2 FF].
template <int T1, int T2, int TPR, int NT>
__global__ void __launch_bounds__(128) k_moe_gu(uint8_t* ebase, size_t e_row_bytes, const uint8_t* sg, const uint8_t* su,
                                                size_t s_row_bytes, Q8Act a, float* gy, const MoePlan* P, const uint8_t* slab) {
    constexpr int RPB = 128 / TPR;
    const int u = blockIdx.y, nu = P->nu;
    if (u > nu) return;
    const int t = threadIdx.x % TPR, row = blockIdx.x * RPB + threadIdx.x / TPR;
    float acc[NT];
    int rk[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) { acc[j] = 0.f; rk[j] = u < nu ? P->rank[u][j] : TOPK; }
    if (u < nu) {
        const int slot = P->slot[u];
        if (P->fill[u] >= 0)
            slot_fill(slab, P->fill[u], ebase + (size_t)slot * SLOT, (size_t)blockIdx.x * RPB * e_row_bytes, (int)(RPB * e_row_bytes));
        const uint8_t* wr = ebase + (size_t)slot * SLOT + (size_t)row * e_row_bytes;
        constexpr int QK = QT<T1>::QK, NB = D / QK;
        for (int i = t; i < NB * 4; i += TPR) {
            const int b = i >> 2;
            const Part<T1> w(wr + (size_t)b * QT<T1>::BYTES, i & 3);
#pragma unroll
            for (int j = 0; j < NT; j++)
                if (rk[j] >= 0) acc[j] += w.dot(a.q + j * QCOL + b * QK, a.d + (j * QCOL + b * QK) / 32, a.s + (j * QCOL + b * QK) / 32);
        }
    } else {
        const uint8_t* wr = row < FF ? sg + (size_t)row * s_row_bytes : su + (size_t)(row - FF) * s_row_bytes;
        constexpr int QK = QT<T2>::QK, NB = D / QK;
        for (int i = t; i < NB * 4; i += TPR) {
            const int b = i >> 2;
            const Part<T2> w(wr + (size_t)b * QT<T2>::BYTES, i & 3);
#pragma unroll
            for (int j = 0; j < NT; j++) acc[j] += w.dot(a.q + j * QCOL + b * QK, a.d + (j * QCOL + b * QK) / 32, a.s + (j * QCOL + b * QK) / 32);
        }
    }
#pragma unroll
    for (int j = 0; j < NT; j++)
        if (rk[j] >= 0) {
            acc[j] = row_reduce<TPR>(acc[j]);
            if (t == 0) gy[(j * (TOPK + 1) + rk[j]) * 2 * FF + row] = acc[j];
        }
}

// MoE down for the 8 routed experts and the shared expert in one launch (grid.y = slot), then the MoE sum:
// each block first takes h = silu(gate) * up of its slot and its q8_1 (k_silu_mul's arithmetic) into shared memory,
// then rows of the down matvec (T1 in an expert slot at DOWN_OFF, T2 for the shared expert) into dy / sy. The last
// of the TOPK + 1 blocks of a row group (cnt counts them and is left at 0) adds them up as k_moe_sum does, with the
// HC post into r. TPR threads per row.
// NT columns: block (x, u) as in k_moe_gu; h per (column, rank) into shared memory, the down rows read once; dy by
// (j * TOPK + k) * D, sy by D. Every block counts in, idle ones too; the last of a row group sums each column.
template <int T1, int T2, int TPR, int NTH, int NT>
__global__ void __launch_bounds__(NTH) k_moe_down(uint8_t* ebase, size_t e_row_bytes, const uint8_t* sd, size_t s_row_bytes, const float* gy,
                                                   float* hh, float* dy, float* sy, const float* wn, const float* shg, float* moe, float* ffn,
                                                   float* r, const float* inject, unsigned* cnt, const MoePlan* P, const uint8_t* slab) {
    constexpr int RPB = NTH / TPR;
    __shared__ __align__(16) int8_t hq[NT][FF];
    __shared__ float hd[NT][FF / 32], hs[NT][FF / 32];
    __shared__ bool last;
    const int u = blockIdx.y, nu = P->nu, bx = blockIdx.x;
    int rk[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) rk[j] = u < nu ? P->rank[u][j] : u == nu ? TOPK : -1;
    const int slot = u < nu ? P->slot[u] : 0;
    if (u < nu && P->fill[u] >= 0)
        slot_fill(slab, P->fill[u], ebase + (size_t)slot * SLOT, DOWN_OFF + (size_t)bx * RPB * e_row_bytes, (int)(RPB * e_row_bytes));
#pragma unroll
    for (int j = 0; j < NT; j++) {
        if (rk[j] < 0) continue;
        const float* g = gy + (j * (TOPK + 1) + rk[j]) * 2 * FF;
        for (int i = threadIdx.x; i < FF; i += NTH) {  // a warp holds 32 consecutive values
            const float v = silu_f(g[i]) * g[FF + i];
            float amax = fabsf(v), sum = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = amax / 127.f;
            hq[j][i] = amax == 0.f ? 0 : (int8_t)roundf(v / d);
            if ((i & 31) == 0) { hd[j][i >> 5] = __half2float(__float2half(d)); hs[j][i >> 5] = __half2float(__float2half(sum)); }
            if (bx == 0) hh[(j * (TOPK + 1) + rk[j]) * FF + i] = v;
        }
    }
    __syncthreads();
    const int t = threadIdx.x % TPR, row = bx * RPB + threadIdx.x / TPR;
    float acc[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) acc[j] = 0.f;
    if (u < nu) {
        const uint8_t* wr = ebase + (size_t)slot * SLOT + DOWN_OFF + (size_t)row * e_row_bytes;
        constexpr int QK = QT<T1>::QK, NB = FF / QK;
        for (int i = t; i < NB * 4; i += TPR) {
            const int b = i >> 2;
            const Part<T1> w(wr + (size_t)b * QT<T1>::BYTES, i & 3);
#pragma unroll
            for (int j = 0; j < NT; j++)
                if (rk[j] >= 0) acc[j] += w.dot(hq[j] + b * QK, hd[j] + b * (QK / 32), hs[j] + b * (QK / 32));
        }
    } else if (u == nu) {
        const uint8_t* wr = sd + (size_t)row * s_row_bytes;
        constexpr int QK = QT<T2>::QK, NB = FF / QK;
        for (int i = t; i < NB * 4; i += TPR) {
            const int b = i >> 2;
            const Part<T2> w(wr + (size_t)b * QT<T2>::BYTES, i & 3);
#pragma unroll
            for (int j = 0; j < NT; j++) acc[j] += w.dot(hq[j] + b * QK, hd[j] + b * (QK / 32), hs[j] + b * (QK / 32));
        }
    }
#pragma unroll
    for (int j = 0; j < NT; j++)
        if (rk[j] >= 0) {
            acc[j] = row_reduce<TPR>(acc[j]);
            if (t == 0) (u < nu ? dy + (j * TOPK + rk[j]) * D : sy + j * D)[row] = acc[j];
        }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt + bx, 1u) == gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    if (threadIdx.x == 0) cnt[bx] = 0u;
    for (int k = threadIdx.x; k < RPB; k += NTH) {
        const int i = bx * RPB + k;
#pragma unroll
        for (int j = 0; j < NT; j++) {
            float o = 0.f;
            for (int e = 0; e < TOPK; e++) o += wn[j * TOPK + e] * __ldcg(dy + (j * TOPK + e) * D + i);
            moe[j * D + i] = o;
            const float f = o + __ldcg(sy + j * D + i) * sigm(shg[j]);
            ffn[j * D + i] = f;
            for (int h = 0; h < HC; h++) r[j * R8 + h * D + i] += f * (2.f * sigm(inject[j * HC + h]));
        }
    }
}

// out = sum_k w_k * y_k (rank order) ; shexp_out = sigmoid(g_sh) * y_sh ; ffn = out + shexp_out.
// Also the HC post (k_hc_combine's arithmetic) into r.
__global__ void k_moe_sum(const float* dy, const float* wn, const float* sy, const float* shg, float* moe, float* ffn, float* r,
                          const float* inject) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float o = 0.f;
    for (int k = 0; k < TOPK; k++) o += wn[k] * dy[k * D + i];
    moe[i] = o;
    const float f = o + sy[i] * sigm(shg[0]);
    ffn[i] = f;
    for (int s = 0; s < HC; s++) r[s * D + i] += f * (2.f * sigm(inject[s]));
}

// PLE gate per stream (blockIdx.x): s = sum(rms(key) nk * rms(R) nq) / sqrt(2048); gate = sigmoid(sign(s) sqrt(max(|s|, 1e-6))).
// blockIdx.z: decode column (key, r by R8, gate by HC).
__global__ void k_ple_gate(const float* key, const float* r, const float* nk, const float* nq, float* gate) {
    const int s = blockIdx.x;
    key += blockIdx.z * R8; r += blockIdx.z * R8; gate += blockIdx.z * HC;
    const float *kr = key + s * D, *rr = r + s * D;
    float sk = 0.f, sr = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sk += kr[i] * kr[i];
        sr += rr[i] * rr[i];
    }
    sk = block_reduce(sk, false);
    sr = block_reduce(sr, false);
    const float ik = rsqrtf(sk / D + EPS), ir = rsqrtf(sr / D + EPS);
    float dot = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dot += (kr[i] * ik * nk[s * D + i]) * (rr[i] * ir * nq[s * D + i]);
    dot = block_reduce(dot, false) / sqrtf((float)D);
    if (threadIdx.x == 0) gate[s] = sigm((float)((dot > 0.f) - (dot < 0.f)) * sqrtf(fmaxf(fabsf(dot), 1e-6f)));
}

// gated[s] = value * gate[s]; nrm = rms(gated[s]) * norm_conv. blockIdx.z: decode column (val by D, gate by HC, gated
// and nrm by R8).
__global__ void k_ple_norm(const float* val, const float* gate, const float* nc, float* gated, float* nrm) {
    const int s = blockIdx.x;
    val += blockIdx.z * D; gate += blockIdx.z * HC; gated += blockIdx.z * R8; nrm += blockIdx.z * R8;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = val[i] * gate[s];
        gated[s * D + i] = v;
        ss += v * v;
    }
    ss = block_reduce(ss, false);
    const float sc = rsqrtf(ss / D + EPS);
    for (int i = threadIdx.x; i < D; i += blockDim.x) nrm[s * D + i] = gated[s * D + i] * sc * nc[s * D + i];
}

// Depthwise conv, 4 taps, dilation 3 over [9-row history | nrm] (taps at rows -9, -6, -3, 0), silu; R += gated + conv.
// NT columns in order (nrm, gated, r, conv by R8), the history in registers; it is copy st->cur of hist0 + copy * hstr,
// written per StepState::rot.
template <int NT>
__global__ void k_ple_conv(const float* nrm, const float* gated, const uint16_t* w, float* hist0, size_t hstr, const StepState* sst,
                           float* r, float* conv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= R8) return;
    const int cur = sst->cur, rot = sst->rot;
    float hs[9];
#pragma unroll
    for (int k = 0; k < 9; k++) hs[k] = hist0[cur * hstr + k * R8 + c];
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const float v = hs[0] * f16_f32(w[4 * c]) + hs[3] * f16_f32(w[4 * c + 1]) + hs[6] * f16_f32(w[4 * c + 2]) +
                        nrm[j * R8 + c] * f16_f32(w[4 * c + 3]);
        const float o = silu_f(v);
        conv[j * R8 + c] = o;
        r[j * R8 + c] += gated[j * R8 + c] + o;
#pragma unroll
        for (int k = 0; k < 8; k++) hs[k] = hs[k + 1];
        hs[8] = nrm[j * R8 + c];
        if (rot || j == NT - 1) {
            float* d = hist0 + (rot ? (cur + 1 + j) % 3 : cur) * hstr;
#pragma unroll
            for (int k = 0; k < 9; k++) d[k * R8 + c] = hs[k];
        }
    }
}

// MTP input rows (block per column): [emb ; xn stream s] for each stream s (the memcpys of Engine::mtp).
__global__ void k_mtp_cat(const float* emb, const float* xn, float* cat) {
    const int z = blockIdx.x;
    emb += z * D; xn += z * R8; cat += (size_t)z * HC * 2 * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        for (int s = 0; s < HC; s++) {
            cat[s * 2 * D + i] = emb[i];
            cat[s * 2 * D + D + i] = xn[s * D + i];
        }
}

// ------------------------------------------------------------------------------------------------- prefill kernels
// PLAN.md 3.6. A chunk holds U tokens; per-token buffers are [U][size] rows and the token is blockIdx.y unless noted.
// Each kernel does the decode kernel's arithmetic per token; the matvecs become k_gemm (f16 inputs).

// k_mtp_cat of a chunk, f16 out: emb rows at stride R8 (k_pembed's copies, the first used), xn rows of R8.
__global__ void k_pmtp_cat(const float* emb, const float* xn, __half* cat) {
    const int t = blockIdx.x;
    emb += (size_t)t * R8; xn += (size_t)t * R8; cat += (size_t)t * HC * 2 * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        for (int s = 0; s < HC; s++) {
            cat[s * 2 * D + i] = __float2half(emb[i]);
            cat[s * 2 * D + D + i] = __float2half(xn[s * D + i]);
        }
}

__global__ void k_pembed(const int* toks, const uint8_t* emb, size_t row_bytes, float* R) {  // block per token
    __shared__ float xs[D];
    const int t = blockIdx.x;
    if (threadIdx.x < D / 256) dequant_row(T_Q5_K, emb + (size_t)toks[t] * row_bytes + threadIdx.x * 176, xs + threadIdx.x * 256, 256);
    __syncthreads();
    float* r = R + (size_t)t * R8;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        for (int s = 0; s < HC; s++) r[s * D + i] = xs[i];
}

// k_rms_q8 of stream blockIdx.x (RMS over D, weight row s), f32 and f16 out.
__global__ void k_prms(const float* R, const float* w, float* xn, __half* x16) {
    const size_t o = (size_t)blockIdx.y * R8 + (size_t)blockIdx.x * D;
    float s = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += R[o + i] * R[o + i];
    s = block_reduce(s, false);
    const float sc = rsqrtf(s / D + EPS);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = R[o + i] * sc;
        v *= w[blockIdx.x * D + i];
        v *= 1.f;
        xn[o + i] = v;
        x16[o + i] = __float2half(v);
    }
}

// k_hc_lo, block per token: lo16 [U][n_lo], inject [U][HC].
__global__ void k_plo(const float* y, int ldy, int n_lo, int n_all, __half* lo16, float* inject) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n_all; i += blockDim.x) {
        const float v = y[(size_t)t * ldy + i];
        if (i < n_lo) lo16[(size_t)t * n_lo + i] = __float2half(silu_f(v * 0.25f));
        else inject[t * HC + i - n_lo] = v * 0.25f;
    }
}

__global__ void k_pmixed(const float* xn, const float* gate, float* mixed, __half* m16) {  // grid (D / 256, U)
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t o = (size_t)t * R8;
    float s = 0.f;
    for (int h = 0; h < HC; h++) s += xn[o + h * D + i] * sigm(gate[o + h * D + i]);
    mixed[(size_t)t * D + i] = s * 0.25f;
    m16[(size_t)t * D + i] = __float2half(s * 0.25f);
}

// k_gdn_conv over a chunk: token t's taps are x_{t-3..t}, from the chunk or (index < 0) the 3-row history.
__global__ void k_pconv(const float* qkv, int ldq, const float* w, const float* st, float* out) {  // grid (R8 / 256, U)
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    float x[4];
    for (int k = 0; k < 4; k++) {
        const int tt = t - 3 + k;
        x[k] = tt >= 0 ? qkv[(size_t)tt * ldq + c] : st[(3 + tt) * R8 + c];
    }
    const float v = x[0] * w[4 * c] + x[1] * w[4 * c + 1] + x[2] * w[4 * c + 2] + x[3] * w[4 * c + 3];
    out[(size_t)t * R8 + c] = silu_f(v);
}

// The new history: the last 3 rows of [history | n chunk rows].
__global__ void k_pconv_hist(const float* qkv, int ldq, int n, float* st) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    float x[3];
    for (int k = 0; k < 3; k++) {
        const int tt = n - 3 + k;
        x[k] = tt >= 0 ? qkv[(size_t)tt * ldq + c] : st[(3 + tt) * R8 + c];
    }
    for (int k = 0; k < 3; k++) st[k * R8 + c] = x[k];
}

// Per (token, k head) GDN inputs of a chunk, for k_pscan: q and k normalised and scaled in place in cv (q̂ = q * qs,
// k̂ = k * ks, the factors of k_gdn_step2), and per (token, v head) {beta, decay, k̂.q̂}. grid (GK, U), GS threads.
__global__ void k_pgdn_prep(float* cv, const float* ba, const float* dt, const float* a, float4* be) {
    const int kh = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    float* c = cv + (size_t)t * R8;
    float q = c[kh * GS + i], k = c[GK * GS + kh * GS + i];
    const float qq = block_reduce(q * q, false), kk = block_reduce(k * k, false);
    q *= rsqrtf(qq / GS + EPS / GS) / sqrtf((float)GS) / sqrtf((float)GS);
    k *= rsqrtf(kk / GS + EPS / GS) / sqrtf((float)GS);
    const float kq = block_reduce(q * k, false);
    c[kh * GS + i] = q;
    c[GK * GS + kh * GS + i] = k;
    if (i < GV / GK) {
        const int h = kh + i * GK;
        const float x = ba[t * 64 + GV + h] + dt[h];
        be[t * GV + h] = make_float4(sigm(ba[t * 64 + h]), expf((x > 20.f ? x : log1pf(expf(x))) * a[h]), kq, 0.f);
    }
}

// k_gdn_step2 over n tokens in order, with k_pgdn_prep's inputs. Block: v head h, rows j0..j0+31; 4 threads a row,
// each with 32 state values in registers (columns 4 (4 m + qt) + e, so the 4 threads of a row read k̂/q̂ without bank
// conflicts). Per token, from the old state S: a = S.k̂, b = S.q̂; then kv = decay a, delta = (v - kv) beta,
// out = decay b + delta k̂.q̂, S = decay S + delta k̂ (k_gdn_step2's math, reordered). Tiles of PT tokens double
// buffered with cp.async. grid GV * GS / 32, 128 threads.
constexpr int PT = 16;
__global__ void __launch_bounds__(128) k_pscan(float* state, const float* cv, const float4* be, int n, float* out) {
    const int h = blockIdx.x / (GS / 32), j0 = blockIdx.x % (GS / 32) * 32, kh = h % GK, tid = threadIdx.x;
    const int r = tid >> 2, qt = tid & 3, j = j0 + r;
    __shared__ __align__(16) float qk[2][PT][2 * GS];  // q̂ | k̂ of head kh
    __shared__ __align__(16) float vs[2][PT][32];
    __shared__ __align__(16) float4 bs[2][PT];
    auto load = [&](int tile, int buf) {
        const int t0 = tile * PT;
        for (int i = tid; i < PT * 2 * GS / 4; i += 128) {
            const int tt = i / (2 * GS / 4), c4 = i % (2 * GS / 4);
            if (t0 + tt < n)
                __pipeline_memcpy_async(&qk[buf][tt][c4 * 4], cv + (size_t)(t0 + tt) * R8 + (c4 < GS / 4 ? kh * GS : GK * GS + kh * GS - GS) + c4 * 4, 16);
        }
        {
            const int tt = tid / 8, c4 = tid % 8;
            if (t0 + tt < n) __pipeline_memcpy_async(&vs[buf][tt][c4 * 4], cv + (size_t)(t0 + tt) * R8 + 2 * GK * GS + h * GS + j0 + c4 * 4, 16);
        }
        if (tid < PT && t0 + tid < n) __pipeline_memcpy_async(&bs[buf][tid], be + (size_t)(t0 + tid) * GV + h, 16);
        __pipeline_commit();
    };
    float* sp = state + (size_t)h * GS * GS + (size_t)j * GS;
    float4 s[8];
#pragma unroll
    for (int m = 0; m < 8; m++) s[m] = reinterpret_cast<const float4*>(sp)[m * 4 + qt];
    const int ntile = (n + PT - 1) / PT;
    load(0, 0);
    for (int tile = 0; tile < ntile; tile++) {
        const int buf = tile & 1;
        if (tile + 1 < ntile) {
            load(tile + 1, buf ^ 1);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();
        const int nt = min(PT, n - tile * PT);
        for (int tt = 0; tt < nt; tt++) {
            const float4* q4 = reinterpret_cast<const float4*>(qk[buf][tt]);
            const float4* k4 = q4 + GS / 4;
            float4 kr[8];
            float a0 = 0.f, a1 = 0.f, b0 = 0.f, b1 = 0.f;
#pragma unroll
            for (int m = 0; m < 8; m++) {
                kr[m] = k4[m * 4 + qt];
                const float4 qv = q4[m * 4 + qt];
                a0 += s[m].x * kr[m].x + s[m].y * kr[m].y;
                a1 += s[m].z * kr[m].z + s[m].w * kr[m].w;
                b0 += s[m].x * qv.x + s[m].y * qv.y;
                b1 += s[m].z * qv.z + s[m].w * qv.w;
            }
            float av = a0 + a1, bv = b0 + b1;
            av += __shfl_xor_sync(0xffffffffu, av, 1);
            bv += __shfl_xor_sync(0xffffffffu, bv, 1);
            av += __shfl_xor_sync(0xffffffffu, av, 2);
            bv += __shfl_xor_sync(0xffffffffu, bv, 2);
            const float4 p = bs[buf][tt];  // beta, decay, k̂.q̂
            const float delta = (vs[buf][tt][r] - p.y * av) * p.x;
            if (qt == 0) out[(size_t)(tile * PT + tt) * GV * GS + h * GS + j] = p.y * bv + delta * p.z;
#pragma unroll
            for (int m = 0; m < 8; m++) {
                s[m].x = fmaf(p.y, s[m].x, delta * kr[m].x);
                s[m].y = fmaf(p.y, s[m].y, delta * kr[m].y);
                s[m].z = fmaf(p.y, s[m].z, delta * kr[m].z);
                s[m].w = fmaf(p.y, s[m].w, delta * kr[m].w);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 8; m++) reinterpret_cast<float4*>(sp)[m * 4 + qt] = s[m];
}

__global__ void k_pgdn_norm(const float* o, const float* w, const float* z, int ldz, __half* y16) {  // grid (GV, U), GS threads
    const int h = blockIdx.x, j = threadIdx.x, t = blockIdx.y;
    const float x = o[(size_t)t * GV * GS + h * GS + j];
    const float s = block_reduce(x * x, false);
    y16[(size_t)t * GV * GS + h * GS + j] = __float2half(x * rsqrtf(s / GS + EPS) * w[j] * sigm(z[(size_t)t * ldz + h * GS + j]));
}

__global__ void k_pcombine(float* R, const float* out, const float* inject) {  // grid (R8 / 256, U)
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    R[(size_t)t * R8 + i] += out[(size_t)t * D + i % D] * (2.f * sigm(inject[t * HC + i / D]));
}

// Y[m][n] = sum_k X[m][k] W[n][k], all f32 (router and shexp gate: routing is sensitive to rounding). 64 x 64 tiles,
// k steps of 16, 256 threads with 4 x 4 outputs each. K % 16 == 0.
__global__ void __launch_bounds__(256) k_sgemm(const float* X, int ldx, const float* W, int ldw, float* Y, int ldy, int M, int N, int K) {
    __shared__ float xs[16][64 + 4], ws[16][64 + 4];
    const int t = threadIdx.x, tx = t % 16, ty = t / 16, m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = t; i < 64 * 16; i += 256) {
            const int r = i / 16, k = i % 16;
            xs[k][r] = m0 + r < M ? X[(size_t)(m0 + r) * ldx + k0 + k] : 0.f;
            ws[k][r] = n0 + r < N ? W[(size_t)(n0 + r) * ldw + k0 + k] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; k++) {
            float av[4], bv[4];
            for (int i = 0; i < 4; i++) { av[i] = xs[k][ty * 4 + i]; bv[i] = ws[k][tx * 4 + i]; }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            const int m = m0 + ty * 4 + i, n = n0 + tx * 4 + j;
            if (m < M && n < N) Y[(size_t)m * ldy + n] = acc[i][j];
        }
}

// k_attn_part for the 8 q heads of a kv group at once (prefill tokens past the dense range): block (group, split,
// token) reads each selected cell's K and V once instead of once per head. Same arithmetic and order per head as
// k_attn_part, so the same bits; k_attn_red merges the splits.
__global__ void __launch_bounds__(256) k_pattn_g(const float* q, const __half* Kc, const __half* Vc, const int* cells_sel,
                                                 const int* n_sel, const StepState* st, float scale, float* pm, float* pl, float* po) {
    constexpr int HPG = NH / NKV;
    const int g = blockIdx.x, sp = blockIdx.y, z = blockIdx.z, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int pos = st->pos + z;
    q += (size_t)z * NH * HD; cells_sel += (size_t)z * (QSA_DENSE_MAX + 1); n_sel += z;
    pm += (size_t)z * NH * ASPL; pl += (size_t)z * NH * ASPL; po += (size_t)z * NH * ASPL * HD;
    const bool dense = pos + 1 <= QSA_DENSE_MAX;
    const int n = dense ? pos + 1 : *n_sel, c0 = sp * ACH, nc = min(ACH, n - c0);
    if (nc <= 0) {
        if (t < HPG) pm[(size_t)(g * HPG + t) * ASPL + sp] = -INFINITY;
        return;
    }
    __shared__ float sc[HPG][ACH];
    __shared__ int cell[ACH];
    if (t < nc) cell[t] = dense ? c0 + t : cells_sel[c0 + t];
    float4 qa[HPG], qb[HPG];
#pragma unroll
    for (int hh = 0; hh < HPG; hh++) {
        qa[hh] = reinterpret_cast<const float4*>(q + (g * HPG + hh) * HD)[2 * lane];
        qb[hh] = reinterpret_cast<const float4*>(q + (g * HPG + hh) * HD)[2 * lane + 1];
    }
    __syncthreads();
    for (int c = warp; c < nc; c += 8) {  // warp per cell; lane holds dims 8*lane .. 8*lane+7
        const uint4 kv = *reinterpret_cast<const uint4*>(Kc + ((size_t)cell[c] * NKV + g) * HD + 8 * lane);
        const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x)), k1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
        const float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kv.z)), k3 = __half22float2(*reinterpret_cast<const __half2*>(&kv.w));
#pragma unroll
        for (int hh = 0; hh < HPG; hh++) {
            const float4 q0 = qa[hh], q1 = qb[hh];
            float a = q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y + q1.x * k2.x + q1.y * k2.y + q1.z * k3.x + q1.w * k3.y;
            for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) sc[hh][c] = a * scale;
        }
    }
    __syncthreads();
    {  // warp hh: the max and exp of head hh
        float m = -INFINITY;
        for (int c = 0; c < nc; c++) m = fmaxf(m, sc[warp][c]);
        __syncwarp();
        for (int c = lane; c < nc; c += 32) sc[warp][c] = expf(sc[warp][c] - m);
        if (lane == 0) pm[(size_t)(g * HPG + warp) * ASPL + sp] = m;
    }
    __syncthreads();
    float o[HPG];
#pragma unroll
    for (int hh = 0; hh < HPG; hh++) o[hh] = 0.f;
    for (int c = 0; c < nc; c++) {
        const float v = __half2float(Vc[((size_t)cell[c] * NKV + g) * HD + t]);
#pragma unroll
        for (int hh = 0; hh < HPG; hh++) o[hh] += sc[hh][c] * v;
    }
#pragma unroll
    for (int hh = 0; hh < HPG; hh++) po[((size_t)(g * HPG + hh) * ASPL + sp) * HD + t] = o[hh];
    if (t < HPG) {
        float l = 0.f;
        for (int c = 0; c < nc; c++) l += sc[t][c];
        pl[(size_t)(g * HPG + t) * ASPL + sp] = l;
    }
}

// Dense causal attention of prefill tokens (pos + 1 <= 2051, every cell visible): block (q head h, tile of FQ query
// tokens), 256 threads, online softmax over FC-cell tiles of the f16 K/V cache, then out * sigmoid(gate) as f16
// (k_attn_red's epilogue). Thread (qi, ci) takes one score; in P.V thread d owns output dim d of the FQ queries.
constexpr int FQ = 16, FC = 16;
__global__ void __launch_bounds__(256) k_pflash(const float* q, const __half* Kc, const __half* Vc, const float* gate, int p0, int n,
                                                float scale, __half* y16) {
    const int h = blockIdx.x, g = h / (NH / NKV), t0 = blockIdx.y * FQ, tid = threadIdx.x, qi = tid / FC, ci = tid % FC;
    __shared__ float qs[FQ][HD];
    __shared__ __align__(16) __half ks[FC][HD + 8];
    __shared__ __align__(16) __half vs[FC][HD];
    __shared__ float ps[FQ][FC + 1];
    __shared__ float alpha[FQ];
    const int nq = min(FQ, n - t0);
    for (int i = tid; i < FQ * HD; i += 256) {
        const int r = i / HD, d = i % HD;
        qs[r][d] = r < nq ? q[(size_t)(t0 + r) * NH * HD + h * HD + d] : 0.f;
    }
    const int my_pos = p0 + t0 + min(qi, nq - 1), last = p0 + t0 + nq - 1;
    float m = -INFINITY, l = 0.f, o[FQ];
    for (int r = 0; r < FQ; r++) o[r] = 0.f;
    for (int c0 = 0; c0 <= last; c0 += FC) {
        __syncthreads();
        for (int i = tid; i < FC * HD / 8; i += 256) {  // K and V tiles, 16 bytes per load
            const int c = i / (HD / 8), d8 = (i % (HD / 8)) * 8, cell = c0 + c;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = kv;
            if (cell <= last) {
                kv = *(const uint4*)(Kc + ((size_t)cell * NKV + g) * HD + d8);
                vv = *(const uint4*)(Vc + ((size_t)cell * NKV + g) * HD + d8);
            }
            *(uint4*)&ks[c][d8] = kv;
            *(uint4*)&vs[c][d8] = vv;
        }
        __syncthreads();
        float a = 0.f;
        for (int d = 0; d < HD; d += 2) {
            const float2 k2 = __half22float2(*(const __half2*)&ks[ci][d]);
            a += qs[qi][d] * k2.x + qs[qi][d + 1] * k2.y;
        }
        const float sc = c0 + ci <= my_pos ? a * scale : -INFINITY;
        float mx = sc;
        for (int o2 = FC / 2; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
        const float mn = fmaxf(m, mx);  // finite: cell c0 <= my_pos always holds for the first tile
        const float pexp = sc == -INFINITY ? 0.f : expf(sc - mn);
        float sum = pexp;
        for (int o2 = FC / 2; o2; o2 >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o2);
        const float al = m == -INFINITY ? 0.f : expf(m - mn);
        l = l * al + sum;
        m = mn;
        ps[qi][ci] = pexp;
        if (ci == 0) alpha[qi] = al;
        __syncthreads();
        for (int r = 0; r < FQ; r++) {
            float acc = o[r] * alpha[r];
            for (int c = 0; c < FC; c++) acc += ps[r][c] * __half2float(vs[c][tid]);
            o[r] = acc;
        }
    }
    __syncthreads();
    if (ci == 0) alpha[qi] = l;  // the row sums, for the epilogue
    __syncthreads();
    for (int r = 0; r < nq; r++) {
        const size_t i = (size_t)(t0 + r) * NH * HD + h * HD + tid;
        y16[i] = __float2half(o[r] / alpha[r] * sigm(gate[i]));
    }
}

// MoE routing of a chunk: counts per expert, offsets (exclusive sum, in expert order), then the pair list: pair p =
// (token, rank) sorted by expert; pair_of[t * TOPK + r] = p. The order inside an expert's rows does not change any
// result (every GEMM row is computed alone, and k_pmoe_sum adds in rank order).
__global__ void k_pcount(const int* ids, int n, int* cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&cnt[ids[i]], 1);
}
__global__ void k_poff(const int* cnt, int* off, int* cur) {  // NEXP threads
    __shared__ int sh[NEXP];
    const int e = threadIdx.x;
    sh[e] = cnt[e];
    __syncthreads();
    if (e == 0) {
        int acc = 0;
        for (int k = 0; k < NEXP; k++) { const int c = sh[k]; sh[k] = acc; acc += c; }
    }
    __syncthreads();
    off[e] = sh[e];
    cur[e] = 0;
}
__global__ void k_pscatter(const int* ids, int n, const int* off, int* cur, int* pair_tok, int* pair_of) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;  // i = t * TOPK + rank
    if (i >= n) return;
    const int e = ids[i], p = off[e] + atomicAdd(&cur[e], 1);
    pair_tok[p] = i / TOPK;
    pair_of[i] = p;
}

// k_moe_sum per token (grid (D / 256, U)): rank-order sum of the expert rows, the gated shared expert, HC post into R.
__global__ void k_pmoe_sum(const float* dy, const int* pair_of, const float* wn, const float* sy, const float* shg, float* R,
                           const float* inject) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    float o = 0.f;
    for (int k = 0; k < TOPK; k++) o += wn[t * TOPK + k] * dy[(size_t)pair_of[t * TOPK + k] * D + i];
    const float f = o + sy[(size_t)t * D + i] * sigm(shg[t]);
    for (int s = 0; s < HC; s++) R[(size_t)t * R8 + s * D + i] += f * (2.f * sigm(inject[t * HC + s]));
}

// PLE of a chunk. IQ4_NL rows (mapped stage, [U][16 rows]) -> f16, one 32-value block per thread.
__global__ void k_pdq_nl(const uint8_t* src, int nblk, __half* y16) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblk) return;
    float y[32];
    dq_iq4_nl(src + (size_t)b * 18, y);
    for (int i = 0; i < 32; i++) y16[(size_t)b * 32 + i] = __float2half(y[i]);
}
__global__ void k_pple_gate(const float* key, const float* R, const float* nk, const float* nq, float* gate) {  // grid (HC, U)
    const int s = blockIdx.x, t = blockIdx.y;
    const float *kr = key + (size_t)t * R8 + s * D, *rr = R + (size_t)t * R8 + s * D;
    float sk = 0.f, sr = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        sk += kr[i] * kr[i];
        sr += rr[i] * rr[i];
    }
    sk = block_reduce(sk, false);
    sr = block_reduce(sr, false);
    const float ik = rsqrtf(sk / D + EPS), ir = rsqrtf(sr / D + EPS);
    float dot = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dot += (kr[i] * ik * nk[s * D + i]) * (rr[i] * ir * nq[s * D + i]);
    dot = block_reduce(dot, false) / sqrtf((float)D);
    if (threadIdx.x == 0) gate[t * HC + s] = sigm((float)((dot > 0.f) - (dot < 0.f)) * sqrtf(fmaxf(fabsf(dot), 1e-6f)));
}
__global__ void k_pple_norm(const float* val, const float* gate, const float* nc, float* gated, float* nrm) {  // grid (HC, U)
    const int s = blockIdx.x, t = blockIdx.y;
    const size_t o = (size_t)t * R8 + s * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = val[(size_t)t * D + i] * gate[t * HC + s];
        gated[o + i] = v;
        ss += v * v;
    }
    ss = block_reduce(ss, false);
    const float sc = rsqrtf(ss / D + EPS);
    for (int i = threadIdx.x; i < D; i += blockDim.x) nrm[o + i] = gated[o + i] * sc * nc[s * D + i];
}
// k_ple_conv over a chunk: taps at rows t-9, t-6, t-3, t of [9-row history | chunk]; R += gated + silu(conv).
__global__ void k_pple_conv(const float* nrm, const float* gated, const uint16_t* w, const float* hist, float* R) {  // grid (R8/256, U)
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    float x[4];
    for (int k = 0; k < 4; k++) {
        const int tt = t - 9 + 3 * k;
        x[k] = tt >= 0 ? nrm[(size_t)tt * R8 + c] : hist[(9 + tt) * R8 + c];
    }
    const float v = x[0] * f16_f32(w[4 * c]) + x[1] * f16_f32(w[4 * c + 1]) + x[2] * f16_f32(w[4 * c + 2]) + x[3] * f16_f32(w[4 * c + 3]);
    R[(size_t)t * R8 + c] += gated[(size_t)t * R8 + c] + silu_f(v);
}
__global__ void k_pple_hist(const float* nrm, int n, float* hist) {  // the last 9 rows of [history | n chunk rows]
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    float x[9];
    for (int k = 0; k < 9; k++) {
        const int tt = n - 9 + k;
        x[k] = tt >= 0 ? nrm[(size_t)tt * R8 + c] : hist[(9 + tt) * R8 + c];
    }
    for (int k = 0; k < 9; k++) hist[k * R8 + c] = x[k];
}

// ------------------------------------------------------------------------------------------------- host side
struct Wt {
    const uint8_t* p = nullptr;  // device pointer (VRAM arena or mapped slab)
    int type = -1;
    int64_t cols = 0, rows = 0;
    size_t row_bytes = 0;
    const uint8_t* d = nullptr;  // Q6_K repacked (output.weight, DESIGN.md 11 spike): p = rows x nb x 208 quant bytes, d = the halves
    const float* f() const { return (const float*)p; }
};

int qk_of(int type) { return type == T_Q8_0 || type == T_IQ4_NL ? 32 : 256; }

void write_npy(const std::string& path, const void* data, const std::vector<int64_t>& shape, const char* descr) {
    std::string s = "(";
    for (size_t d = 0; d < shape.size(); d++) s += std::to_string(shape[d]) + (shape.size() == 1 ? "," : d + 1 < shape.size() ? ", " : "");
    s += ")";
    std::string hdr = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + s + ", }";
    while ((10 + hdr.size() + 1) % 64) hdr += ' ';
    hdr += '\n';
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { logf("q4e: cannot write %s", path.c_str()); exit(1); }
    const unsigned short n = (unsigned short)hdr.size();
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&n, 2, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    int64_t count = 1;
    for (int64_t v : shape) count *= v;
    fwrite(data, 4, (size_t)count, f);
    fclose(f);
}

// A float32 .npy, all of it (refdump writes these). Returns false if missing.
bool read_npy(const std::string& path, std::vector<float>& out) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    unsigned short n = 0;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "\x93NUMPY", 6) || fread(&n, 2, 1, f) != 1) { fclose(f); return false; }
    std::string hdr(n, ' ');
    if (fread(&hdr[0], 1, n, f) != n || hdr.find("'<f4'") == std::string::npos) { fclose(f); return false; }
    const long start = ftell(f);
    fseek(f, 0, SEEK_END);
    const long end = ftell(f);
    fseek(f, start, SEEK_SET);
    out.resize((size_t)(end - start) / 4);
    const bool ok = fread(out.data(), 4, out.size(), f) == out.size();
    fclose(f);
    return ok;
}

struct Layer {
    bool attn = false;
    int gi = -1, ai = -1;  // index among GDN layers / attention layers
    Wt hc_attn_norm, hc_attn_down, hc_attn_up, hc_ffn_norm, hc_ffn_down, hc_ffn_up;
    Wt qkvz, ba, conv, dt, a, ssm_norm, ssm_out;          // GDN
    Wt q, k, v, q_norm, k_norm, o, idx_k, idx_q, idx_kn, idx_qn;  // attention + QSA indexer
    Wt router, shexp_gate, up_s, gate_s, down_s, gate_e, up_e, down_e;
};

class Engine {
  public:
    Gguf g;
    std::thread ple_touch_;  // maps the PLE table's pages in the background after load
    std::atomic<bool> stop_touch_{false};
    ~Engine() {
        stop_touch_ = true;
        if (ple_touch_.joinable()) ple_touch_.join();
    }
    int n_ctx = 0;
    std::vector<Layer> L;
    Wt mtp_eh, mtp_enorm, mtp_hnorm, mtp_head_norm, mtp_head_down, mtp_head_up;
    Wt tok_embd, out_w, out_hc_norm, out_hc_down, out_hc_up, ple_key, ple_value, ple_nk, ple_nq, ple_nc, ple_conv;
    const GgufTensor* ple_table = nullptr;
    std::vector<uint64_t> ple_mult;
    std::vector<int64_t> ple_off, ple_vocab;
    float theta_scale = 0.f;

    // dump / feed
    std::regex dump_re;
    bool dumping = false;
    std::unordered_map<std::string, std::vector<float>> dumps;
    std::unordered_map<std::string, bool> dump_int;
    std::vector<std::string> dump_order;
    std::string feed_dir;
    std::unordered_map<std::string, std::vector<float>> feed;
    int tok_index = 0;  // row in the dump / feed files

    bool load(const std::string& path, int ctx, int cache_mib, std::string& err, int ubatch = 0);
    int ub = 0;  // prefill chunk in tokens (load's ubatch); 0: no prefill buffers, prefill() runs decode steps
    // Prefill (PLAN.md 3.6): toks at positions pos0.. in chunks of up to ub tokens; afterwards the decode state is the
    // state after n decode steps (up to rounding). The last token's output goes to logits_host or top_l / top_i as in
    // step(); row_cb (kld, ub > 0 only): the logits of every row i >= cb_from.
    // chunk_end(p): after each chunk but the last, with the position reached (mid-prompt snapshots).
    void prefill(const int32_t* toks, int n, int pos0, float* logits_host, float* top_l = nullptr, int* top_i = nullptr,
                 const std::function<void(int, const float*)>& row_cb = nullptr, int cb_from = 0,
                 const std::function<void(int)>& chunk_end = nullptr);
    void reset();
    void step(int token, int pos, float* logits_host, float* top_l = nullptr, int* top_i = nullptr);  // top: TOPN candidates
    // rot: every column's recurrent state is kept (column j's in copy (cur + 1 + j) % 3); keep_columns picks one.
    void step_n(const int32_t* toks, int nt, int pos, float* logits_host, float* top_l = nullptr, int* top_i = nullptr, bool head_all = false,
                bool rot = false);
    void keep_columns(int nt, int n_keep);
    int mtp_cols(const int32_t* toks, const float* h, int nt, int pos0, bool kv_only);
    void mtp_work(const float* h, int nt, int pos0, bool kv_only);  // mtp_cols' device work after the StepState copy
    void verify(const int32_t* toks, int nt, int pos, float* top_l, int* top_i);
    int commit(int n_keep, int next, int32_t* drafts, int max_d);
    void p_mtp_fill(int m);
    void append(const int32_t* toks, int n, int pos0);
    void state_to_copy0();
    void fetch_logits(float* out);
    void fetch_logits_col(int c, float* out);  // all logits of the last step
    bool mtp_on = false;              // also run blk.40 after each trunk step (MTP-context logits)
    bool sparse_up_ = false;          // this chunk uploads only the experts it routes to (p_moe)
    // Chunks of up to this many tokens (job 49: sparse 128 tokens 266 ms vs 484 ms, 512 tokens 420 vs 470).
    int sparse_up_max_ = getenv("Q4E_SPARSE_UP") ? atoi(getenv("Q4E_SPARSE_UP")) : 512;
    bool mtp_draft = false;           // set before load: MTP drafting (blk.40 experts in VRAM, MTP KV filled in prefill)
    bool use_graph = true;            // one CUDA graph per step (off while dumping or feeding)
    unsigned long long hits() const;
    int cache_slots() const { return cache_.nslots; }
    unsigned long long misses() const;
    float* mtp_logits_host = nullptr; // where mtp() writes its logits (null: not copied)
    void write_dumps(const std::string& dir) const;
    // Prompt cache (PLAN.md 3.9): the recurrent state (conv, GDN, PLE history, h_last) to / from host memory, and the
    // positional KV + indexer rows below n of all 11 attention layers (a host state's copy).
    size_t snap_bytes() const;
    void snap_save(void* dst);
    void snap_load(const void* src, const int32_t* toks, int n);  // toks: the n tokens the snapshot covers
    size_t kv_bytes(int n) const;
    void kv_copy(int n, void* host, bool save);
    int gemm_test();       // q4e gemmtest: the prefill GEMM against an f32 reference on real weights of each type

  private:
    uint8_t *arena_ = nullptr, *slab_h_ = nullptr, *slab_d_ = nullptr, *ple_stage_h_ = nullptr, *ple_stage_d_ = nullptr;
    std::vector<float*> scratch_;
    Q8Act q8_{};
    float *R_, *x_, *xn_, *loinj_, *lo_, *inject_, *gate8_, *mixed_, *blk_, *qkvz_, *ba_, *beta_, *g_, *craw_, *cout_, *qkn_,
        *gout_, *fin_, *qf_, *kk_, *vv_, *qr_, *agate_, *knr_, *apre_, *agated_, *apm_, *apl_, *apo_, *rl_, *probs_, *wn_, *gy_, *hh_,
        *dy_, *sy_, *shg_, *moe_, *ffn_, *emb_, *pkey_, *pval_, *pgate_, *pgated_, *pnrm_, *pconv_, *phist_, *logits_;
    int *eids_ = nullptr, *sids_ = nullptr, *cells_ = nullptr, *ncells_ = nullptr;
    unsigned* done_ = nullptr;  // k_router_mv's finished-block count (0 between launches)
    unsigned* mcnt_ = nullptr;  // k_moe_down's finished slots per row group (0 between launches)
    cudaStream_t st_ = nullptr;
    StepState *state_h_ = nullptr, *state_d_ = nullptr;  // pinned host / device
    float* logits_h_ = nullptr;                          // pinned
    std::map<int, cudaGraphExec_t> gexec_;               // by graph_key(nt, mode, head_all)
    std::map<int, cudaGraphExec_t> mgexec_;              // mtp_cols graphs, by (kv_only, h buffer, nt)
    int nt_ = 1;               // columns of the step being recorded (1 outside batched steps)
    bool head_all_ = false;    // the head for every column (MTP verify), else for the last one
    int last_col_ = 0;         // the column of the last head output (fetch_logits)
    int cur_ = 0;              // the recurrent states' current copy (StepState::cur)
    MoePlan* plan_d_ = nullptr;

  public:
    // M6 predictor study (q4e predict, PLAN.md 3.5 M6 prefetch): per layer, router L+1 on layer L's FFN input (logits),
    // and layer L's experts and MoePlan (its misses), recorded in eager steps. Null: off.
    float* st_pred_ = nullptr;
    int* st_eids_ = nullptr;
    MoePlan* st_plan_ = nullptr;

  private:
    // copy strides of the recurrent states (StepState::cur / rot)
    static constexpr size_t kConvCopy = (size_t)30 * 3 * R8, kSsmCopy = (size_t)30 * GV * GS * GS, kHistCopy = (size_t)9 * R8;
    unsigned long long* topc_ = nullptr;
    float* top_d_ = nullptr;                             // TOPN logits, then TOPN ids
    float* top_h_ = nullptr;                             // pinned
    Cache cache_;
    uint8_t* trunk_d_ = nullptr;                         // slab: 40 x 256 trunk expert slots (device view)
    float *kraw_ = nullptr, *iq_ = nullptr, *iscore_ = nullptr, *hcur_ = nullptr, *hlast_ = nullptr, *mtp_cat_ = nullptr;
    float* hseq_ = nullptr;     // [h of pos - 1 ; the verify step's trunk h rows] (MTP pairs)
    StepState* mst_h_ = nullptr;  // pinned ring of 64 StepStates: MTP calls queue without a sync between them
    int mst_i_ = 0, vpos_ = 0, vnt_ = 0;
    int32_t vtoks_[NTMAX] = {};
    __half *KR_ = nullptr, *KP_ = nullptr;
    float *conv_st_ = nullptr, *ssm_st_ = nullptr;
    __half *Kc_ = nullptr, *Vc_ = nullptr;
    std::vector<int32_t> hist_tokens_;
    int cur_pos_ = 0;  // host copy of the step's pos (dumps only; kernels read state_d_)

    float* buf(size_t n) {
        float* p;
        CK(cudaMalloc(&p, n * 4));
        CK(cudaMemset(p, 0, n * 4));
        scratch_.push_back(p);
        return p;
    }
    bool want(const std::string& name) const {  // the regex sees the name without its "#n" suffix, as in refdump
        return dumping && std::regex_search(name.substr(0, name.find('#')), dump_re);
    }
    void dump(const std::string& name, const void* dev, size_t n, bool is_int = false);
    void feed_r(const std::string& name);
    void quant(const float* x, int n, Q8Act a);
    void mv(const Wt& w, const float* x, float* y, int rows = -1);   // quantizes x itself when w is quantized
    void mvq(const Wt& w, Q8Act a, float* y, int rows, const int32_t* ids = nullptr, int slots = 1, int act_stride = 0,
             size_t expert_bytes = 0, float* hc_r = nullptr, const float* hc_inject = nullptr, int ystride = 0, int nt = 1, int ycol = 0);
    void mvq_n(std::initializer_list<std::pair<const Wt*, float*>> ws, Q8Act a, int rows = -1, int nt = 1);
    void hc_mix(const Wt& norm, const Wt& down, const Wt& up, const std::string& sfx, int c0 = 0, int n = 0);
    void gdn(const Layer& l, int il);
    void attention(const Layer& l, int il, int pos, bool kv_only = false);
    void moe(const Layer& l, int il);
    void ple_gather();          // host: this token's 16 PLE rows into the mapped stage
    void ple(int il);           // device part
    void run_step(int mode);    // the device work of one step (captured into the graph); mode 1: logits copy, 2: top-k copy
    void run_layer(const Layer& l, int il, int pos);
    void mtp(int token, int pos, float* logits_host);
    Q8Act q8at(int off) const { return {q8_.q + off, q8_.d + off / 32, q8_.s + off / 32}; }
    void head(int mode);        // output HC mix and logits of R_; mode 1: logits to host, 2: top-k to host
    void ple_gather_at(int n, uint8_t* dst);  // the 16 PLE rows of history token n - 1

    // prefill (PLAN.md 3.6)
    static constexpr int PSB = 64;  // attention sub-batch (tokens per launch of the split-K kernels)
    static constexpr int RB = 16;   // staging ring: slots per batch
    float *pR_ = nullptr, *pMIX_ = nullptr, *pLI_ = nullptr, *pINJ_ = nullptr, *pB_ = nullptr;  // pB_: per-phase scratch
    __half *pX16_ = nullptr, *pMIX16_ = nullptr;  // f16 GEMM inputs
    int* ptok_d_ = nullptr;
    StepState *pst_h_ = nullptr, *pst_d_ = nullptr;  // [0]: the chunk's first position; [1 + b]: attention sub-batch b
    int n_dense_ = 0;  // chunk tokens that see every cell (attention by k_pflash)
    uint8_t *pstage_h_ = nullptr, *pstage_d_ = nullptr, *ring_ = nullptr;
    int *cnt_h_ = nullptr, *slot_h_ = nullptr;
    int2 *grp_h_ = nullptr, *grp_d_ = nullptr;
    const uint8_t **wp_h_ = nullptr, **wp_d_ = nullptr;
    cudaStream_t cp_ = nullptr;
    cudaEvent_t ev_cnt_ = nullptr;
    // Upload schedule of a chunk: every uncached expert of every layer, layer by layer, in batches of RB, whatever the
    // routing (a chunk of >= ~256 tokens uses nearly every expert of every layer). The copy stream runs up to nbr_
    // batches ahead of the expert GEMMs, so uploads overlap the attention, GDN and HC work too.
    int nbr_ = 0;                                  // ring batches (Q4E_RING, default 12)
    std::vector<cudaEvent_t> ev_full_, ev_free_;   // per ring batch
    std::vector<std::vector<int>> up_batch_;       // batch -> expert ids
    std::vector<int> up_layer0_;                   // layer -> its first batch (size NL + 1)
    int up_next_ = 0;                              // next batch to enqueue on the copy stream
    // Cache update on every prefill chunk (Q4E_NO_WARM turns it off): per layer, uncached experts the chunk uses take
    // free slots (a share of them per layer), then the slots of cached experts it uses less (copied from the ring). The
    // next chunks upload fewer experts and the decode after the prompt does not start cold.
    bool warm_ = false;
    std::vector<uint8_t> used_;                    // [NL * NEXP]: the expert had tokens in the chunk
    std::vector<int> free_slots_;                  // cache slots no expert holds
    void enqueue_upload(int b);
    void prefill_alloc();
    void prefill_chunk(const int32_t* toks, int m, int p0, const std::function<void(int, const float*)>& row_cb, int cb_from, int row0);
    void warm_finish();
    void pgemm(const Wt& w, const __half* X, int ldx, float* Y, int ldy, int m);
    void p_hc(const Wt& norm, const Wt& down, const Wt& up, int m);
    void p_gdn(const Layer& l, int m);
    void p_attn(const Layer& l, int m, bool kv_only = false);
    void p_moe(const Layer& l, int il, int m);
    void p_ple(int m);
};

// Bump allocator over the prefill phase scratch, 256-byte aligned pieces.
struct Bump {
    float* p;
    float* take(size_t n) { float* r = p; p += (n + 63) & ~(size_t)63; return r; }
};

void Engine::dump(const std::string& name, const void* dev, size_t n, bool is_int) {
    if (!want(name)) return;
    auto& v = dumps[name];
    if (v.empty()) { dump_order.push_back(name); dump_int[name] = is_int; }
    const size_t o = v.size();
    v.resize(o + n);
    CK(cudaMemcpy(v.data() + o, dev, n * 4, cudaMemcpyDeviceToHost));
}

void Engine::write_dumps(const std::string& dir) const {
    for (const auto& name : dump_order) {
        const auto& v = dumps.at(name);
        const int64_t rows = tok_index, cols = (int64_t)v.size() / std::max(1, tok_index);
        write_npy(dir + "/" + name + ".npy", v.data(), {rows, cols}, dump_int.at(name) ? "<i4" : "<f4");
    }
    logf("q4e: %zu tensors dumped to %s", dump_order.size(), dir.c_str());
}

// Replace R with llama.cpp's residual for this token, when a feed dir is set and holds `name` (else nothing).
void Engine::feed_r(const std::string& name) {
    if (feed_dir.empty()) return;
    auto it = feed.find(name);
    if (it == feed.end()) {
        std::vector<float> v;
        if (!read_npy(feed_dir + "/" + name + ".npy", v)) v.clear();
        it = feed.emplace(name, std::move(v)).first;
    }
    if (it->second.empty()) return;
    if ((size_t)(tok_index + 1) * R8 > it->second.size()) { logf("q4e: --feed: %s has too few rows", name.c_str()); exit(1); }
    CK(cudaMemcpy(R_, it->second.data() + (size_t)tok_index * R8, R8 * 4, cudaMemcpyHostToDevice));
}

void Engine::quant(const float* x, int n, Q8Act a) { k_quant_q8_1<<<(n + 255) / 256, 256, 0, st_>>>(x, a, n); }

void Engine::mvq(const Wt& w, Q8Act a, float* y, int rows, const int32_t* ids, int slots, int act_stride, size_t expert_bytes,
                 float* hc_r, const float* hc_inject, int ystride, int nt, int ycol) {
    MvArgs m{};
    m.acol = QCOL;
    m.ycol = ycol;
    m.W = w.p;
    m.row_bytes = w.row_bytes;
    m.nb = (int)(w.cols / qk_of(w.type));
    m.nrows = rows;
    m.ids = ids;
    m.expert_bytes = expert_bytes;
    m.act_stride = act_stride;
    m.a = a;
    m.y = y;
    m.hc_r = hc_r;
    m.hc_inject = hc_inject;
    m.ystride = ystride;
    if (w.d) {  // repacked Q6_K (no experts)
        m.Wd = w.d;
        m.row_bytes = (size_t)m.nb * RP<T_Q6_K>::QBYTES;
        mv_launch<T_Q6_K, true>(m, slots, st_, nt);
        return;
    }
    switch (w.type) {
    case T_Q8_0: mv_launch<T_Q8_0, false>(m, slots, st_, nt); break;
    case T_Q4_K: mv_launch<T_Q4_K, false>(m, slots, st_, nt); break;
    case T_Q5_K: mv_launch<T_Q5_K, false>(m, slots, st_, nt); break;
    case T_Q6_K: mv_launch<T_Q6_K, false>(m, slots, st_, nt); break;
    case T_IQ4_XS: mv_launch<T_IQ4_XS, false>(m, slots, st_, nt); break;
    default: logf("q4e: no q8_1 matvec for type %d", w.type); exit(1);
    }
}

// Several weights on the same q8_1 activation in one launch (k_mv segments) when they share type and cols; else one
// mvq each. rows < 0: each weight's own rows.
// nt columns: each output's column stride is its own rows (or rows).
void Engine::mvq_n(std::initializer_list<std::pair<const Wt*, float*>> ws, Q8Act a, int rows, int nt) {
    const Wt& w0 = *ws.begin()->first;
    bool same = ws.size() <= 4 && !w0.d;
    for (const auto& [w, y] : ws) same = same && w->type == w0.type && w->cols == w0.cols && !w->d;
    if (!same) {
        for (const auto& [w, y] : ws) {
            const int r = rows < 0 ? (int)w->rows : rows;
            mvq(*w, a, y, r, nullptr, 1, 0, 0, nullptr, nullptr, 0, nt, r);
        }
        return;
    }
    MvArgs m{};
    m.nb = (int)(w0.cols / qk_of(w0.type));
    m.row_bytes = w0.row_bytes;
    m.a = a;
    m.acol = QCOL;
    const int rpb = 128 / mv_tpr(m.nb);
    int blk = 0;
    for (const auto& [w, y] : ws) {
        const int r = rows < 0 ? (int)w->rows : rows;
        m.sW[m.nseg] = w->p;
        m.sy[m.nseg] = y;
        m.srows[m.nseg] = r;
        m.sycol[m.nseg] = r;
        m.sblk[m.nseg] = blk;
        blk += (r + rpb - 1) / rpb;
        m.nseg++;
    }
    m.sblk[m.nseg] = blk;
    m.nrows = blk * rpb;  // the launch covers every segment's blocks
    switch (w0.type) {
    case T_Q8_0: mv_launch<T_Q8_0, false>(m, 1, st_, nt); break;
    case T_Q4_K: mv_launch<T_Q4_K, false>(m, 1, st_, nt); break;
    case T_Q5_K: mv_launch<T_Q5_K, false>(m, 1, st_, nt); break;
    case T_Q6_K: mv_launch<T_Q6_K, false>(m, 1, st_, nt); break;
    case T_IQ4_XS: mv_launch<T_IQ4_XS, false>(m, 1, st_, nt); break;
    default: logf("q4e: no q8_1 matvec for type %d", w0.type); exit(1);
    }
}

void Engine::mv(const Wt& w, const float* x, float* y, int rows) {
    if (rows < 0) rows = (int)w.rows;
    if (w.type == T_F32 || w.type == T_F16 || w.type == T_BF16) {
        k_mvf<1><<<(rows + 7) / 8, 256, 0, st_>>>(w.p, w.type, w.row_bytes, (int)w.cols, rows, x, y, nullptr, nullptr, 0, 0, 0, 0);
        return;
    }
    quant(x, (int)w.cols, q8_);
    mvq(w, q8_, y, rows);
}

// Leaves q8_ = q8_1(mixed_) for the mixer or FFN that follows (they do not quantize mixed_ again). Columns c0 ..
// c0 + n - 1 (n = 0: the step's nt_ columns from 0).
void Engine::hc_mix(const Wt& norm, const Wt& down, const Wt& up, const std::string& sfx, int c0, int n) {
    if (!n) n = nt_;
    float *R = R_ + c0 * R8, *xn = xn_ + c0 * R8, *loinj = loinj_ + c0 * 512, *inject = inject_ + c0 * HC, *gate = gate8_ + c0 * R8,
          *mixed = mixed_ + c0 * D;
    const Q8Act q8 = q8at(c0 * QCOL);
    const bool fd = down.type == T_Q8_0 && down.cols == R8 && (down.rows + 3) / 4 >= R8 / 128;
    const bool fu = up.type == T_Q6_K && up.cols == 256 && up.rows == R8 && down.rows <= 260;
    if (n != 1 && !(fd && fu)) {  // no batched kernel for this shape (the output head mix): one column at a time
        for (int c = c0; c < c0 + n; c++) hc_mix(norm, down, up, sfx, c, 1);
        return;
    }
    if (fd)
        k_hc_down_rms<<<dim3(((int)down.rows + 3) / 4, 1, n), 256, 0, st_>>>(R, norm.f(), down.p, down.row_bytes, (int)down.rows, xn, loinj);
    else {
        k_rms_q8<<<HC, 1024, 0, st_>>>(R, norm.f(), R8, xn, D, EPS, 1.f, q8);
        mvq(down, q8, loinj, (int)down.rows);
    }
    if (fu) k_hc_up_mix<<<dim3(D / 32, 1, n), 512, 0, st_>>>(up.p, up.row_bytes, loinj, (int)down.rows, xn, inject, gate, mixed, q8);
    else {
        k_hc_lo<<<1, 512, 0, st_>>>(loinj, (int)up.cols, (int)down.rows, lo_, inject, q8);
        mvq(up, q8, gate, (int)up.rows);
        k_hc_mixed<<<D / 256, 256, 0, st_>>>(xn, gate, mixed, q8);
    }
    dump("hc_norm" + sfx, xn_, R8);
    if (down.rows > up.cols) dump("hc_inject" + sfx, inject_, HC);
    dump("hc_gate" + sfx, gate8_, R8);
    dump((sfx.empty() ? "result_norm" : "hc_mixed" + sfx), mixed_, D);
}

void Engine::gdn(const Layer& l, int il) {
    const std::string s = "-" + std::to_string(il);
    const int nt = nt_;
    mvq(l.qkvz, q8_, qkvz_, (int)l.qkvz.rows, nullptr, 1, 0, 0, nullptr, nullptr, 0, nt, 12288);
    const bool fused = !dumping && l.ba.type == T_Q8_0 && l.ba.rows == 64 && l.ba.cols == D;
    if (nt != 1 && !fused) { logf("q4e: batched decode needs the fused GDN path"); exit(1); }
    if (fused) {  // fused (M2): gates and q/k norms inside the warp-per-row step, q8_1 in the norm, HC post in ssm_out
        nt_dispatch(nt, [&](auto c) {
            constexpr int NT = decltype(c)::value;
            k_gdn_conv_ba<NT><<<R8 / 256 + 8, 256, 0, st_>>>(qkvz_, l.conv.f(), conv_st_ + (size_t)l.gi * 3 * R8, kConvCopy, state_d_, craw_,
                                                             cout_, l.ba.p, l.ba.row_bytes, q8_, ba_);
            k_gdn_step2<NT><<<GV * GS / 8, 256, 0, st_>>>(ssm_st_ + (size_t)l.gi * GV * GS * GS, kSsmCopy, state_d_, cout_, ba_, l.dt.f(),
                                                          l.a.f(), gout_);
        });
        k_gdn_norm_q8<<<dim3(GV, 1, nt), GS, 0, st_>>>(gout_, l.ssm_norm.f(), qkvz_ + R8, fin_, q8_);
        mvq(l.ssm_out, q8_, blk_, D, nullptr, 1, 0, 0, R_, inject_, 0, nt, D);
        return;
    }
    mvq(l.ba, q8_, ba_, (int)l.ba.rows);
    k_gdn_conv<<<R8 / 256, 256, 0, st_>>>(qkvz_, l.conv.f(), conv_st_ + (size_t)l.gi * 3 * R8, craw_, cout_);
    k_gdn_gates<<<1, 32, 0, st_>>>(ba_, l.dt.f(), l.a.f(), beta_, g_);
    k_rms<<<2 * GK, GS, 0, st_>>>(cout_, nullptr, 1, qkn_, GS, EPS / GS, 1.f / sqrtf((float)GS));  // q and k heads: l2 norm
    k_gdn_step<<<GV, GS, 0, st_>>>(ssm_st_ + (size_t)l.gi * GV * GS * GS, qkn_, qkn_ + GK * GS, cout_ + 2 * GK * GS, g_, beta_, gout_);
    k_gdn_norm<<<GV, GS, 0, st_>>>(gout_, l.ssm_norm.f(), qkvz_ + R8, fin_);
    mv(l.ssm_out, fin_, blk_);
    k_hc_combine<<<R8 / 256, 256, 0, st_>>>(R_, blk_, inject_);
    dump("linear_attn_qkvz" + s, qkvz_, 12288);
    dump("beta_alpha" + s, ba_, 64);
    dump("gate" + s, g_, GV);
    dump("conv_output_raw" + s, craw_, R8);
    dump("conv_output_silu" + s, cout_, R8);
    dump("q_conv_predelta" + s, qkn_, GK * GS);
    dump("k_conv_predelta" + s, qkn_ + GK * GS, GK * GS);
    dump("attn_output" + s, gout_, GV * GS);
    dump("final_output" + s, fin_, GV * GS);
    dump("linear_attn_out" + s, blk_, D);
}

void Engine::attention(const Layer& l, int il, int pos, bool kv_only) {
    const std::string s = "-" + std::to_string(il);
    const int nt = nt_;  // columns: blockIdx.z of the attention and indexer kernels, as in prefill
    mvq_n({{&l.q, qf_}, {&l.k, kk_}, {&l.v, vv_}}, q8_, -1, nt);
    __half* Kc = Kc_ + (size_t)l.ai * n_ctx * NKV * HD;
    __half* Vc = Vc_ + (size_t)l.ai * n_ctx * NKV * HD;
    k_attn_prep<<<dim3(NH + NKV, 1, nt), HD, 0, st_>>>(qf_, kk_, vv_, l.q_norm.f(), l.k_norm.f(), state_d_, theta_scale, qr_, agate_, knr_,
                                                      Kc, Vc);
    __half* KR = KR_ + (size_t)l.ai * n_ctx * IDX_D;
    __half* KP = KP_ + (size_t)l.ai * (n_ctx / QSA_POOL + 1) * IDX_D;
    const bool idx_one = l.idx_k.type == l.idx_q.type && l.idx_k.cols == l.idx_q.cols && l.idx_k.row_bytes == l.idx_q.row_bytes &&
                         (l.idx_k.type == T_F32 || l.idx_k.type == T_F16 || l.idx_k.type == T_BF16);
    if (nt != 1 && !idx_one) { logf("q4e: batched decode needs float indexer projections"); exit(1); }
    if (idx_one)  // both indexer projections in one launch
        nt_dispatch(nt, [&](auto c) {
            k_mvf<decltype(c)::value><<<(int)(l.idx_k.rows + l.idx_q.rows + 7) / 8, 256, 0, st_>>>(
                l.idx_k.p, l.idx_k.type, l.idx_k.row_bytes, (int)l.idx_k.cols, (int)l.idx_k.rows, mixed_, kraw_, l.idx_q.p, iq_,
                (int)l.idx_q.rows, D, IDX_D, IDX_H * IDX_D);
        });
    else mv(l.idx_k, mixed_, kraw_);
    dump("indexer_k_raw" + s, kraw_, IDX_D);
    // While pos + 1 <= 2051 every visible pool is picked, so QSA equals dense causal attention: the indexer kernels
    // exit at once and k_attn reads cells 0..pos. The choice is made on the device, so one graph serves every pos.
    if (!idx_one) mv(l.idx_q, mixed_, iq_);
    if (nt == 1) k_idx_kq<<<IDX_H + 1, IDX_D, 0, st_>>>(kraw_, l.idx_kn.f(), iq_, l.idx_qn.f(), state_d_, theta_scale, KR, KP, 0);
    else {  // every column's raw key first: a pool a column completes may take raw keys of the columns before it
        k_idx_kq<<<dim3(IDX_H + 1, 1, nt), IDX_D, 0, st_>>>(kraw_, l.idx_kn.f(), iq_, l.idx_qn.f(), state_d_, theta_scale, KR, KP, 1);
        k_idx_kq<<<dim3(IDX_H + 1, 1, nt), IDX_D, 0, st_>>>(kraw_, l.idx_kn.f(), iq_, l.idx_qn.f(), state_d_, theta_scale, KR, KP, 2);
    }
    if (kv_only) return;  // MTP catch-up: the K, V and indexer rows are all it needs
    const int ss = n_ctx / QSA_POOL + 1;
    k_idx_score<<<dim3((n_ctx / QSA_POOL + 7) / 8, 1, nt), 256, 0, st_>>>(iq_, KP, state_d_, iscore_, ss);
    k_idx_select<<<dim3(1, 1, nt), 1024, 0, st_>>>(iscore_, state_d_, cells_, ncells_, ss);
    k_attn_part<<<dim3(NH, ASPL, nt), 256, 0, st_>>>(qr_, Kc, Vc, cells_, ncells_, state_d_, 1.f / 16.f, apm_, apl_, apo_);
    k_attn_red<<<dim3(NH, 1, nt), HD, 0, st_>>>(apm_, apl_, apo_, apre_, agate_, agated_, q8_, nullptr);  // with the output gate and its q8_1
    if (pos + 1 > QSA_DENSE_MAX) dump("indexer_q" + s, iq_, IDX_H * IDX_D);
    mvq(l.o, q8_, blk_, D, nullptr, 1, 0, 0, R_, inject_, 0, nt, D);
    dump("Qcur_full" + s, qf_, 2 * NH * HD);
    dump("Qcur" + s, qr_, NH * HD);
    dump("Kcur" + s + "#1", knr_, NKV * HD);
    dump("Vcur" + s, vv_, NKV * HD);
    dump("attn_pregate" + s, apre_, NH * HD);
    dump("attn_gated" + s, agated_, NH * HD);
    dump("attn_output" + s, blk_, D);
}

void Engine::moe(const Layer& l, int il) {
    const std::string s = "-" + std::to_string(il);
    const int nt = nt_;
    const bool fused_router = il < NL && l.router.type == T_F32 && l.shexp_gate.type == T_F32 && l.router.cols == D &&
                              l.shexp_gate.cols == D && l.shexp_gate.rows == 1;
    Wt ge = l.gate_e, ue = l.up_e, de = l.down_e;
    const bool fused = fused_router && ge.type == T_IQ4_XS && ue.type == T_IQ4_XS && de.type == T_Q4_K && UP_OFF == FF * ge.row_bytes &&
                       l.gate_s.type == T_Q8_0 && l.up_s.type == T_Q8_0 && l.down_s.type == T_Q8_0 && l.gate_s.cols == D &&
                       l.down_s.cols == FF && ge.cols == D && de.cols == FF && 4 * ge.row_bytes % 16 == 0 && 64 * de.row_bytes % 16 == 0;
    if (fused) {  // the whole MoE in three launches; misses copied by the expert's own blocks (MoePlan fills)
        static_assert(D / 256 * 4 == 32 && FF / 256 * 4 == 8, "TPR choices below");
        uint8_t* base = cache_.nslots ? cache_.slots : trunk_d_ + (size_t)il * NEXP * SLOT;
        nt_dispatch(nt, [&](auto c) {
            constexpr int NT = decltype(c)::value;
            k_router_mv<NT><<<RMV_BLOCKS, 256, 0, st_>>>(l.router.f(), l.shexp_gate.f(), mixed_, rl_, shg_, done_, eids_, wn_, probs_, il,
                                                         cache_, plan_d_);
            k_moe_gu<T_IQ4_XS, T_Q8_0, 32, NT><<<dim3(2 * FF / 4, TOPK * NT + 1), 128, 0, st_>>>(base, ge.row_bytes, l.gate_s.p, l.up_s.p,
                                                                                               l.gate_s.row_bytes, q8_, gy_, plan_d_, trunk_d_);
            k_moe_down<T_Q4_K, T_Q8_0, 4, 256, NT><<<dim3(D / 64, TOPK * NT + 1), 256, 0, st_>>>(
                base, de.row_bytes, l.down_s.p, l.down_s.row_bytes, gy_, hh_, dy_, sy_, wn_, shg_, moe_, ffn_, R_, inject_, mcnt_, plan_d_,
                trunk_d_);
        });
        if (st_pred_ && nt == 1) {
            if (il + 1 < NL) mv(L[il + 1].router, mixed_, st_pred_ + (size_t)il * NEXP, NEXP);
            CK(cudaMemcpyAsync(st_eids_ + il * TOPK, eids_, TOPK * 4, cudaMemcpyDeviceToDevice, st_));
            CK(cudaMemcpyAsync(st_plan_ + il, plan_d_, sizeof(MoePlan), cudaMemcpyDeviceToDevice, st_));
        }
        dump("ffn_moe_logits" + s, rl_, NEXP);
        dump("ffn_moe_probs" + s, probs_, NEXP);
        dump("ffn_moe_topk" + s, eids_, TOPK, true);
        dump("ffn_moe_weights_norm" + s, wn_, TOPK);
        dump("ffn_moe_out" + s, moe_, D);
        dump("ffn_shexp" + s, sy_, D);
        dump("ffn_out" + s, ffn_, D);
        return;
    }
    if (nt != 1 || fused_router) { logf("q4e: layer %d: batched decode and the fused router need the fused MoE", il); exit(1); }
    {
        mv(l.router, mixed_, rl_);
        mv(l.shexp_gate, mixed_, shg_);
    }
    size_t eb_gu = (size_t)FF * l.gate_e.row_bytes, eb_d = (size_t)D * l.down_e.row_bytes;
    const int* ids = nullptr;
    if (il < NL) {  // trunk: experts as slots (gate | up | down), in the VRAM cache or else in the slab
        k_router<<<1, NEXP, 0, st_>>>(rl_, eids_, sids_, wn_, probs_, il, cache_);
        uint8_t* base = cache_.nslots ? cache_.slots : trunk_d_ + (size_t)il * NEXP * SLOT;
        if (cache_.nslots) k_xfill<<<16, 1024, 0, st_>>>(cache_.miss, (const uint4*)trunk_d_, (uint4*)cache_.slots);
        ge.p = base; ue.p = base + UP_OFF; de.p = base + DOWN_OFF;
        eb_gu = eb_d = SLOT;
        ids = sids_;
    } else {
        k_topk<<<1, NEXP, 0, st_>>>(rl_, eids_, wn_, probs_);
        ids = eids_;
    }
    // gy_: [slot][gate FF | up FF], slot TOPK = the shared expert. q8_ = q8_1(mixed_) from hc_mix (the router and the
    // shexp gate are float matvecs). In a cache slot up follows gate, so one matvec of 2 FF rows reads both.
    {
        if (ids == sids_ && ue.type == ge.type && ue.row_bytes == ge.row_bytes && UP_OFF == FF * ge.row_bytes) {
            mvq(ge, q8_, gy_, 2 * FF, ids, TOPK, 0, eb_gu);
        } else {
            mvq(ge, q8_, gy_, FF, ids, TOPK, 0, eb_gu, nullptr, nullptr, 2 * FF);
            mvq(ue, q8_, gy_ + FF, FF, ids, TOPK, 0, eb_gu, nullptr, nullptr, 2 * FF);
        }
        mvq_n({{&l.gate_s, gy_ + TOPK * 2 * FF}, {&l.up_s, gy_ + TOPK * 2 * FF + FF}}, q8_, FF);
        k_silu_mul<<<(TOPK + 1) * FF / 256, 256, 0, st_>>>(gy_, hh_, q8_);
        mvq(de, q8_, dy_, D, ids, TOPK, FF, eb_d);
        mvq(l.down_s, q8at(TOPK * FF), sy_, D);
        k_moe_sum<<<D / 256, 256, 0, st_>>>(dy_, wn_, sy_, shg_, moe_, ffn_, R_, inject_);
    }
    dump("ffn_moe_logits" + s, rl_, NEXP);
    dump("ffn_moe_probs" + s, probs_, NEXP);
    dump("ffn_moe_topk" + s, eids_, TOPK, true);
    dump("ffn_moe_weights_norm" + s, wn_, TOPK);
    dump("ffn_moe_out" + s, moe_, D);
    dump("ffn_shexp" + s, sy_, D);
    dump("ffn_out" + s, ffn_, D);
}

// PLE before layer 1's attention mix: n-gram rows of the token history (EOS cut), BF16 key/value, gate, dilated conv.
void Engine::ple_gather() { ple_gather_at((int)hist_tokens_.size(), ple_stage_h_); }

void Engine::ple_gather_at(int n, uint8_t* dst) {
    int32_t ctx[3];
    bool cut = false;
    ctx[0] = hist_tokens_[n - 1];
    for (int s = 1; s < 3; s++) {
        const int32_t tk = n - 1 - s >= 0 ? hist_tokens_[n - 1 - s] : -1;
        cut = cut || tk < 0 || tk == PLE_EOS;
        ctx[s] = cut ? PLE_EOS : tk;
    }
    for (int ng = 2; ng <= 3; ng++) {
        uint64_t mixed = (uint64_t)(int64_t)ctx[0] * ple_mult[0];
        for (int j = 1; j < ng; j++) mixed ^= (uint64_t)(int64_t)ctx[j] * ple_mult[j];
        for (int h8 = 0; h8 < 8; h8++) {
            const int h = (ng - 2) * 8 + h8;
            const uint64_t row = mixed % (uint64_t)ple_vocab[h] + (uint64_t)ple_off[h];
            memcpy(dst + (size_t)h * ple_table->row_bytes, ple_table->data + row * ple_table->row_bytes, ple_table->row_bytes);
        }
    }
}

void Engine::ple(int il) {
    const int nt = nt_;
    k_dequant<<<dim3(1, 1, nt), 64, 0, st_>>>(T_IQ4_NL, ple_stage_d_, 18, 32, emb_, PLE_HEADS * PLE_DIM / 32);
    const auto isf = [](const Wt& w) { return w.type == T_F32 || w.type == T_F16 || w.type == T_BF16; };
    if (nt == 1) {
        mv(ple_key, emb_, pkey_);
        mv(ple_value, emb_, pval_);
    } else if (isf(ple_key) && isf(ple_value)) {
        nt_dispatch(nt, [&](auto c) {
            constexpr int NT = decltype(c)::value;
            k_mvf<NT><<<(int)(ple_key.rows + 7) / 8, 256, 0, st_>>>(ple_key.p, ple_key.type, ple_key.row_bytes, (int)ple_key.cols,
                                                                   (int)ple_key.rows, emb_, pkey_, nullptr, nullptr, 0, D, R8, 0);
            k_mvf<NT><<<(int)(ple_value.rows + 7) / 8, 256, 0, st_>>>(ple_value.p, ple_value.type, ple_value.row_bytes, (int)ple_value.cols,
                                                                     (int)ple_value.rows, emb_, pval_, nullptr, nullptr, 0, D, D, 0);
        });
    } else { logf("q4e: batched decode needs float PLE projections"); exit(1); }
    k_ple_gate<<<dim3(HC, 1, nt), 256, 0, st_>>>(pkey_, R_, ple_nk.f(), ple_nq.f(), pgate_);
    k_ple_norm<<<dim3(HC, 1, nt), 256, 0, st_>>>(pval_, pgate_, ple_nc.f(), pgated_, pnrm_);
    nt_dispatch(nt, [&](auto c) {
        k_ple_conv<decltype(c)::value><<<R8 / 256, 256, 0, st_>>>(pnrm_, pgated_, (const uint16_t*)ple_conv.p, phist_, kHistCopy, state_d_,
                                                                  R_, pconv_);
    });
    const std::string s = "-" + std::to_string(il);
    dump("ple_embd", emb_, D);
    dump("ple_gate" + s, pgate_, HC);
    dump("ple_gated_value" + s, pgated_, R8);
    dump("ple_conv_out" + s, pconv_, R8);
}

// One teacher-forced step. The host part (token history, PLE rows, StepState) runs first; the device part is one CUDA
// graph per step (captured at the first step of each kind, keyed by columns, output mode and head columns), or eager
// launches while dumping or feeding, whose host copies cannot be captured.
void Engine::step(int token, int pos, float* logits_host, float* top_l, int* top_i) { step_n(&token, 1, pos, logits_host, top_l, top_i); }

// nt consecutive tokens at pos .. pos + nt - 1 in one step (PLAN.md 3.3). Outputs (logits or top-k) for the last column,
// or with head_all for every column (nt rows of NVOCAB logits, or of TOPN candidates).
void Engine::step_n(const int32_t* toks, int nt, int pos, float* logits_host, float* top_l, int* top_i, bool head_all, bool rot) {
    if (nt < 1 || nt > NTMAX || (rot && nt > 3)) { logf("q4e: step of %d tokens%s", nt, rot ? " (rot: at most 3)" : ""); exit(1); }
    const size_t prb = (size_t)PLE_HEADS * ple_table->row_bytes;
    for (int j = 0; j < nt; j++) {
        hist_tokens_.push_back(toks[j]);
        ple_gather_at((int)hist_tokens_.size(), ple_stage_h_ + j * prb);
    }
    *state_h_ = StepState{};
    state_h_->pos = pos;
    state_h_->tok = toks[0];
    state_h_->nt = nt;
    state_h_->cur = cur_;
    state_h_->rot = rot;
    for (int j = 0; j < nt; j++) state_h_->toks[j] = toks[j];
    cur_pos_ = pos;
    nt_ = nt;
    head_all_ = head_all && nt > 1;
    const int want = logits_host ? 1 : top_l ? 2 : 0;
    if (!use_graph || dumping || !feed_dir.empty()) {
        if (nt != 1 || rot) { logf("q4e: batched steps need graphs"); exit(1); }
        state_to_copy0();
        run_step(want);
    } else {
        cudaGraphExec_t& ge = gexec_[want + 3 * nt + 16 * head_all_];
        if (!ge) {
            cudaGraph_t gr;
            CK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
            run_step(want);
            CK(cudaStreamEndCapture(st_, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            CK(cudaGraphDestroy(gr));
        }
        CK(cudaGraphLaunch(ge, st_));
    }
    if (mtp_on && nt == 1) {  // MTP at this position: (this token, the trunk h of the previous position) -> logits for position + 2
        CK(cudaMemcpyAsync(hcur_, R_, R8 * 4, cudaMemcpyDeviceToDevice, st_));
        mtp(toks[0], pos, mtp_logits_host);
        CK(cudaMemcpyAsync(hlast_, hcur_, R8 * 4, cudaMemcpyDeviceToDevice, st_));
    }
    CK(cudaStreamSynchronize(st_));
    const int nh = head_all_ ? nt : 1, c0 = head_all_ ? 0 : nt - 1;
    if (want == 1) memcpy(logits_host, logits_h_ + (size_t)c0 * NVOCAB, (size_t)nh * NVOCAB * 4);
    if (want == 2)
        for (int c = 0; c < nh; c++) {
            memcpy(top_l + c * TOPN, top_h_ + (size_t)(c0 + c) * 2 * TOPN, TOPN * 4);
            memcpy(top_i + c * TOPN, top_h_ + (size_t)(c0 + c) * 2 * TOPN + TOPN, TOPN * 4);
        }
    CK(cudaGetLastError());
    tok_index += nt;
    nt_ = 1;
    head_all_ = false;
}

void Engine::fetch_logits(float* out) { fetch_logits_col(last_col_, out); }

void Engine::fetch_logits_col(int c, float* out) {
    CK(cudaMemcpyAsync(logits_h_, logits_ + (size_t)c * NVOCAB, (size_t)NVOCAB * 4, cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    memcpy(out, logits_h_, (size_t)NVOCAB * 4);
}

void Engine::run_step(int mode) {
    CK(cudaMemcpyAsync(state_d_, state_h_, sizeof(StepState), cudaMemcpyHostToDevice, st_));
    k_embed<<<nt_, 256, 0, st_>>>(state_d_, tok_embd.p, tok_embd.row_bytes, x_, R_, cache_.clock);
    dump("hc_init", R_, R8);
    for (int il = 0; il < NL; il++) {
        feed_r(il == 0 ? "hc_init" : "l_last-" + std::to_string(il - 1));
        if (il == 1) ple(il);
        run_layer(L[il], il, cur_pos_);
        dump("l_last-" + std::to_string(il), R_, R8);
    }
    feed_r("h_nextn");
    dump("h_nextn", R_, R8);
    if (mode || dumping) head(mode);  // mode 0 (a prompt token): no output, so no head
}

// Columns: every one of the step's (head_all_) or the last; column c's logits at logits_ + c * NVOCAB.
void Engine::head(int mode) {
    const int c0 = head_all_ ? 0 : nt_ - 1, n = head_all_ ? nt_ : 1;
    last_col_ = c0 + n - 1;
    hc_mix(out_hc_norm, out_hc_down, out_hc_up, "", c0, n);
    if (out_w.type == T_F32 || out_w.type == T_F16 || out_w.type == T_BF16) {
        if (n != 1) { logf("q4e: batched decode needs a quantized output.weight"); exit(1); }
        mv(out_w, mixed_ + c0 * D, logits_ + (size_t)c0 * NVOCAB);
    } else {  // mv's arithmetic, per column: q8_1(mixed), then the matvec
        for (int c = c0; c < c0 + n; c++) quant(mixed_ + c * D, (int)out_w.cols, q8at(c * QCOL));
        mvq(out_w, q8at(c0 * QCOL), logits_ + (size_t)c0 * NVOCAB, (int)out_w.rows, nullptr, 1, 0, 0, nullptr, nullptr, 0, n, NVOCAB);
    }
    dump("result_output", logits_, NVOCAB);
    if (mode == 1)
        CK(cudaMemcpyAsync(logits_h_ + (size_t)c0 * NVOCAB, logits_ + (size_t)c0 * NVOCAB, (size_t)n * NVOCAB * 4, cudaMemcpyDeviceToHost, st_));
    if (mode == 2) {
        for (int c = c0; c < c0 + n; c++) {
            unsigned long long* tc = topc_ + (size_t)c * (TK_N1 + TK_N2) * TOPN;
            float* td = top_d_ + (size_t)c * 2 * TOPN;
            k_head_topk<<<TK_N1, 256, 0, st_>>>(logits_ + (size_t)c * NVOCAB, nullptr, NVOCAB, tc, nullptr, nullptr);
            k_head_topk<<<TK_N2, 256, 0, st_>>>(nullptr, tc, TK_N1 * TOPN, tc + TK_N1 * TOPN, nullptr, nullptr);
            k_head_topk<<<1, 256, 0, st_>>>(nullptr, tc + TK_N1 * TOPN, TK_N2 * TOPN, nullptr, td, (int*)td + TOPN);
        }
        CK(cudaMemcpyAsync(top_h_ + (size_t)c0 * 2 * TOPN, top_d_ + (size_t)c0 * 2 * TOPN, (size_t)n * TOPN * 8, cudaMemcpyDeviceToHost, st_));
    }
}

unsigned long long Engine::hits() const {
    unsigned long long v[2] = {0, 0};
    if (cache_.stats) CK(cudaMemcpy(v, cache_.stats, sizeof v, cudaMemcpyDeviceToHost));
    return v[0];
}
unsigned long long Engine::misses() const {
    unsigned long long v[2] = {0, 0};
    if (cache_.stats) CK(cudaMemcpy(v, cache_.stats, sizeof v, cudaMemcpyDeviceToHost));
    return v[1];
}

void Engine::run_layer(const Layer& l, int il, int pos) {
    const std::string s = "-" + std::to_string(il);
    hc_mix(l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, s);
    if (l.attn) attention(l, il, pos); else gdn(l, il);  // each adds its output into R (HC post)
    dump("hc_combine" + s, R_, R8);
    hc_mix(l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, s + "#1");
    moe(l, il);  // adds the FFN output into R
}

// blk.40 (qwen4exp.cpp build_mtp): per stream s, eh_proj [rms(tok_embd) * enorm ; (rms over all 8192 of h) * hnorm,
// stream s] -> residual stream s; attention + FFN with their HC mixes; the next draft's h; head mix -> output.
void Engine::mtp(int token, int pos, float* logits_host) {
    k_dequant<<<1, D / 256, 0, st_>>>(T_Q5_K, tok_embd.p + (size_t)token * tok_embd.row_bytes, 176, 256, x_, D / 256);
    k_rms<<<1, 256, 0, st_>>>(x_, mtp_enorm.f(), D, emb_, D, EPS, 1.f);
    k_rms<<<1, 1024, 0, st_>>>(hlast_, mtp_hnorm.f(), R8, xn_, R8, EPS, 1.f);
    for (int st = 0; st < HC; st++) {
        CK(cudaMemcpyAsync(mtp_cat_ + (size_t)st * 2 * D, emb_, D * 4, cudaMemcpyDeviceToDevice, st_));
        CK(cudaMemcpyAsync(mtp_cat_ + (size_t)st * 2 * D + D, xn_ + (size_t)st * D, D * 4, cudaMemcpyDeviceToDevice, st_));
    }
    quant(mtp_cat_, HC * 2 * D, q8_);
    mvq(mtp_eh, q8_, R_, D, nullptr, HC, 2 * D, 0);
    dump("mtp_eh_proj", R_, R8);
    run_layer(L[NL], NL, pos);
    dump("h_nextn-mtp", R_, R8);
    hc_mix(mtp_head_norm, mtp_head_down, mtp_head_up, "");
    mv(out_w, mixed_, logits_);
    if (logits_host) CK(cudaMemcpyAsync(logits_host, logits_, (size_t)NVOCAB * 4, cudaMemcpyDeviceToHost, st_));
}

// blk.40 over nt columns (PLAN.md 3.8): pair j = (trunk h row h + j * R8 of position pos0 + j - 1, toks[j] at pos0 + j),
// as Engine::mtp. kv_only: only the MTP KV and indexer rows (catch-up); else (nt == 1) the whole layer and the draft
// head, and the draft (argmax) is returned; R_ is then the h of the next draft. h is read before R_ is written.
int Engine::mtp_cols(const int32_t* toks, const float* h, int nt, int pos0, bool kv_only) {
    if (nt < 1 || nt > NTMAX || (!kv_only && nt != 1)) { logf("q4e: mtp_cols nt %d", nt); exit(1); }
    StepState& ms = mst_h_[mst_i_];
    mst_i_ = (mst_i_ + 1) % 64;
    if (!mst_i_) CK(cudaStreamSynchronize(st_));  // the ring wrapped: its oldest entries must have been copied
    ms = StepState{};
    ms.pos = pos0;
    ms.tok = toks[0];
    ms.nt = nt;
    ms.cur = cur_;
    for (int j = 0; j < nt; j++) ms.toks[j] = toks[j];
    nt_ = nt;
    CK(cudaMemcpyAsync(state_d_, &ms, sizeof(StepState), cudaMemcpyHostToDevice, st_));
    // The rest is position-free device work, captured once per (kv_only, h buffer, nt) as the trunk steps are.
    const int hk = h == hlast_ ? 0 : h == hseq_ ? 1 : h == R_ ? 2 : -1;
    cudaGraphExec_t* ge = use_graph && !dumping && feed_dir.empty() && hk >= 0 ? &mgexec_[kv_only * 64 + hk * 8 + nt] : nullptr;
    int draft = -1;
    if (ge && *ge) CK(cudaGraphLaunch(*ge, st_));
    else {
        if (ge) CK(cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal));
        mtp_work(h, nt, pos0, kv_only);
        if (ge) {
            cudaGraph_t gr;
            CK(cudaStreamEndCapture(st_, &gr));
            CK(cudaGraphInstantiate(ge, gr, 0));
            CK(cudaGraphDestroy(gr));
            CK(cudaGraphLaunch(*ge, st_));
        }
    }
    if (!kv_only) {
        CK(cudaStreamSynchronize(st_));
        memcpy(&draft, top_h_ + TOPN, 4);
    }
    nt_ = 1;
    return draft;
}

void Engine::mtp_work(const float* h, int nt, int pos0, bool kv_only) {
    k_rms<<<nt, 1024, 0, st_>>>(h, mtp_hnorm.f(), R8, xn_, R8, EPS, 1.f);
    k_embed<<<nt, 256, 0, st_>>>(state_d_, tok_embd.p, tok_embd.row_bytes, x_, R_, nullptr);
    k_rms<<<nt, 256, 0, st_>>>(x_, mtp_enorm.f(), D, emb_, D, EPS, 1.f);
    k_mtp_cat<<<nt, 256, 0, st_>>>(emb_, xn_, mtp_cat_);
    quant(mtp_cat_, nt * HC * 2 * D, q8_);
    mvq(mtp_eh, q8_, R_, D, nullptr, HC, 2 * D, 0, nullptr, nullptr, 0, nt, R8);
    const Layer& l = L[NL];
    if (kv_only) {
        hc_mix(l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, "-40");
        attention(l, NL, pos0, true);
    } else {
        run_layer(l, NL, pos0);
        hc_mix(mtp_head_norm, mtp_head_down, mtp_head_up, "", 0, 1);
        mv(out_w, mixed_, logits_);
        k_head_topk<<<TK_N1, 256, 0, st_>>>(logits_, nullptr, NVOCAB, topc_, nullptr, nullptr);
        k_head_topk<<<TK_N2, 256, 0, st_>>>(nullptr, topc_, TK_N1 * TOPN, topc_ + TK_N1 * TOPN, nullptr, nullptr);
        k_head_topk<<<1, 256, 0, st_>>>(nullptr, topc_ + TK_N1 * TOPN, TK_N2 * TOPN, nullptr, top_d_, (int*)top_d_ + TOPN);
        CK(cudaMemcpyAsync(top_h_, top_d_, TOPN * 8, cudaMemcpyDeviceToHost, st_));
    }
}

// MTP verify (PLAN.md 3.8): toks[0] = the sampled token at pos, toks[1..] its drafts. Every column's top-k (nt rows of
// TOPN); every column's recurrent state kept for commit.
void Engine::verify(const int32_t* toks, int nt, int pos, float* top_l, int* top_i) {
    step_n(toks, nt, pos, nullptr, top_l, top_i, true, true);  // ends with a sync
    CK(cudaMemcpyAsync(hseq_, hlast_, R8 * 4, cudaMemcpyDeviceToDevice, st_));
    CK(cudaMemcpyAsync(hseq_ + R8, R_, (size_t)nt * R8 * 4, cudaMemcpyDeviceToDevice, st_));
    vpos_ = pos;
    vnt_ = nt;
    memcpy(vtoks_, toks, nt * 4);
}

// After verify: the first n_keep columns' tokens are the sequence (the last of them gave `next`, at pos + n_keep).
// MTP catch-up over the kept positions, then max_d drafts for the positions after next (fewer only at the context's
// end). A fixed count: an adaptive length (EMAs of acceptance and step cost, PLAN.md 3.8) lost to 1 fixed draft on
// every text of DESIGN.md 14 job 39, as the 3-column verify's extra misses cost about as much as its 0.7 tokens.
int Engine::commit(int n_keep, int next, int32_t* drafts, int max_d) {
    keep_columns(vnt_, n_keep);
    mtp_cols(vtoks_, hseq_, n_keep, vpos_, true);
    CK(cudaMemcpyAsync(hlast_, hseq_ + (size_t)n_keep * R8, R8 * 4, cudaMemcpyDeviceToDevice, st_));
    const int p = vpos_ + n_keep;  // next's position
    max_d = std::max(0, std::min(max_d, n_ctx - 1 - p));
    int nd = 0, t = next;
    for (; nd < max_d; nd++) t = drafts[nd] = mtp_cols(&t, nd ? R_ : hlast_, 1, p + nd, false);  // syncs
    return nd;
}

// A short append (PLAN.md 3.3): NT = 4 steps without output; with MTP drafting, each step's MTP catch-up.
void Engine::append(const int32_t* toks, int n, int pos0) {
    for (int i = 0; i < n; i += NTMAX) {
        const int k = std::min(NTMAX, n - i);
        step_n(toks + i, k, pos0 + i, nullptr);
        if (!mtp_draft) continue;
        CK(cudaMemcpyAsync(hseq_, hlast_, R8 * 4, cudaMemcpyDeviceToDevice, st_));
        CK(cudaMemcpyAsync(hseq_ + R8, R_, (size_t)k * R8 * 4, cudaMemcpyDeviceToDevice, st_));
        mtp_cols(toks + i, hseq_, k, pos0 + i, true);
        CK(cudaMemcpyAsync(hlast_, hseq_ + (size_t)k * R8, R8 * 4, cudaMemcpyDeviceToDevice, st_));
    }
    CK(cudaStreamSynchronize(st_));
}

// The MTP KV of a prefill chunk as GEMMs (mtp_work's kv_only path per token): column t = (token t at p0 + t, the trunk h
// of the position before: hlast_ for t = 0, else pR_ row t - 1). The MTP rows overwrite pR_, so its last row (the
// chunk's h) is left in R_ first. The decode-path version (matvecs, 4 tokens a launch set) took ~0.2 ms a token: a
// 13.8K prompt 7.8 s with MTP against 5.2 s without (DESIGN.md 13).
void Engine::p_mtp_fill(int m) {
    const size_t U = ub;
    Bump b{pB_};
    float *xn = b.take(U * R8), *ex = b.take(U * R8);
    __half* cat16 = (__half*)b.take(U * HC * D);  // [U][HC][2D] halves
    k_rms<<<1, 1024, 0, st_>>>(hlast_, mtp_hnorm.f(), R8, xn, R8, EPS, 1.f);
    if (m > 1) k_rms<<<m - 1, 1024, 0, st_>>>(pR_, mtp_hnorm.f(), R8, xn + R8, R8, EPS, 1.f);
    CK(cudaMemcpyAsync(R_, pR_ + (size_t)(m - 1) * R8, R8 * 4, cudaMemcpyDeviceToDevice, st_));
    k_pembed<<<m, 256, 0, st_>>>(ptok_d_, tok_embd.p, tok_embd.row_bytes, ex);
    k_rms<<<m * HC, 256, 0, st_>>>(ex, mtp_enorm.f(), D, ex, D, EPS, 1.f);  // each stream's copy of the embedding
    k_pmtp_cat<<<m, 256, 0, st_>>>(ex, xn, cat16);
    pgemm(mtp_eh, cat16, 2 * D, pR_, D, m * HC);
    const Layer& l = L[NL];
    p_hc(l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, m);
    p_attn(l, m, true);
}

// The four state buffers in one pinned block: ~66 MiB, ~3 ms each way over PCIe.
static const size_t kStateBytes[4] = {(size_t)30 * 3 * R8 * 4, (size_t)30 * GV * GS * GS * 4, (size_t)9 * R8 * 4, (size_t)R8 * 4};
size_t Engine::snap_bytes() const { return kStateBytes[0] + kStateBytes[1] + kStateBytes[2] + kStateBytes[3]; }

void Engine::snap_save(void* dst) {
    state_to_copy0();
    float* src[4] = {conv_st_, ssm_st_, phist_, hlast_};
    size_t off = 0;
    for (int i = 0; i < 4; i++) { CK(cudaMemcpyAsync((uint8_t*)dst + off, src[i], kStateBytes[i], cudaMemcpyDeviceToHost, st_)); off += kStateBytes[i]; }
    CK(cudaStreamSynchronize(st_));
}

void Engine::snap_load(const void* src, const int32_t* toks, int n) {
    cur_ = 0;
    float* dst[4] = {conv_st_, ssm_st_, phist_, hlast_};
    size_t off = 0;
    for (int i = 0; i < 4; i++) { CK(cudaMemcpyAsync(dst[i], (const uint8_t*)src + off, kStateBytes[i], cudaMemcpyHostToDevice, st_)); off += kStateBytes[i]; }
    CK(cudaStreamSynchronize(st_));
    hist_tokens_.assign(toks, toks + n);
}

// Per attention layer: K and V rows (NKV * HD halves a cell), raw indexer keys (IDX_D) and the complete pools below n.
size_t Engine::kv_bytes(int n) const { return (size_t)11 * ((size_t)n * (2 * NKV * HD + IDX_D) + (size_t)(n / QSA_POOL) * IDX_D) * 2; }

void Engine::kv_copy(int n, void* host, bool save) {
    uint8_t* h = (uint8_t*)host;
    const size_t np = (size_t)n_ctx / QSA_POOL + 1;
    auto one = [&](__half* dev, size_t bytes) {
        if (bytes) CK(cudaMemcpyAsync(save ? (void*)h : (void*)dev, save ? (const void*)dev : (const void*)h, bytes,
                                      save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, st_));
        h += bytes;
    };
    for (int ai = 0; ai < 11; ai++) {
        one(Kc_ + (size_t)ai * n_ctx * NKV * HD, (size_t)n * NKV * HD * 2);
        one(Vc_ + (size_t)ai * n_ctx * NKV * HD, (size_t)n * NKV * HD * 2);
        one(KR_ + (size_t)ai * n_ctx * IDX_D, (size_t)n * IDX_D * 2);
        one(KP_ + (size_t)ai * np * IDX_D, (size_t)(n / QSA_POOL) * IDX_D * 2);
    }
    CK(cudaStreamSynchronize(st_));
}

// Prefill, snapshots and the dumps use copy 0 of the recurrent states: move the current copy there.
void Engine::state_to_copy0() {
    if (!cur_) return;
    const std::pair<float*, size_t> sv[3] = {{conv_st_, kConvCopy}, {ssm_st_, kSsmCopy}, {phist_, kHistCopy}};
    for (auto [p, n] : sv) CK(cudaMemcpyAsync(p, p + cur_ * n, n * 4, cudaMemcpyDeviceToDevice, st_));
    cur_ = 0;
}

// After a rot step of nt columns: keep the state after column n_keep - 1 (the first n_keep tokens), drop the rest.
void Engine::keep_columns(int nt, int n_keep) {
    cur_ = (cur_ + n_keep) % 3;
    hist_tokens_.resize(hist_tokens_.size() - (nt - n_keep));
}

void Engine::reset() {
    cur_ = 0;
    CK(cudaMemset(conv_st_, 0, (size_t)30 * 3 * R8 * 4));
    CK(cudaMemset(ssm_st_, 0, (size_t)30 * GV * GS * GS * 4));
    CK(cudaMemset(phist_, 0, (size_t)9 * R8 * 4));
    CK(cudaMemset(hlast_, 0, (size_t)R8 * 4));
    hist_tokens_.clear();
}

bool Engine::load(const std::string& path, int ctx, int cache_mib, std::string& err, int ubatch) {
    n_ctx = ctx;
    ub = ubatch;
    const double t0 = now_s();
    if (!g.open(path, err)) return false;
    auto is_slab = [this](const std::string& n) {  // with MTP drafting the 256 blk.40 experts (~550 MiB) live in VRAM
        return (n.find("_exps.weight") != std::string::npos && !(mtp_draft && n.rfind("blk.40.", 0) == 0)) || n == "token_embd.weight";
    };
    // Trunk expert tensors (layers 0-39) are repacked into slots (gate | up | down per expert) at the slab start.
    auto trunk_slot_off = [](const std::string& n, int& il) -> long long {
        if (sscanf(n.c_str(), "blk.%d.", &il) != 1 || il >= NL) return -1;
        if (n.find(".ffn_gate_exps.weight") != std::string::npos) return 0;
        if (n.find(".ffn_up_exps.weight") != std::string::npos) return (long long)UP_OFF;
        if (n.find(".ffn_down_exps.weight") != std::string::npos) return (long long)DOWN_OFF;
        return -1;
    };
    const size_t trunk = (size_t)NL * NEXP * SLOT;
    size_t dense = 0, slab = trunk;
    for (const auto& t : g.tensors) {
        int il;
        if (t.name == "per_layer_token_embd.weight" || trunk_slot_off(t.name, il) >= 0) continue;
        (is_slab(t.name) ? slab : dense) += (t.nbytes + 255) & ~(size_t)255;
    }
    CK(cudaMalloc(&arena_, dense));
    CK(cudaHostAlloc(&slab_h_, slab, cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&slab_d_, slab_h_, 0));
    struct Piece { const uint8_t* src; uint8_t* dst; size_t len; };
    std::vector<Piece> pieces;
    std::unordered_map<std::string, Wt> W;
    size_t od = 0, os = trunk;
    trunk_d_ = slab_d_;
    for (const auto& t : g.tensors) {
        if (t.name == "per_layer_token_embd.weight") { ple_table = &t; continue; }
        Wt w;
        w.type = t.type;
        w.cols = t.ne[0];
        w.rows = t.rows();
        w.row_bytes = (size_t)t.row_bytes;
        int il = -1;
        const long long so = trunk_slot_off(t.name, il);
        if (so >= 0) {
            const size_t per = t.nbytes / NEXP;  // one expert of this tensor
            if (per != (so == (long long)DOWN_OFF ? SLOT - DOWN_OFF : UP_OFF)) { err = "unexpected expert size in " + t.name; return false; }
            for (int e = 0; e < NEXP; e++) pieces.push_back({t.data + (size_t)e * per, slab_h_ + ((size_t)il * NEXP + e) * SLOT + so, per});
            w.p = slab_d_ + (size_t)il * NEXP * SLOT + so;
        } else if (is_slab(t.name)) {
            for (size_t o = 0; o < t.nbytes; o += 64u << 20) pieces.push_back({t.data + o, slab_h_ + os + o, std::min<size_t>(64u << 20, t.nbytes - o)});
            w.p = slab_d_ + os;
            os += (t.nbytes + 255) & ~(size_t)255;
        } else if (t.name == "output.weight" && t.type == T_Q6_K) {  // repacked, same size: quant blocks, then the d table
            const size_t nblk = t.nbytes / 210;
            std::vector<uint8_t> rp(t.nbytes);
            for (size_t b = 0; b < nblk; b++) {
                memcpy(&rp[b * 208], t.data + b * 210, 208);
                memcpy(&rp[nblk * 208 + b * 2], t.data + b * 210 + 208, 2);
            }
            CK(cudaMemcpy(arena_ + od, rp.data(), t.nbytes, cudaMemcpyHostToDevice));
            w.p = arena_ + od;
            w.d = arena_ + od + nblk * 208;
            od += (t.nbytes + 255) & ~(size_t)255;
        } else {
            CK(cudaMemcpy(arena_ + od, t.data, t.nbytes, cudaMemcpyHostToDevice));
            w.p = arena_ + od;
            od += (t.nbytes + 255) & ~(size_t)255;
        }
        W[t.name] = w;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int i = 0; i < 8; i++)
        th.emplace_back([&] { for (size_t k; (k = next.fetch_add(1)) < pieces.size();) memcpy(pieces[k].dst, pieces[k].src, pieces[k].len); });
    for (auto& x : th) x.join();
    auto get = [&](const std::string& n) -> Wt {
        auto it = W.find(n);
        if (it == W.end()) { logf("q4e: tensor %s missing", n.c_str()); exit(1); }
        return it->second;
    };
    L.resize(NL + 1);
    int gi = 0, ai = 0;
    for (int il = 0; il <= NL; il++) {
        Layer& l = L[il];
        const std::string b = "blk." + std::to_string(il) + ".";
        l.attn = il % 4 == 3 || il == NL;
        l.hc_attn_norm = get(b + "hc_attn_norm.weight");
        l.hc_attn_down = get(b + "hc_attn_down_inject.weight");
        l.hc_attn_up = get(b + "hc_attn_up.weight");
        l.hc_ffn_norm = get(b + "hc_ffn_norm.weight");
        l.hc_ffn_down = get(b + "hc_ffn_down_inject.weight");
        l.hc_ffn_up = get(b + "hc_ffn_up.weight");
        if (l.attn) {
            l.ai = ai++;
            l.q = get(b + "attn_q.weight"); l.k = get(b + "attn_k.weight"); l.v = get(b + "attn_v.weight");
            l.q_norm = get(b + "attn_q_norm.weight"); l.k_norm = get(b + "attn_k_norm.weight"); l.o = get(b + "attn_output.weight");
            l.idx_k = get(b + "indexer.k_proj.weight"); l.idx_q = get(b + "indexer.q_proj.weight");
            l.idx_kn = get(b + "indexer.k_norm.weight"); l.idx_qn = get(b + "indexer.q_norm.weight");
        } else {
            l.gi = gi++;
            l.qkvz = get(b + "attn_qkv_gate.weight"); l.ba = get(b + "ssm_beta_alpha.weight"); l.conv = get(b + "ssm_conv1d.weight");
            l.dt = get(b + "ssm_dt.bias"); l.a = get(b + "ssm_a"); l.ssm_norm = get(b + "ssm_norm.weight"); l.ssm_out = get(b + "ssm_out.weight");
        }
        l.router = get(b + "ffn_gate_inp.weight"); l.shexp_gate = get(b + "ffn_gate_inp_shexp.weight");
        l.up_s = get(b + "ffn_up_shexp.weight"); l.gate_s = get(b + "ffn_gate_shexp.weight"); l.down_s = get(b + "ffn_down_shexp.weight");
        l.gate_e = get(b + "ffn_gate_exps.weight"); l.up_e = get(b + "ffn_up_exps.weight"); l.down_e = get(b + "ffn_down_exps.weight");
    }
    mtp_eh = get("blk.40.nextn.eh_proj.weight"); mtp_enorm = get("blk.40.nextn.enorm.weight"); mtp_hnorm = get("blk.40.nextn.hnorm.weight");
    mtp_head_norm = get("blk.40.nextn.hc_head_norm.weight"); mtp_head_down = get("blk.40.nextn.hc_head_down.weight");
    mtp_head_up = get("blk.40.nextn.hc_head_up.weight");
    tok_embd = get("token_embd.weight");
    out_w = get("output.weight");
    out_hc_norm = get("output_hc_norm.weight"); out_hc_down = get("output_hc_down.weight"); out_hc_up = get("output_hc_up.weight");
    ple_key = get("blk.1.ple_key.weight"); ple_value = get("blk.1.ple_value.weight");
    ple_nk = get("blk.1.ple_norm_key.weight"); ple_nq = get("blk.1.ple_norm_query.weight");
    ple_nc = get("blk.1.ple_norm_conv.weight"); ple_conv = get("blk.1.ple_conv1d.weight");
    if (tok_embd.type != T_Q5_K || !ple_table || ple_table->type != T_IQ4_NL || ple_conv.type != T_F16) { err = "unexpected tensor types"; return false; }
    const char* arch = "qwen4exp";
    auto arr = [&](const char* key, auto& out) {
        const GgufValue* v = g.val(std::string(arch) + ".ple." + key);
        if (!v) return false;
        out.clear();
        for (uint64_t i = 0; i < v->arr_n; i++) out.push_back(v->arr_i(i));
        return true;
    };
    std::vector<int64_t> mult;
    if (!arr("layer_multipliers", mult) || !arr("head_offsets", ple_off) || !arr("head_vocab_sizes", ple_vocab) ||
        ple_off.size() != PLE_HEADS || ple_vocab.size() != PLE_HEADS || mult.size() < 3) { err = "PLE keys missing"; return false; }
    for (int64_t m : mult) ple_mult.push_back((uint64_t)m);
    theta_scale = powf(1e7f, -2.f / NROT);

    // buffers
    // per-token buffers: NTMAX columns each (batched decode), column c at c * (the NT = 1 size)
    constexpr int N = NTMAX;
    CK(cudaMalloc(&q8_.q, N * QCOL));
    CK(cudaMalloc(&q8_.d, N * QCOL / 32 * 4));
    CK(cudaMalloc(&q8_.s, N * QCOL / 32 * 4));
    R_ = buf(N * R8); x_ = buf(N * D); xn_ = buf(N * R8); loinj_ = buf(N * 512); lo_ = buf(512); inject_ = buf(N * HC); gate8_ = buf(N * R8);
    mixed_ = buf(N * D); blk_ = buf(N * D); qkvz_ = buf(N * 12288); ba_ = buf(N * 64); beta_ = buf(GV); g_ = buf(GV); craw_ = buf(N * R8);
    cout_ = buf(N * R8); qkn_ = buf(2 * GK * GS); gout_ = buf(N * GV * GS); fin_ = buf(N * GV * GS); qf_ = buf(N * 2 * NH * HD);
    kk_ = buf(N * NKV * HD); vv_ = buf(N * NKV * HD); qr_ = buf(N * NH * HD); agate_ = buf(N * NH * HD); knr_ = buf(N * NKV * HD);
    apre_ = buf(N * NH * HD); agated_ = buf(N * NH * HD); apm_ = buf(N * NH * ASPL); apl_ = buf(N * NH * ASPL); apo_ = buf(N * NH * ASPL * HD);
    done_ = (unsigned*)buf(1);
    mcnt_ = (unsigned*)buf(D / 16);
    rl_ = buf(N * NEXP); probs_ = buf(N * NEXP); wn_ = buf(N * TOPK); gy_ = buf(N * (TOPK + 1) * 2 * FF); hh_ = buf(N * (TOPK + 1) * FF);
    dy_ = buf(N * TOPK * D); sy_ = buf(N * D); shg_ = buf(N); moe_ = buf(N * D); ffn_ = buf(N * D); emb_ = buf(N * D); pkey_ = buf(N * R8);
    pval_ = buf(N * D); pgate_ = buf(N * HC); pgated_ = buf(N * R8); pnrm_ = buf(N * R8); pconv_ = buf(N * R8); phist_ = buf(3 * kHistCopy);
    logits_ = buf((size_t)N * NVOCAB);
    plan_d_ = (MoePlan*)buf((sizeof(MoePlan) + 3) / 4);
    CK(cudaMalloc(&cells_, (size_t)N * (QSA_DENSE_MAX + 1) * 4));
    CK(cudaMalloc(&ncells_, N * 4));
    hcur_ = buf(R8); hlast_ = buf(R8); mtp_cat_ = buf(N * HC * 2 * D); hseq_ = buf((N + 1) * R8);
    CK(cudaHostAlloc(&mst_h_, 64 * sizeof(StepState), cudaHostAllocDefault));
    kraw_ = buf(N * IDX_D); iq_ = buf(N * IDX_H * IDX_D); iscore_ = buf((size_t)N * (n_ctx / QSA_POOL + 1));
    CK(cudaMalloc(&KR_, (size_t)11 * n_ctx * IDX_D * 2));
    CK(cudaMalloc(&KP_, (size_t)11 * (n_ctx / QSA_POOL + 1) * IDX_D * 2));
    conv_st_ = buf(3 * kConvCopy);  // three copies each (StepState::cur / rot, MTP verify)
    ssm_st_ = buf(3 * kSsmCopy);
    CK(cudaMalloc(&Kc_, (size_t)11 * n_ctx * NKV * HD * 2));
    CK(cudaMalloc(&Vc_, (size_t)11 * n_ctx * NKV * HD * 2));
    CK(cudaHostAlloc(&ple_stage_h_, 8192, cudaHostAllocMapped));  // NTMAX columns of 16 PLE rows
    CK(cudaHostGetDevicePointer(&ple_stage_d_, ple_stage_h_, 0));
    CK(cudaMalloc(&eids_, NTMAX * TOPK * 4));
    CK(cudaMalloc(&sids_, NTMAX * TOPK * 4));
    CK(cudaStreamCreate(&st_));  // blocking: the eager path's legacy-stream copies (dump, feed) wait for it
    CK(cudaHostAlloc(&state_h_, sizeof(StepState), cudaHostAllocDefault));
    CK(cudaMalloc(&state_d_, sizeof(StepState)));
    CK(cudaHostAlloc(&logits_h_, (size_t)NTMAX * NVOCAB * 4, cudaHostAllocDefault));
    CK(cudaMalloc(&topc_, NTMAX * (TK_N1 + TK_N2) * TOPN * 8));
    CK(cudaMalloc(&top_d_, NTMAX * TOPN * 8));
    CK(cudaHostAlloc(&top_h_, NTMAX * TOPN * 8, cudaHostAllocDefault));
    CK(cudaMalloc(&cache_.clock, 4));
    CK(cudaMemset(cache_.clock, 0, 4));
    if (ub > 0) prefill_alloc();  // before the cache, which takes what is left
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    // Expert cache: the rest of VRAM minus 600 MiB headroom (PLAN.md 3.4), at most cache_mib; 0 = experts zero-copy.
    const long long avail = (long long)(fr >> 20) - 600 - 1;
    const long long mib_c = std::min<long long>(cache_mib, std::max(0LL, avail));
    cache_.nslots = (int)std::min<long long>(((size_t)mib_c << 20) / SLOT, (long long)NL * NEXP);
    if (cache_.nslots) {
        CK(cudaMalloc(&cache_.slots, (size_t)cache_.nslots * SLOT));
        CK(cudaMalloc(&cache_.slot_of, NL * NEXP * 4));
        CK(cudaMemset(cache_.slot_of, 0xff, NL * NEXP * 4));
        CK(cudaMalloc(&cache_.key_of, (size_t)cache_.nslots * 4));
        CK(cudaMemset(cache_.key_of, 0xff, (size_t)cache_.nslots * 4));
        CK(cudaMalloc(&cache_.last_use, (size_t)cache_.nslots * 4));
        CK(cudaMemset(cache_.last_use, 0, (size_t)cache_.nslots * 4));
        CK(cudaMalloc(&cache_.plan, (2 * TOPK + 1) * 4));
        CK(cudaMalloc(&cache_.miss, (1 + 2 * TOPK) * 4));
        CK(cudaMemset(cache_.miss, 0, (1 + 2 * TOPK) * 4));
        CK(cudaMalloc(&cache_.stats, 2 * sizeof(unsigned long long)));
        CK(cudaMemset(cache_.stats, 0, 2 * sizeof(unsigned long long)));
    }
    // Map every page of the PLE table (11 GB) in the background: a prompt's gather of new tokens otherwise faults (or
    // reads disk) per row. Cold, this reads the file at disk speed (~15 s), so it must not hold up the start.
    ple_touch_ = std::thread([this] {
        const double tp = now_s();
        volatile uint8_t sink = 0;
        uint64_t o = 0;
        for (; o < ple_table->nbytes && !stop_touch_; o += 4096) sink = sink + ple_table->data[o];
        if (!stop_touch_) logf("q4e: PLE table %.0f MiB mapped in %.2f s (background)", ple_table->nbytes / 1048576.0, now_s() - tp);
    });
    size_t fr2 = 0;
    cudaMemGetInfo(&fr2, &tot);
    logf("q4e: loaded in %.1f s: dense %.0f MiB in VRAM, slab %.0f MiB pinned, expert cache %d slots (%.0f MiB), VRAM free %.0f of %.0f MiB",
         now_s() - t0, dense / 1048576.0, slab / 1048576.0, cache_.nslots, cache_.nslots * (double)SLOT / 1048576.0,
         fr2 / 1048576.0, tot / 1048576.0);
    return true;
}


// ------------------------------------------------------------------------------------------------- prefill (host)
void Engine::prefill_alloc() {
    const size_t U = ub;
    for (const Layer& l : L) {
        if (l.hc_attn_down.rows > 264 || l.hc_ffn_down.rows > 264 || (!l.attn && l.qkvz.rows > 12288 && l.gi >= 0)) {
            logf("q4e: prefill: tensor shapes this build does not size for");
            exit(1);
        }
    }
    pR_ = buf(U * R8);
    CK(cudaMalloc(&pX16_, U * R8 * 2));
    pMIX_ = buf(U * D);
    CK(cudaMalloc(&pMIX16_, U * D * 2));
    pLI_ = buf(U * 264);
    pINJ_ = buf(U * HC);
    // phase scratch: the largest of the phases' buffer sets (MoE: U * 8 gate|up and down rows), 64 floats slack each
    const size_t P = U * TOPK, sstride = (size_t)n_ctx / QSA_POOL + 1;
    const size_t moe = U * (NEXP + 1 + 4 * TOPK + 2 * FF + D) + P * (2 * FF + D) + 3 * NEXP;
    const size_t attn = U * (2 * NH * HD + 3 * NKV * HD + 2 * NH * HD + IDX_D + IDX_H * IDX_D + D) +
                        PSB * (sstride + (QSA_DENSE_MAX + 1) + 1 + 2 * NH * ASPL + (size_t)NH * ASPL * HD + NH * HD);
    const size_t gdn = U * (12288 + 64 + R8 + GV * GS + D + GV * 4);
    const size_t hc = U * 2 * R8;
    const size_t ple = U * (D / 2 + R8 + D + HC + 2 * R8);
    const size_t mtp = U * 3 * R8;  // p_mtp_fill: xn, the embeddings and the f16 input rows
    pB_ = buf(std::max({moe, attn, gdn, hc, ple, mtp}) + 64 * 32);
    CK(cudaMalloc(&ptok_d_, U * 4));
    CK(cudaHostAlloc(&pst_h_, 64 * sizeof(StepState), cudaHostAllocDefault));
    CK(cudaMalloc(&pst_d_, 64 * sizeof(StepState)));
    CK(cudaHostAlloc(&pstage_h_, U * PLE_HEADS * ple_table->row_bytes, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&pstage_d_, pstage_h_, 0));
    nbr_ = getenv("Q4E_RING") ? std::max(2, atoi(getenv("Q4E_RING"))) : 12;
    CK(cudaMalloc(&ring_, (size_t)nbr_ * RB * SLOT));
    CK(cudaHostAlloc(&cnt_h_, NEXP * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc(&slot_h_, NL * NEXP * 4, cudaHostAllocDefault));
    used_.assign(NL * NEXP, 0);
    CK(cudaHostAlloc(&grp_h_, NEXP * sizeof(int2), cudaHostAllocDefault));
    CK(cudaMalloc(&grp_d_, NEXP * sizeof(int2)));
    CK(cudaHostAlloc(&wp_h_, NEXP * sizeof(void*), cudaHostAllocDefault));
    CK(cudaMalloc(&wp_d_, NEXP * sizeof(void*)));
    CK(cudaStreamCreateWithFlags(&cp_, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_cnt_, cudaEventDisableTiming));
    ev_full_.resize(nbr_);
    ev_free_.resize(nbr_);
    for (int i = 0; i < nbr_; i++) {
        CK(cudaEventCreateWithFlags(&ev_full_[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_free_[i], cudaEventDisableTiming));
    }
    logf("q4e: prefill: ub %d, %.0f MiB of buffers + %.0f MiB staging ring", ub,
         (U * (R8 * 4 + R8 * 2 + D * 6 + 264 * 4 + HC * 4) + 4.0 * (std::max({moe, attn, gdn, hc, ple}) + 2048)) / 1048576.0,
         (double)nbr_ * RB * SLOT / 1048576.0);
}

// Batch b of the chunk's upload schedule into ring batch b % nbr_, after the GEMMs that read that ring batch before.
void Engine::enqueue_upload(int b) {
    const int rbx = b % nbr_;
    const int il = (int)(std::upper_bound(up_layer0_.begin(), up_layer0_.end(), b) - up_layer0_.begin()) - 1;
    CK(cudaStreamWaitEvent(cp_, ev_free_[rbx], 0));
    // One API call per batch: runs of consecutive experts merged, then cudaMemcpyBatchAsync. One cudaMemcpyAsync per
    // expert cost the host ~34 us each (38K per 9.5K-token prompt), time it could not spend launching the GEMMs.
    void* dst[RB];
    const void* src[RB];
    size_t len[RB];
    size_t n = 0;
    const std::vector<int>& ex = up_batch_[b];
    for (size_t k = 0; k < ex.size(); k++) {
        if (n && ex[k] == ex[k - 1] + 1) { len[n - 1] += SLOT; continue; }
        dst[n] = ring_ + ((size_t)rbx * RB + k) * SLOT;
        src[n] = slab_h_ + ((size_t)il * NEXP + ex[k]) * SLOT;
        len[n++] = SLOT;
    }
    if (getenv("Q4E_NO_BATCHCP")) {
        for (size_t i = 0; i < n; i++) CK(cudaMemcpyAsync(dst[i], src[i], len[i], cudaMemcpyHostToDevice, cp_));
    } else {
        cudaMemcpyAttributes at{};
        at.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        at.flags = cudaMemcpyFlagPreferOverlapWithCompute;
        size_t ai = 0;
        CK(cudaMemcpyBatchAsync(dst, src, len, n, &at, &ai, 1, cp_));
    }
    CK(cudaEventRecord(ev_full_[rbx], cp_));
}

void Engine::pgemm(const Wt& w, const __half* X, int ldx, float* Y, int ldy, int m) {
    if (w.d || w.cols % 32) { logf("q4e: prefill GEMM: unsupported weight layout"); exit(1); }
    GemmArgs g{};
    g.X = X; g.ldx = ldx; g.W = w.p; g.row_bytes = w.row_bytes; g.type = w.type; g.N = (int)w.rows; g.K = (int)w.cols;
    g.Y = Y; g.ldy = ldy; g.M = m;
    gemm(g, m, 1, st_);
}

void Engine::p_hc(const Wt& norm, const Wt& down, const Wt& up, int m) {
    Bump b{pB_};
    float *xn = b.take((size_t)ub * R8), *g8 = b.take((size_t)ub * R8);
    k_prms<<<dim3(HC, m), 1024, 0, st_>>>(pR_, norm.f(), xn, pX16_);
    pgemm(down, pX16_, R8, pLI_, (int)down.rows, m);
    k_plo<<<m, 512, 0, st_>>>(pLI_, (int)down.rows, (int)up.cols, (int)down.rows, pX16_, pINJ_);
    pgemm(up, pX16_, (int)up.cols, g8, R8, m);
    k_pmixed<<<dim3(D / 256, m), 256, 0, st_>>>(xn, g8, pMIX_, pMIX16_);
}

void Engine::p_gdn(const Layer& l, int m) {
    const size_t U = ub;
    const int nq = (int)l.qkvz.rows;
    Bump b{pB_};
    float *qkvz = b.take(U * nq), *ba = b.take(U * 64), *cout = b.take(U * R8), *gout = b.take(U * GV * GS), *blk = b.take(U * D);
    float4* be = (float4*)b.take(U * GV * 4);
    pgemm(l.qkvz, pMIX16_, D, qkvz, nq, m);
    pgemm(l.ba, pMIX16_, D, ba, 64, m);
    float* cst = conv_st_ + (size_t)l.gi * 3 * R8;
    k_pconv<<<dim3(R8 / 256, m), 256, 0, st_>>>(qkvz, nq, l.conv.f(), cst, cout);
    k_pconv_hist<<<R8 / 256, 256, 0, st_>>>(qkvz, nq, m, cst);
    k_pgdn_prep<<<dim3(GK, m), GS, 0, st_>>>(cout, ba, l.dt.f(), l.a.f(), be);
    k_pscan<<<GV * GS / 32, 128, 0, st_>>>(ssm_st_ + (size_t)l.gi * GV * GS * GS, cout, be, m, gout);
    k_pgdn_norm<<<dim3(GV, m), GS, 0, st_>>>(gout, l.ssm_norm.f(), qkvz + R8, nq, pX16_);
    pgemm(l.ssm_out, pX16_, GV * GS, blk, D, m);
    k_pcombine<<<dim3(R8 / 256, m), 256, 0, st_>>>(pR_, blk, pINJ_);
}

// Attention of a chunk: projections as GEMMs; prep, indexer and the split-K kernels are the decode kernels with a
// token grid dimension (attention in sub-batches of PSB tokens). QSA selection runs only for sub-batches that reach
// past the dense range. Tokens in the dense range use k_pflash. ponytail: the QSA tokens (cells > 2,051) still use the
// split-K decode kernel, which re-reads the selected K/V per query token; a gathered flash kernel is the upgrade.
void Engine::p_attn(const Layer& l, int m, bool kv_only) {
    const size_t U = ub, sstride = (size_t)n_ctx / QSA_POOL + 1;
    Bump b{pB_};
    float *qf = b.take(U * 2 * NH * HD), *kk = b.take(U * NKV * HD), *vv = b.take(U * NKV * HD), *kn = b.take(U * NKV * HD);
    float *qr = b.take(U * NH * HD), *ag = b.take(U * NH * HD), *kraw = b.take(U * IDX_D), *iq = b.take(U * IDX_H * IDX_D);
    float *blk = b.take(U * D), *sc = b.take(PSB * sstride);
    int* cells = (int*)b.take((size_t)PSB * (QSA_DENSE_MAX + 1));
    int* nsel = (int*)b.take(PSB);
    float *pm = b.take(PSB * NH * ASPL), *pl = b.take(PSB * NH * ASPL), *po = b.take((size_t)PSB * NH * ASPL * HD), *apre = b.take(PSB * NH * HD);
    pgemm(l.q, pMIX16_, D, qf, 2 * NH * HD, m);
    pgemm(l.k, pMIX16_, D, kk, NKV * HD, m);
    pgemm(l.v, pMIX16_, D, vv, NKV * HD, m);
    __half* Kc = Kc_ + (size_t)l.ai * n_ctx * NKV * HD;
    __half* Vc = Vc_ + (size_t)l.ai * n_ctx * NKV * HD;
    k_attn_prep<<<dim3(NH + NKV, 1, m), HD, 0, st_>>>(qf, kk, vv, l.q_norm.f(), l.k_norm.f(), pst_d_, theta_scale, qr, ag, kn, Kc, Vc);
    __half* KR = KR_ + (size_t)l.ai * n_ctx * IDX_D;
    __half* KP = KP_ + (size_t)l.ai * (n_ctx / QSA_POOL + 1) * IDX_D;
    pgemm(l.idx_k, pMIX16_, D, kraw, IDX_D, m);
    pgemm(l.idx_q, pMIX16_, D, iq, IDX_H * IDX_D, m);
    k_idx_kq<<<dim3(IDX_H + 1, 1, m), IDX_D, 0, st_>>>(kraw, l.idx_kn.f(), iq, l.idx_qn.f(), pst_d_, theta_scale, KR, KP, 1);
    k_idx_kq<<<dim3(IDX_H + 1, 1, m), IDX_D, 0, st_>>>(kraw, l.idx_kn.f(), iq, l.idx_qn.f(), pst_d_, theta_scale, KR, KP, 2);
    if (kv_only) return;  // the MTP fill: K, V and indexer rows only
    const int p0 = pst_h_[0].pos, n_dense = n_dense_;
    // tokens below n_dense see every cell (dense QSA): flash kernel; the rest: the decode kernels, PSB tokens a launch
    if (n_dense)
        k_pflash<<<dim3(NH, (n_dense + FQ - 1) / FQ), 256, 0, st_>>>(qr, Kc, Vc, ag, p0, n_dense, 1.f / 16.f, pX16_);
    for (int sb = 0; n_dense + sb * PSB < m; sb++) {
        const int t0 = n_dense + sb * PSB, nb = std::min(PSB, m - t0);
        const StepState* st = pst_d_ + 1 + sb;  // pos = p0 + t0
        if (p0 + t0 + nb > QSA_DENSE_MAX) {  // some token of the sub-batch sees more than 2,051 cells
            k_idx_score<<<dim3((n_ctx / QSA_POOL + 7) / 8, 1, nb), 256, 0, st_>>>(iq + (size_t)t0 * IDX_H * IDX_D, KP, st, sc, (int)sstride);
            k_idx_select<<<dim3(1, 1, nb), 1024, 0, st_>>>(sc, st, cells, nsel, (int)sstride);
        }
        if (getenv("Q4E_NO_GQA"))
            k_attn_part<<<dim3(NH, ASPL, nb), 256, 0, st_>>>(qr + (size_t)t0 * NH * HD, Kc, Vc, cells, nsel, st, 1.f / 16.f, pm, pl, po);
        else
            k_pattn_g<<<dim3(NKV, ASPL, nb), 256, 0, st_>>>(qr + (size_t)t0 * NH * HD, Kc, Vc, cells, nsel, st, 1.f / 16.f, pm, pl, po);
        k_attn_red<<<dim3(NH, 1, nb), HD, 0, st_>>>(pm, pl, po, apre, ag + (size_t)t0 * NH * HD, nullptr, Q8Act{}, pX16_ + (size_t)t0 * NH * HD);
    }
    pgemm(l.o, pX16_, NH * HD, blk, D, m);
    k_pcombine<<<dim3(R8 / 256, m), 256, 0, st_>>>(pR_, blk, pINJ_);
}

// MoE of a chunk: f32 router GEMM, top-8 per token, pairs sorted by expert, then grouped GEMMs (gate|up gathered
// from the token rows, down with silu*up on load). Cached experts are read in their VRAM slots; the others are
// copied from the slab into a 2 x RB-slot staging ring on the copy stream, overlapped with the GEMMs of the batch
// before. One host sync per layer (the expert counts). The expert cache itself is not changed.
void Engine::p_moe(const Layer& l, int il, int m) {
    const size_t U = ub, P = U * TOPK;
    const int np = m * TOPK;
    Bump b{pB_};
    float *rl = b.take(U * NEXP), *shg = b.take(U), *wn = b.take(U * TOPK), *sy = b.take(U * D), *dy = b.take(P * D);
    __half *sh16 = (__half*)b.take(U * FF / 2), *h16 = (__half*)b.take(P * FF / 2);  // f16(silu(gate) * up) rows
    int *eids = (int*)b.take(U * TOPK), *ptok = (int*)b.take(U * TOPK), *pof = (int*)b.take(U * TOPK);
    int *cnt = (int*)b.take(NEXP), *off = (int*)b.take(NEXP), *cur = (int*)b.take(NEXP);
    k_sgemm<<<dim3(NEXP / 64, (m + 63) / 64), 256, 0, st_>>>(pMIX_, D, l.router.f(), D, rl, NEXP, m, NEXP, D);
    k_sgemm<<<dim3(1, (m + 63) / 64), 256, 0, st_>>>(pMIX_, D, l.shexp_gate.f(), D, shg, 1, m, 1, D);
    k_topk<<<m, NEXP, 0, st_>>>(rl, eids, wn, nullptr);
    CK(cudaMemsetAsync(cnt, 0, NEXP * 4, st_));
    k_pcount<<<(np + 255) / 256, 256, 0, st_>>>(eids, np, cnt);
    CK(cudaMemcpyAsync(cnt_h_, cnt, NEXP * 4, cudaMemcpyDeviceToHost, st_));
    CK(cudaEventRecord(ev_cnt_, st_));
    k_poff<<<1, NEXP, 0, st_>>>(cnt, off, cur);
    k_pscatter<<<(np + 255) / 256, 256, 0, st_>>>(eids, np, off, cur, ptok, pof);
    {  // the shared expert needs no routing: it runs while the host waits
        if (l.up_s.type != l.gate_s.type || l.up_s.row_bytes != l.gate_s.row_bytes || l.gate_s.rows != FF || l.down_s.cols != FF) {
            logf("q4e: prefill: unsupported shared expert layout");
            exit(1);
        }
        GemmArgs g{};
        g.X = pMIX16_; g.ldx = D; g.W = l.gate_s.p; g.up_off = l.up_s.p - l.gate_s.p; g.row_bytes = l.gate_s.row_bytes;
        g.type = l.gate_s.type; g.N = 2 * FF; g.K = D; g.Yh = sh16; g.ldy = FF; g.M = m;
        gemm(g, m, 1, st_);
        GemmArgs h{};
        h.X = sh16; h.ldx = FF; h.W = l.down_s.p; h.row_bytes = l.down_s.row_bytes; h.type = l.down_s.type;
        h.N = D; h.K = FF; h.Y = sy; h.ldy = D; h.M = m;
        gemm(h, m, 1, st_);
    }
    CK(cudaEventSynchronize(ev_cnt_));
    if (sparse_up_) {  // this layer's upload batches: the uncached experts the chunk routes to
        for (int e = 0; e < NEXP; e++) {
            if (!cnt_h_[e] || slot_h_[il * NEXP + e] >= 0) continue;
            if (up_batch_.size() == (size_t)up_layer0_.back() || up_batch_.back().size() == (size_t)RB) up_batch_.emplace_back();
            up_batch_.back().push_back(e);
        }
        up_layer0_.push_back((int)up_batch_.size());
        while (up_next_ < (int)up_batch_.size() && up_next_ < up_layer0_[il] + nbr_) enqueue_upload(up_next_++);
    }
    int ng = 0, rmax_c = 0, eoff[NEXP];
    for (int e = 0, acc = 0; e < NEXP; e++) { eoff[e] = acc; acc += cnt_h_[e]; }
    for (int e = 0; e < NEXP; e++) {
        const int c = cnt_h_[e], sl = slot_h_[il * NEXP + e];
        if (c && sl >= 0) {
            grp_h_[ng] = make_int2(eoff[e], c);
            wp_h_[ng++] = cache_.slots + (size_t)sl * SLOT;
            rmax_c = std::max(rmax_c, c);
        }
    }
    const int nc = ng;
    std::vector<std::pair<int, int>> into;  // warm-up: (ring position b * RB + k, cache slot)
    if (warm_) {
        std::vector<int> cs, us;  // this layer's cached experts by use, ascending; uncached ones by use, descending
        for (int e = 0; e < NEXP; e++) {
            (slot_h_[il * NEXP + e] >= 0 ? cs : us).push_back(e);
            used_[il * NEXP + e] = cnt_h_[e] > 0;
        }
        std::stable_sort(cs.begin(), cs.end(), [&](int x, int y) { return cnt_h_[x] < cnt_h_[y]; });
        std::stable_sort(us.begin(), us.end(), [&](int x, int y) { return cnt_h_[x] > cnt_h_[y]; });
        std::vector<int> pos(NEXP, -1);
        for (int b = up_layer0_[il]; b < up_layer0_[il + 1]; b++)
            for (size_t k = 0; k < up_batch_[b].size(); k++) pos[up_batch_[b][k]] = b * RB + (int)k;
        size_t i = 0;
        for (int q = ((int)free_slots_.size() + NL - il - 1) / (NL - il); i < us.size() && q > 0 && cnt_h_[us[i]] > 0; i++, q--) {
            const int sl = free_slots_.back();
            free_slots_.pop_back();
            into.emplace_back(pos[us[i]], sl);
            slot_h_[il * NEXP + us[i]] = sl;
        }
        for (size_t j = 0; i < us.size() && j < cs.size() && cnt_h_[us[i]] > cnt_h_[cs[j]]; i++, j++) {
            const int sl = slot_h_[il * NEXP + cs[j]];
            into.emplace_back(pos[us[i]], sl);
            slot_h_[il * NEXP + cs[j]] = -1;
            slot_h_[il * NEXP + us[i]] = sl;
        }
    }
    struct Bt { int g0, n, rmax, b; };
    std::vector<Bt> bts;  // the layer's upload batches: their groups (experts this chunk routes to)
    for (int b = up_layer0_[il]; b < up_layer0_[il + 1]; b++) {
        Bt bt{ng, 0, 0, b};
        for (size_t k = 0; k < up_batch_[b].size(); k++) {
            const int e = up_batch_[b][k], c = cnt_h_[e];
            if (!c) continue;
            grp_h_[ng] = make_int2(eoff[e], c);
            wp_h_[ng++] = ring_ + ((size_t)(b % nbr_) * RB + k) * SLOT;
            bt.n++;
            bt.rmax = std::max(bt.rmax, c);
        }
        bts.push_back(bt);
    }
    CK(cudaMemcpyAsync(grp_d_, grp_h_, ng * sizeof(int2), cudaMemcpyHostToDevice, st_));
    CK(cudaMemcpyAsync(wp_d_, wp_h_, ng * sizeof(void*), cudaMemcpyHostToDevice, st_));
    auto experts = [&](int g0, int n, int rmax) {
        GemmArgs g{};
        g.X = pMIX16_; g.ldx = D; g.xidx = ptok; g.wptr = wp_d_ + g0; g.grp = grp_d_ + g0; g.woff = 0; g.up_off = UP_OFF;
        g.row_bytes = l.gate_e.row_bytes; g.type = l.gate_e.type; g.N = 2 * FF; g.K = D; g.Yh = h16; g.ldy = FF;
        gemm(g, rmax, n, st_);
        GemmArgs h{};
        h.X = h16; h.ldx = FF; h.wptr = wp_d_ + g0; h.grp = grp_d_ + g0; h.woff = DOWN_OFF;
        h.row_bytes = l.down_e.row_bytes; h.type = l.down_e.type; h.N = D; h.K = FF; h.Y = dy; h.ldy = D;
        gemm(h, rmax, n, st_);
    };
    experts(0, nc, rmax_c);
    for (const Bt& bt : bts) {
        CK(cudaStreamWaitEvent(st_, ev_full_[bt.b % nbr_], 0));
        experts(bt.g0, bt.n, bt.rmax);
        for (const auto& [rp, sl] : into)
            if (rp / RB == bt.b)
                CK(cudaMemcpyAsync(cache_.slots + (size_t)sl * SLOT, ring_ + ((size_t)(bt.b % nbr_) * RB + rp % RB) * SLOT, SLOT,
                                   cudaMemcpyDeviceToDevice, st_));
        CK(cudaEventRecord(ev_free_[bt.b % nbr_], st_));
        if (up_next_ < (int)up_batch_.size()) enqueue_upload(up_next_++);  // reuses the ring batch just freed
    }
    k_pmoe_sum<<<dim3(D / 256, m), 256, 0, st_>>>(dy, pof, wn, sy, shg, pR_, pINJ_);
}

void Engine::p_ple(int m) {
    const size_t U = ub;
    Bump b{pB_};
    __half* emb16 = (__half*)b.take(U * D / 2);
    float *pkey = b.take(U * R8), *pval = b.take(U * D), *pgate = b.take(U * HC), *gated = b.take(U * R8), *nrm = b.take(U * R8);
    k_pdq_nl<<<(m * D / 32 + 255) / 256, 256, 0, st_>>>(pstage_d_, m * D / 32, emb16);
    pgemm(ple_key, emb16, D, pkey, R8, m);
    pgemm(ple_value, emb16, D, pval, D, m);
    k_pple_gate<<<dim3(HC, m), 256, 0, st_>>>(pkey, pR_, ple_nk.f(), ple_nq.f(), pgate);
    k_pple_norm<<<dim3(HC, m), 256, 0, st_>>>(pval, pgate, ple_nc.f(), gated, nrm);
    k_pple_conv<<<dim3(R8 / 256, m), 256, 0, st_>>>(nrm, gated, (const uint16_t*)ple_conv.p, phist_, pR_);
    k_pple_hist<<<R8 / 256, 256, 0, st_>>>(nrm, m, phist_);
}

void Engine::prefill_chunk(const int32_t* toks, int m, int p0, const std::function<void(int, const float*)>& row_cb, int cb_from,
                           int row0) {
    const size_t rb = ple_table->row_bytes;
    const int h0 = (int)hist_tokens_.size();
    hist_tokens_.insert(hist_tokens_.end(), toks, toks + m);
    n_dense_ = getenv("Q4E_NO_FLASH") ? 0 : std::min(m, std::max(0, QSA_DENSE_MAX - p0));
    pst_h_[0] = {p0, 0};
    for (int sb = 0; sb < 63; sb++) pst_h_[1 + sb] = {p0 + n_dense_ + sb * PSB, 0};
    CK(cudaMemcpyAsync(pst_d_, pst_h_, 64 * sizeof(StepState), cudaMemcpyHostToDevice, st_));
    CK(cudaMemcpyAsync(ptok_d_, toks, (size_t)m * 4, cudaMemcpyHostToDevice, st_));
    if (cache_.nslots) {
        CK(cudaMemcpyAsync(slot_h_, cache_.slot_of, NL * NEXP * 4, cudaMemcpyDeviceToHost, st_));
        CK(cudaStreamSynchronize(st_));
    } else {
        for (int i = 0; i < NL * NEXP; i++) slot_h_[i] = -1;
    }
    if (warm_) {
        std::vector<uint8_t> held(cache_.nslots, 0);
        for (int i = 0; i < NL * NEXP; i++)
            if (slot_h_[i] >= 0) held[slot_h_[i]] = 1;
        free_slots_.clear();
        for (int sl = cache_.nslots - 1; sl >= 0; sl--)
            if (!held[sl]) free_slots_.push_back(sl);
    }
    up_batch_.clear();
    up_layer0_.assign(1, 0);
    // A long chunk routes to nearly every expert: all uncached ones are queued now, uploads running layers ahead. A
    // short one uploads only the uncached experts it routes to, each layer after its router (p_moe).
    sparse_up_ = m <= sparse_up_max_;
    for (int il = 0; il < NL && !sparse_up_; il++) {
        for (int e = 0; e < NEXP; e++) {
            if (slot_h_[il * NEXP + e] >= 0) continue;
            if (up_batch_.size() == (size_t)up_layer0_.back() || up_batch_.back().size() == (size_t)RB) up_batch_.emplace_back();
            up_batch_.back().push_back(e);
        }
        up_layer0_.push_back((int)up_batch_.size());
    }
    up_next_ = 0;
    while (up_next_ < (int)up_batch_.size() && up_next_ < nbr_) enqueue_upload(up_next_++);
    k_pembed<<<m, 256, 0, st_>>>(ptok_d_, tok_embd.p, tok_embd.row_bytes, pR_);
    for (int il = 0; il < NL; il++) {
        const Layer& l = L[il];
        if (il == 1) p_ple(m);
        p_hc(l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, m);
        if (l.attn) p_attn(l, m); else p_gdn(l, m);
        p_hc(l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, m);
        if (il == 0) {  // the PLE rows (read at layer 1) while the GPU runs layer 0; the last chunk's reads are done.
            // 16 random 80-byte reads per token from an 11 GB map are latency-bound: one thread took 37 ms per chunk.
            const int nth = std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / 2));
            std::vector<std::thread> th;
            for (int k = 0; k < nth; k++)
                th.emplace_back([&, k] {
                    for (int t = m * k / nth; t < m * (k + 1) / nth; t++) ple_gather_at(h0 + t + 1, pstage_h_ + (size_t)t * PLE_HEADS * rb);
                });
            for (auto& x : th) x.join();
        }
        p_moe(l, il, m);
    }
    if (row_cb)
        for (int t = std::max(0, cb_from); t < m; t++) {
            CK(cudaMemcpyAsync(R_, pR_ + (size_t)t * R8, R8 * 4, cudaMemcpyDeviceToDevice, st_));
            head(1);
            CK(cudaStreamSynchronize(st_));
            row_cb(row0 + t, logits_h_);
        }
    if (mtp_draft) p_mtp_fill(m);  // reads hlast_ (the previous chunk's last h); leaves this chunk's last h in R_
    else CK(cudaMemcpyAsync(R_, pR_ + (size_t)(m - 1) * R8, R8 * 4, cudaMemcpyDeviceToDevice, st_));
    CK(cudaMemcpyAsync(hlast_, R_, R8 * 4, cudaMemcpyDeviceToDevice, st_));
    CK(cudaStreamSynchronize(st_));
    CK(cudaGetLastError());
}

// After a chunk: the new slot map and keys to the device, and the experts the chunk used marked as used now, so the
// decode's LRU keeps them over the rest.
void Engine::warm_finish() {
    std::vector<int> key(cache_.nslots, -1);
    std::vector<uint32_t> last(cache_.nslots);
    uint32_t clk = 0;
    CK(cudaMemcpyAsync(last.data(), cache_.last_use, cache_.nslots * 4, cudaMemcpyDeviceToHost, st_));
    CK(cudaMemcpyAsync(&clk, cache_.clock, 4, cudaMemcpyDeviceToHost, st_));
    CK(cudaStreamSynchronize(st_));
    for (int i = 0; i < NL * NEXP; i++) {
        const int sl = slot_h_[i];
        if (sl < 0) continue;
        key[sl] = i;
        if (used_[i]) last[sl] = clk * 64u + (uint32_t)(i / NEXP);
    }
    CK(cudaMemcpy(cache_.slot_of, slot_h_, NL * NEXP * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(cache_.key_of, key.data(), cache_.nslots * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(cache_.last_use, last.data(), cache_.nslots * 4, cudaMemcpyHostToDevice));
}

void Engine::prefill(const int32_t* toks, int n, int pos0, float* logits_host, float* top_l, int* top_i,
                     const std::function<void(int, const float*)>& row_cb, int cb_from, const std::function<void(int)>& chunk_end) {
    if (n <= 0) return;
    state_to_copy0();
    if (!ub || dumping || !feed_dir.empty()) {  // no prefill buffers: decode steps
        for (int i = 0; i < n; i++) step(toks[i], pos0 + i, i == n - 1 ? logits_host : nullptr, i == n - 1 ? top_l : nullptr, top_i);
        return;
    }
    for (int c0 = 0; c0 < n; c0 += ub) {
        warm_ = cache_.nslots && !getenv("Q4E_NO_WARM");
        prefill_chunk(toks + c0, std::min(ub, n - c0), pos0 + c0, row_cb, cb_from - c0, c0);
        if (warm_) warm_finish();
        warm_ = false;
        if (chunk_end && c0 + ub < n) chunk_end(pos0 + c0 + ub);
    }
    const int want = logits_host ? 1 : top_l ? 2 : 0;
    if (!want) return;
    head(want);
    CK(cudaStreamSynchronize(st_));
    if (want == 1) memcpy(logits_host, logits_h_, (size_t)NVOCAB * 4);
    else {
        memcpy(top_l, top_h_, TOPN * 4);
        memcpy(top_i, top_h_ + TOPN, TOPN * 4);
    }
}

// f32 reference for k_gemm: block n dequantizes row n (quant.h) and dots it with every token's f16 row.
__global__ void k_ref_mm(int type, const uint8_t* W, size_t row_bytes, int K, const __half* X, int ldx, const int* xidx, int M,
                         float* Y, int ldy) {
    extern __shared__ float wrow[];
    const int n = blockIdx.x;
    if (threadIdx.x == 0) dequant_row(type, W + (size_t)n * row_bytes, wrow, K);
    __syncthreads();
    for (int m = 0; m < M; m++) {
        const __half* x = X + (size_t)(xidx ? xidx[m] : m) * ldx;
        float s = 0.f;
        for (int k = threadIdx.x; k < K; k += blockDim.x) s += wrow[k] * __half2float(x[k]);
        s = block_reduce(s, false);
        if (threadIdx.x == 0) Y[(size_t)m * ldy + n] = s;
    }
}

int Engine::gemm_test() {
    const int M = 100;  // not a multiple of the 64-token tile
    const int KMAX = 8192;
    std::vector<__half> xh((size_t)M * KMAX);
    uint32_t rng = 12345;
    for (auto& v : xh) {
        rng = rng * 1664525u + 1013904223u;
        v = __float2half(((rng >> 8) / 16777216.f) * 4.f - 2.f);
    }
    __half* X;
    float *Y, *R;
    CK(cudaMalloc(&X, xh.size() * 2));
    CK(cudaMemcpy(X, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&Y, (size_t)M * 4096 * 4));
    CK(cudaMalloc(&R, (size_t)M * 4096 * 4));
    float* Y1;  // k_gemm's output: k_gemm2 must give the same bits
    CK(cudaMalloc(&Y1, (size_t)M * 4096 * 4));
    struct Case { const char* name; const uint8_t* w; int type; size_t row_bytes; int K, N; };
    const Layer &l0 = L[0], &l3 = L[3];
    const uint8_t* e0 = trunk_d_;  // layer 0 expert 0 slot in the slab: gate | up | down
    std::vector<Case> cs = {
        {"Q5_K qkvz", l0.qkvz.p, l0.qkvz.type, l0.qkvz.row_bytes, (int)l0.qkvz.cols, 512},
        {"Q8_0 ssm_out", l0.ssm_out.p, l0.ssm_out.type, l0.ssm_out.row_bytes, (int)l0.ssm_out.cols, 512},
        {"Q6_K hc_up", l0.hc_attn_up.p, l0.hc_attn_up.type, l0.hc_attn_up.row_bytes, (int)l0.hc_attn_up.cols, 512},
        {"IQ4_XS expert gate|up", e0, l0.gate_e.type, l0.gate_e.row_bytes, D, 2 * FF},
        {"Q4_K expert down", e0 + DOWN_OFF, l0.down_e.type, l0.down_e.row_bytes, FF, 512},
        {"F32 router", l0.router.p, l0.router.type, l0.router.row_bytes, (int)l0.router.cols, NEXP},
        {"BF16 indexer q", l3.idx_q.p, l3.idx_q.type, l3.idx_q.row_bytes, (int)l3.idx_q.cols, 512},
    };
    int bad = 0;
    std::vector<float> y((size_t)M * 4096), r((size_t)M * 4096);
    auto compare = [&](const char* name, int rows, int N) {
        CK(cudaMemcpy(y.data(), Y, (size_t)rows * N * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r.data(), R, (size_t)rows * N * 4, cudaMemcpyDeviceToHost));
        double se = 0, sr = 0, mx = 0;
        for (size_t i = 0; i < (size_t)rows * N; i++) {
            const double d = (double)y[i] - r[i];
            se += d * d;
            sr += (double)r[i] * r[i];
            mx = std::max(mx, std::fabs(d));
        }
        const double rel = std::sqrt(se / std::max(sr, 1e-30)), mxr = mx / std::sqrt(sr / ((size_t)rows * N));
        const bool ok = rel < 2e-3 && mxr < 2e-2;
        bad += !ok;
        logf("gemmtest: %-24s rel rms err %.2e, max err / rms %.2e  %s", name, rel, mxr, ok ? "ok" : "FAIL");
    };
    auto same_bits = [&](const char* name, size_t n) {
        std::vector<float> a(n), b(n);
        CK(cudaMemcpy(a.data(), Y, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), Y1, n * 4, cudaMemcpyDeviceToHost));
        const size_t diff = (size_t)std::count_if(a.begin(), a.end(), [&](const float& v) { return memcmp(&v, &b[&v - a.data()], 4) != 0; });
        bad += diff != 0;
        logf("gemmtest: %-24s k_gemm2 vs k_gemm: %zu of %zu values differ  %s", name, diff, n, diff ? "FAIL" : "ok");
    };
    for (const auto& c : cs) {
        for (int rows : {M, 37}) {  // 37: k_gemm2's 64-token tiles (groups and short chunks)
            GemmArgs g{};
            g.X = X; g.ldx = KMAX; g.W = c.w; g.row_bytes = c.row_bytes; g.type = c.type; g.N = c.N; g.K = c.K;
            g.Y = Y; g.ldy = c.N; g.M = rows;
            gemm(g, rows, 1, st_);
            g.Y = Y1;
            gemm1(g, rows, 1, st_);
            k_ref_mm<<<c.N, 256, c.K * 4, st_>>>(c.type, c.w, c.row_bytes, c.K, X, KMAX, nullptr, rows, R, c.N);
            CK(cudaStreamSynchronize(st_));
            compare(c.name, rows, c.N);
            same_bits(c.name, (size_t)rows * c.N);
        }
    }
    {  // groups: experts 0 and 5 of layer 0 (gate|up), gathered token rows, as the MoE prefill uses them
        const int n0 = 37, n1 = 70;
        std::vector<int> idx(n0 + n1);
        std::vector<int2> off = {make_int2(0, n0), make_int2(n0, n1)};
        for (int i = 0; i < n0 + n1; i++) idx[i] = (i * 7) % M;
        const uint8_t* wp[2] = {trunk_d_, trunk_d_ + 5 * SLOT};
        int* didx;
        int2* doff;
        const uint8_t** dwp;
        CK(cudaMalloc(&didx, idx.size() * 4));
        CK(cudaMalloc(&doff, off.size() * 8));
        CK(cudaMalloc(&dwp, sizeof wp));
        CK(cudaMemcpy(didx, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(doff, off.data(), off.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dwp, wp, sizeof wp, cudaMemcpyHostToDevice));
        GemmArgs g{};
        g.X = X; g.ldx = KMAX; g.xidx = didx; g.wptr = dwp; g.woff = 0; g.row_bytes = l0.gate_e.row_bytes; g.type = l0.gate_e.type;
        g.N = 2 * FF; g.K = D; g.Y = Y; g.ldy = 2 * FF; g.grp = doff;
        gemm(g, n1, 2, st_);
        g.Y = Y1;
        gemm1(g, n1, 2, st_);
        k_ref_mm<<<2 * FF, 256, D * 4, st_>>>(l0.gate_e.type, wp[0], l0.gate_e.row_bytes, D, X, KMAX, didx, n0, R, 2 * FF);
        k_ref_mm<<<2 * FF, 256, D * 4, st_>>>(l0.gate_e.type, wp[1], l0.gate_e.row_bytes, D, X, KMAX, didx + n0, n1,
                                              R + (size_t)n0 * 2 * FF, 2 * FF);
        CK(cudaStreamSynchronize(st_));
        compare("IQ4_XS 2 groups, gather", n0 + n1, 2 * FF);
        same_bits("IQ4_XS 2 groups, gather", (size_t)(n0 + n1) * 2 * FF);
        // GLU mode: f16(silu(gate) * up) [rows][FF] must equal k_gemm's gate | up rows put through the same expression
        __half* H;
        CK(cudaMalloc(&H, (size_t)(n0 + n1) * FF * 2));
        g.Y = nullptr; g.Yh = H; g.ldy = FF; g.up_off = UP_OFF;
        gemm(g, n1, 2, st_);
        std::vector<__half> hh((size_t)(n0 + n1) * FF);
        std::vector<float> gu((size_t)(n0 + n1) * 2 * FF);
        CK(cudaMemcpy(hh.data(), H, hh.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(gu.data(), Y1, gu.size() * 4, cudaMemcpyDeviceToHost));
        size_t diff = 0;
        for (int r = 0; r < n0 + n1; r++)
            for (int k = 0; k < FF; k++) {
                const float x = gu[(size_t)r * 2 * FF + k];
                const __half want = __float2half(x / (1.f + expf(-x)) * gu[(size_t)r * 2 * FF + FF + k]);
                diff += memcmp(&want, &hh[(size_t)r * FF + k], 2) != 0;
            }
        // host expf may differ from the device's in the last bit: allow a few f16 ties to round the other way
        const bool ok = diff <= hh.size() / 1000;
        bad += !ok;
        logf("gemmtest: %-24s GLU vs k_gemm + host swiglu: %zu of %zu f16 values differ  %s", "IQ4_XS 2 groups", diff, hh.size(), ok ? "ok" : "FAIL");
        cudaFree(H);
        cudaFree(didx); cudaFree(doff); cudaFree(dwp);
    }
    {  // XM = 1 (MoE down): silu(gate) * up from f32 rows, against the same f16 rows built on the host
        std::vector<float> gu((size_t)M * 2 * FF);
        for (auto& v : gu) {
            rng = rng * 1664525u + 1013904223u;
            v = ((rng >> 8) / 16777216.f) * 4.f - 2.f;
        }
        std::vector<__half> h((size_t)M * FF);
        for (int r = 0; r < M; r++)
            for (int k = 0; k < FF; k++) {
                const float x = gu[(size_t)r * 2 * FF + k];
                h[(size_t)r * FF + k] = __float2half(x / (1.f + expf(-x)) * gu[(size_t)r * 2 * FF + FF + k]);
            }
        float* dgu;
        CK(cudaMalloc(&dgu, gu.size() * 4));
        CK(cudaMemcpy(dgu, gu.data(), gu.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(X, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
        GemmArgs g{};
        g.Xs = dgu; g.ldx = 2 * FF; g.W = e0 + DOWN_OFF; g.row_bytes = l0.down_e.row_bytes; g.type = l0.down_e.type;
        g.N = D; g.K = FF; g.Y = Y; g.ldy = D; g.M = M;
        gemm1(g, M, 1, st_, true);
        k_ref_mm<<<D, 256, FF * 4, st_>>>(l0.down_e.type, e0 + DOWN_OFF, l0.down_e.row_bytes, FF, X, FF, nullptr, M, R, D);
        CK(cudaStreamSynchronize(st_));
        compare("Q4_K down, silu input", M, D);
        GemmArgs g2{};  // k_gemm2 on the f16 rows themselves (the MoE down GEMM's input now)
        g2.X = X; g2.ldx = FF; g2.W = e0 + DOWN_OFF; g2.row_bytes = l0.down_e.row_bytes; g2.type = l0.down_e.type;
        g2.N = D; g2.K = FF; g2.Y = Y; g2.ldy = D; g2.M = M;
        gemm(g2, M, 1, st_);
        CK(cudaStreamSynchronize(st_));
        compare("Q4_K down, f16 input", M, D);
        cudaFree(dgu);
    }
    cudaFree(X); cudaFree(Y); cudaFree(R); cudaFree(Y1);
    logf("gemmtest: %s", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

int usage() {
    logf("usage: q4e kld -m MODEL --base BASE.kld --out OUT.kld [--mtp-out MTP.kld]\n"
         "       q4e dump -m MODEL --tokens T.i32 --dump REGEX --dump-dir DIR [--feed DIR] [--logits OUT.f32] [--mtp]\n"
         "       q4e bench -m MODEL --tokens PROMPT.i32 [--gen N (256)] [-c N_CTX]   (Q4E_PROF=1: cudaProfilerStart/Stop around the generation)\n"
         "       q4e ntcheck -m MODEL --tokens T.i32 --at P --gen N [--ub N]   NT = 1..4 steps vs one token per step, bitwise\n"
         "       q4e mtpbench -m MODEL --tokens PROMPT.i32 --gen N --ub N   greedy, plain vs MTP drafts (Q4E_DRAFT_MAX drafts a\n"
         "         step, default 1)\n"
         "       q4e gemmtest -m MODEL   (the prefill GEMM against an f32 reference)\n"
         "       q4e resume -m MODEL --base BASE.kld --ub N [--at P (3001)]   (prompt-cache resume vs one-shot, bit for bit)\n"
         "       q4e predict -m MODEL --tokens T.i32 --at P --gen N [--ub N] [--trace OUT.i32]   M6 study: router L+1 on layer L's\n"
         "         input vs L+1's misses; --trace: every step's experts, int32 [N][40][8] (tools/policy_sim.py)\n"
         "       kld, bench: [--ub N]  batched prefill in chunks of N tokens (PLAN.md 3.6)\n"
         "       all: [--moe-cache-mib N (default 5500, 0 = experts zero-copy)] [--no-graph]");
    return 2;
}

}  // namespace

// q4e kld / q4e dump (see the file comment). a[0] is the mode.
int engine_main(const std::vector<std::string>& a) {
    std::string model, base, out, tokens_path, dump_re, dump_dir, feed, logits_path, mtp_out, trace_path;
    bool mtp = false, graph = true;
    int cache_mib = 5500, n_gen = 256, ctx_arg = 0, ubatch = 0, at = 3001;
    for (size_t i = 1; i < a.size(); i++) {
        auto val = [&](std::string& v) { if (i + 1 >= a.size()) return false; v = a[++i]; return true; };
        bool ok = true;
        if (a[i] == "-m") ok = val(model);
        else if (a[i] == "--base") ok = val(base);
        else if (a[i] == "--out") ok = val(out);
        else if (a[i] == "--tokens") ok = val(tokens_path);
        else if (a[i] == "--dump") ok = val(dump_re);
        else if (a[i] == "--dump-dir") ok = val(dump_dir);
        else if (a[i] == "--feed") ok = val(feed);
        else if (a[i] == "--trace") ok = val(trace_path);
        else if (a[i] == "--logits") ok = val(logits_path);
        else if (a[i] == "--mtp-out") ok = val(mtp_out);
        else if (a[i] == "--mtp") mtp = true;
        else if (a[i] == "--no-graph") graph = false;
        else if (a[i] == "--moe-cache-mib") { std::string v; ok = val(v); cache_mib = atoi(v.c_str()); }
        else if (a[i] == "--gen") { std::string v; ok = val(v); n_gen = atoi(v.c_str()); }
        else if (a[i] == "-c") { std::string v; ok = val(v); ctx_arg = atoi(v.c_str()); }
        else if (a[i] == "--ub") { std::string v; ok = val(v); ubatch = atoi(v.c_str()); }
        else if (a[i] == "--at") { std::string v; ok = val(v); at = atoi(v.c_str()); }
        else ok = false;
        if (!ok) return usage();
    }
    if (model.empty()) return usage();
    std::vector<int32_t> toks;
    int n_ctx = 0, n_chunk = 1;
    if (a[0] == "kld" || a[0] == "resume") {
        if (base.empty() || (out.empty() && a[0] == "kld")) return usage();
        FILE* f = fopen(base.c_str(), "rb");
        char magic[8];
        int32_t hdr[3];
        if (!f || fread(magic, 1, 8, f) != 8 || memcmp(magic, "_logits_", 8) || fread(hdr, 4, 3, f) != 3) { logf("q4e: bad base %s", base.c_str()); return 1; }
        n_ctx = hdr[0];
        n_chunk = hdr[2];
        toks.resize((size_t)n_ctx * n_chunk);
        if (fread(toks.data(), 4, toks.size(), f) != toks.size()) { logf("q4e: short base %s", base.c_str()); return 1; }
        fclose(f);
        if (hdr[1] != NVOCAB) { logf("q4e: base vocab %d != %d", hdr[1], NVOCAB); return 1; }
    } else if (a[0] == "dump" || a[0] == "bench" || a[0] == "ntcheck" || a[0] == "mtpbench" || a[0] == "predict") {
        if (tokens_path.empty() || (a[0] == "dump" && dump_dir.empty())) return usage();
        FILE* f = fopen(tokens_path.c_str(), "rb");
        if (!f) { logf("q4e: cannot read %s", tokens_path.c_str()); return 1; }
        int32_t t;
        while (fread(&t, 4, 1, f) == 1) toks.push_back(t);
        fclose(f);
        n_ctx = std::max(ctx_arg, (int)toks.size() + (a[0] == "bench" || a[0] == "mtpbench" ? n_gen + NTMAX : 0));  // -c: a serving context's VRAM use
    } else if (a[0] == "gemmtest") {
        n_ctx = 64;
    } else {
        return usage();
    }
    Engine e;
    std::string err;
    e.mtp_draft = a[0] == "mtpbench" || getenv("Q4E_MTP_DRAFT");
    if (!e.load(model, n_ctx, cache_mib, err, ubatch)) { logf("q4e: load failed: %s", err.c_str()); return 1; }
    e.use_graph = graph;
    if (a[0] == "gemmtest") return e.gemm_test();
    if (a[0] == "mtpbench") {  // greedy --gen tokens after the prompt: plain steps, then MTP verify + drafts (PLAN.md 4.4)
        // The two token sequences must be equal (batch-invariant kernels); speed, acceptance and tokens per step.
        const int np = (int)toks.size(), N = n_gen;
        if (!e.ub || np < 2) { logf("q4e: mtpbench: needs --ub and a prompt"); return 2; }
        if (e.ple_touch_.joinable()) e.ple_touch_.join();
        e.reset();
        e.prefill(toks.data(), np - 1, 0, nullptr);
        std::vector<uint8_t> snap(e.snap_bytes());
        e.snap_save(snap.data());
        const std::vector<int32_t> hist(toks.begin(), toks.end() - 1);
        float tl[NTMAX * TOPN];
        int ti[NTMAX * TOPN];
        std::vector<int32_t> plain, spec;
        unsigned long long h0 = e.hits(), m0 = e.misses();
        double t0 = now_s();
        for (int i = 0, t = toks[np - 1]; i < N; i++) {
            e.step(t, np - 1 + i, nullptr, tl, ti);
            plain.push_back(t = ti[0]);
        }
        const double t_plain = now_s() - t0;
        const unsigned long long hp = e.hits() - h0, mp = e.misses() - m0;
        h0 = e.hits(); m0 = e.misses();
        const int maxd = std::max(0, std::min(2, getenv("Q4E_DRAFT_MAX") ? atoi(getenv("Q4E_DRAFT_MAX")) : 1));  // rot: 3 columns
        e.snap_load(snap.data(), hist.data(), np - 1);
        int pos = np - 1, nd = 0, steps = 0, drafted = 0, accepted = 0;
        int32_t seq[NTMAX] = {toks[np - 1]}, drafts[NTMAX];
        double t_ver = 0, t_com = 0;
        if (getenv("Q4E_PROF")) cudaProfilerStart();  // the MTP run only
        t0 = now_s();
        while ((int)spec.size() < N) {
            const double c0 = now_s();
            e.verify(seq, 1 + nd, pos, tl, ti);
            const double c1 = now_s();
            int c = 0, s = -1;
            for (; c <= nd; c++) {
                spec.push_back(s = ti[c * TOPN]);
                if ((int)spec.size() == N || c == nd || s != seq[c + 1]) break;
            }
            steps++;
            drafted += nd;
            accepted += c;
            nd = e.commit(c + 1, s, drafts, (int)spec.size() < N ? maxd : 0);
            t_ver += c1 - c0;
            t_com += now_s() - c1;
            pos += c + 1;
            seq[0] = s;
            for (int k = 0; k < nd; k++) seq[1 + k] = drafts[k];
        }
        const double t_spec = now_s() - t0;
        if (getenv("Q4E_PROF")) cudaProfilerStop();
        const unsigned long long hs = e.hits() - h0, msp = e.misses() - m0;
        logf("q4e: mtpbench: expert cache %d slots: plain %.2f %% hits, %.1f MB misses/token; MTP %.2f %% hits, %.1f MB misses/token",
             e.cache_slots(), 100.0 * hp / std::max(1ULL, hp + mp), mp * SLOT / 1e6 / N, 100.0 * hs / std::max(1ULL, hs + msp),
             msp * SLOT / 1e6 / N);
        int same = 0;
        while (same < N && plain[same] == spec[same]) same++;
        logf("q4e: mtpbench: %d tokens after %d: plain %.2f ms/token = %.1f tok/s; MTP %.2f ms/token = %.1f tok/s (x%.2f), "
             "%d steps, %.2f tokens/step, acceptance %.1f %% (%d of %d drafts); per step: verify %.2f ms, catch-up + drafts %.2f ms; "
             "outputs %s (first %d equal)",
             N, np, 1e3 * t_plain / N, N / t_plain, 1e3 * t_spec / N, N / t_spec, t_plain / t_spec, steps, (double)N / steps,
             drafted ? 100.0 * accepted / drafted : 0.0, accepted, drafted, 1e3 * t_ver / steps, 1e3 * t_com / steps,
             same == N ? "equal" : "DIFFER", same);
        return same == N ? 0 : 1;
    }
    if (a[0] == "ntcheck") {  // batched decode vs one token per step (PLAN.md 3.3): every column's logits, the same bits
        // Prefill to --at, snapshot; --gen N tokens as NT = 1 steps (the reference); then from the snapshot the same tokens
        // as steps of NT = 1..4 columns with the head for every column.
        const int P = at, N = n_gen;
        if (P < 1 || P + N > (int)toks.size()) { logf("q4e: ntcheck: needs --at + --gen <= the token count"); return 2; }
        e.reset();
        if (e.ub) e.prefill(toks.data(), P, 0, nullptr);
        else for (int i = 0; i < P; i++) e.step(toks[i], i, nullptr);
        const std::vector<int32_t> hist(toks.begin(), toks.begin() + P);
        std::vector<uint8_t> snap(e.snap_bytes());
        e.snap_save(snap.data());
        std::vector<float> ref((size_t)N * NVOCAB), got((size_t)NTMAX * NVOCAB);
        for (int i = 0; i < N; i++) e.step(toks[P + i], P + i, ref.data() + (size_t)i * NVOCAB);
        int bad_all = 0;
        const std::string nts = getenv("Q4E_NTS") ? getenv("Q4E_NTS") : "1234r";  // the NT values to run (Q4E_PROF: profiled)
        if (getenv("Q4E_PROF")) cudaProfilerStart();
        for (int nt = 1; nt <= NTMAX; nt++) {
            if (nts.find((char)('0' + nt)) == std::string::npos) continue;
            e.snap_load(snap.data(), hist.data(), P);
            int bad = 0, cols = 0;
            double maxd = 0;
            const double t0 = now_s();
            for (int i = 0; i < N; i += nt) {
                const int k = std::min(nt, N - i);
                e.step_n(toks.data() + P + i, k, P + i, got.data(), nullptr, nullptr, true);
                for (int c = 0; c < k; c++) {
                    const float *g = got.data() + (size_t)c * NVOCAB, *r = ref.data() + (size_t)(i + c) * NVOCAB;
                    int nb = 0;
                    for (int v = 0; v < NVOCAB; v++)
                        if (memcmp(g + v, r + v, 4)) { nb++; maxd = std::max(maxd, (double)fabsf(g[v] - r[v])); }
                    bad += nb;
                    cols += nb > 0;
                }
            }
            logf("q4e: ntcheck: NT=%d, %d tokens at %d..%d: %d logits differ in %d columns (max |diff| %g); %.1f ms/token with logits",
                 nt, N, P, P + N - 1, bad, cols, maxd, 1e3 * (now_s() - t0) / N);
            bad_all += bad;
        }
        if (getenv("Q4E_PROF")) { CK(cudaDeviceSynchronize()); cudaProfilerStop(); }
        if (nts.find('r') != std::string::npos) {  // MTP verify shape: NT = 3 rot steps keeping 1, 2 or 3 columns in turn; the next step starts after the kept ones
            e.snap_load(snap.data(), hist.data(), P);
            int bad = 0, steps = 0;
            for (int i = 0; i < N; steps++) {
                const int k = std::min(3, N - i), keep = std::min(k, 1 + steps % 3);
                e.step_n(toks.data() + P + i, k, P + i, got.data(), nullptr, nullptr, true, true);
                for (int c = 0; c < k; c++)
                    bad += memcmp(got.data() + (size_t)c * NVOCAB, ref.data() + (size_t)(i + c) * NVOCAB, (size_t)NVOCAB * 4) != 0;
                e.keep_columns(k, keep);
                i += keep;
            }
            logf("q4e: ntcheck: NT=3 rot, %d steps keeping 1/2/3 columns in turn: %d columns differ", steps, bad);
            bad_all += bad;
        }
        return bad_all ? 1 : 0;
    }
    if (a[0] == "predict") {  // M6 predictor study (PLAN.md 3.5: prefetch only if recall >= 0.5)
        // Teacher-forced steps over the text after --at (the real cache, eager): for layers 1..39, the share of the
        // layer's cache misses that are in the top-K of router L on layer L-1's FFN input (K = 4, 8, 12, 16), the share
        // of all its experts in that top-8.
        const int P = at, N = n_gen;
        if (P < 1 || P + N > (int)toks.size()) { logf("q4e: predict: needs --at + --gen <= the token count"); return 2; }
        CK(cudaMalloc(&e.st_pred_, (size_t)NL * NEXP * 4));
        CK(cudaMalloc(&e.st_eids_, (size_t)NL * TOPK * 4));
        CK(cudaMalloc(&e.st_plan_, (size_t)NL * sizeof(MoePlan)));
        e.use_graph = false;  // the recording copies run in eager steps only
        e.reset();
        if (e.ub) e.prefill(toks.data(), P, 0, nullptr);
        else for (int i = 0; i < P; i++) e.step(toks[i], i, nullptr);
        std::vector<float> pred((size_t)NL * NEXP);
        std::vector<int> eids(NL * TOPK);
        std::vector<MoePlan> plan(NL);
        const int KS[4] = {4, 8, 12, 16};
        long long n_miss = 0, got[4] = {}, n_all = 0, got_all = 0;
        FILE* tf = trace_path.empty() ? nullptr : fopen(trace_path.c_str(), "wb");  // int32 [N][NL][TOPK] experts, for policy replay
        for (int i = 0; i < N; i++) {
            e.step(toks[P + i], P + i, nullptr);
            CK(cudaMemcpy(pred.data(), e.st_pred_, pred.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(eids.data(), e.st_eids_, eids.size() * 4, cudaMemcpyDeviceToHost));
            if (tf) fwrite(eids.data(), 4, eids.size(), tf);
            CK(cudaMemcpy(plan.data(), e.st_plan_, plan.size() * sizeof(MoePlan), cudaMemcpyDeviceToHost));
            for (int l = 1; l < NL; l++) {
                std::vector<int> ord(NEXP);
                for (int x = 0; x < NEXP; x++) ord[x] = x;
                const float* pl = pred.data() + (size_t)(l - 1) * NEXP;
                std::stable_sort(ord.begin(), ord.end(), [&](int a2, int b2) { return pl[a2] > pl[b2]; });
                std::vector<int> rank(NEXP);
                for (int x = 0; x < NEXP; x++) rank[ord[x]] = x;
                for (int k = 0; k < TOPK; k++) got_all += rank[eids[l * TOPK + k]] < TOPK;
                n_all += TOPK;
                for (int u = 0; u < plan[l].nu; u++) {
                    if (plan[l].fill[u] < 0) continue;
                    const int ex = plan[l].fill[u] % NEXP;
                    n_miss++;
                    for (int q = 0; q < 4; q++) got[q] += rank[ex] < KS[q];
                }
            }
        }
        logf("q4e: predict: %d tokens at %d: %.2f misses/token (layers 1-39); recall of misses in router L+1's top-4/8/12/16 on "
             "layer L's input: %.3f / %.3f / %.3f / %.3f; all experts in its top-8: %.3f",
             N, P, (double)n_miss / N, (double)got[0] / std::max(1LL, n_miss), (double)got[1] / std::max(1LL, n_miss),
             (double)got[2] / std::max(1LL, n_miss), (double)got[3] / std::max(1LL, n_miss), (double)got_all / std::max(1LL, n_all));
        if (tf) fclose(tf);
        logf("q4e: predict: expert cache %d slots", e.cache_slots());
        return 0;
    }
    if (a[0] == "resume") {  // prompt-cache resume vs one-shot (PLAN.md 4.4): the logits must be the same bits
        // One-shot prefill of the base's first chunk; then: prefill to --at, save the snapshot and KV rows, overwrite
        // everything with the second chunk, restore, prefill the rest. Rows at..at+63 and the last 64 are compared.
        const int N = n_ctx;
        if (n_chunk < 2 || at < 1 || at + 64 > N - 64 || !e.ub) { logf("q4e: resume: needs --ub, 2 chunks and 1 <= --at <= n_ctx - 128"); return 2; }
        auto keep = [&](int row) { return (row >= at && row < at + 64) || row >= N - 64; };
        std::vector<std::vector<float>> ref(N), got(N);
        e.reset();
        e.prefill(toks.data(), N, 0, nullptr, nullptr, nullptr, [&](int row, const float* lg) { if (keep(row)) ref[row].assign(lg, lg + NVOCAB); }, at);
        // With Q4E_MTP_DRAFT (PLAN.md 4.4, M5): also every KV row (the MTP layer's too) and the recurrent state with
        // h_last after the whole prompt, and the MTP-context logits at the first resumed position (a trunk step at
        // --at with Engine::mtp, the M1-gated path), must be the same bits.
        std::vector<uint8_t> kv_ref(e.kv_bytes(N)), st_ref(e.snap_bytes()), kv_got(kv_ref.size()), st_got(st_ref.size());
        std::vector<float> mref(NVOCAB), mgot(NVOCAB);
        auto mtp_at = [&](float* out) {
            e.mtp_on = true;
            e.mtp_logits_host = out;
            e.step(toks[at], at, nullptr);
            e.mtp_on = false;
            e.mtp_logits_host = nullptr;
        };
        if (e.mtp_draft) {
            e.kv_copy(N, kv_ref.data(), true);
            e.snap_save(st_ref.data());
        }
        e.reset();
        e.prefill(toks.data(), at, 0, nullptr);
        std::vector<uint8_t> snap(e.snap_bytes()), kv(e.kv_bytes(at));
        e.snap_save(snap.data());
        e.kv_copy(at, kv.data(), true);
        if (e.mtp_draft) mtp_at(mref.data());
        e.reset();
        e.prefill(toks.data() + N, N, 0, nullptr);  // the second chunk: every KV row and state value changes
        e.kv_copy(at, kv.data(), false);
        e.snap_load(snap.data(), toks.data(), at);
        if (e.mtp_draft) {
            mtp_at(mgot.data());
            e.kv_copy(at, kv.data(), false);
            e.snap_load(snap.data(), toks.data(), at);
        }
        e.prefill(toks.data() + at, N - at, at, nullptr, nullptr, nullptr, [&](int row, const float* lg) { if (keep(at + row)) got[at + row].assign(lg, lg + NVOCAB); }, 0);
        if (e.mtp_draft) {
            e.kv_copy(N, kv_got.data(), true);
            e.snap_save(st_got.data());
            size_t dk = 0, ds = 0, dm = 0;
            for (size_t i = 0; i < kv_ref.size(); i++) dk += kv_ref[i] != kv_got[i];
            for (size_t i = 0; i < st_ref.size(); i++) ds += st_ref[i] != st_got[i];
            double mm = 0;
            for (int v = 0; v < NVOCAB; v++) {
                dm += memcmp(&mref[v], &mgot[v], 4) != 0;
                mm = std::max(mm, (double)std::fabs(mref[v] - mgot[v]));
            }
            logf("q4e: resume (MTP) at %d of %d: %zu of %zu KV bytes differ, %zu of %zu state bytes; MTP logits at %d: %zu differ, max |d| %.3g  %s",
                 at, N, dk, kv_ref.size(), ds, st_ref.size(), at, dm, mm, dk || ds || dm ? "FAIL" : "PASS");
            if (dk || ds || dm) return 1;
        }
        size_t diff = 0, rows = 0;
        double mx = 0;
        for (int r = 0; r < N; r++) {
            if (!keep(r)) continue;
            rows++;
            for (int v = 0; v < NVOCAB; v++) {
                diff += memcmp(&ref[r][v], &got[r][v], 4) != 0;
                mx = std::max(mx, (double)std::fabs(ref[r][v] - got[r][v]));
            }
        }
        logf("q4e: resume at %d of %d: %zu rows, %zu logits differ, max |d| %.3g  %s", at, N, rows, diff, mx, diff ? "FAIL" : "PASS");
        return diff ? 1 : 0;
    }
    if (a[0] == "bench") {  // decode speed as the server runs it: GPU top-k, greedy = the first candidate; Q4E_PROF=1 marks it.
        // Every 16th token the GPU candidates are checked against a host sort of all the logits (outside the timing).
        std::vector<float> logits(NVOCAB);
        float tl[TOPN];
        int ti[TOPN];
        e.reset();
        if (e.ple_touch_.joinable()) e.ple_touch_.join();  // timing without the background page reads
        const int np = (int)toks.size();
        const char* prof = getenv("Q4E_PROF");  // "prefill": profile the prompt instead of the generation
        const bool prof_pre = prof && !strcmp(prof, "prefill");
        if (prof_pre) cudaProfilerStart();
        double t0 = now_s();
        e.prefill(toks.data(), np, 0, nullptr, tl, ti);  // --ub N: the batched prefill, else decode steps
        const double t_prompt = now_s() - t0;
        if (prof_pre) cudaProfilerStop();
        logf("q4e: bench: prompt %d tokens in %.3f s = %.1f tok/s (%s)", np, t_prompt, np / t_prompt, e.ub ? "prefill" : "decode steps");
        const unsigned long long h0 = e.hits(), m0 = e.misses();
        if (prof && !prof_pre) cudaProfilerStart();
        double t_chk = 0;
        int bad = 0;
        std::vector<int> ix(NVOCAB);
        std::vector<int32_t> hist(toks);
        t0 = now_s();
        for (int i = 0; i < n_gen; i++) {
            if (i % 16 == 0) {
                const double c0 = now_s();
                e.fetch_logits(logits.data());
                for (int v = 0; v < NVOCAB; v++) ix[v] = v;
                std::partial_sort(ix.begin(), ix.begin() + TOPN, ix.end(),
                                  [&](int x, int y) { return logits[x] > logits[y] || (logits[x] == logits[y] && x < y); });
                for (int k = 0; k < TOPN; k++) bad += ix[k] != ti[k] || logits[ix[k]] != tl[k];
                t_chk += now_s() - c0;
            }
            hist.push_back(ti[0]);
            e.step(ti[0], np + i, nullptr, tl, ti);
        }
        const double t_gen = now_s() - t0 - t_chk;
        if (prof && !prof_pre) cudaProfilerStop();
        logf("q4e: bench: GPU top-%d vs host sort: %d of %d candidates differ", TOPN, bad, TOPN * ((n_gen + 15) / 16));
        const double h = (double)(e.hits() - h0), ms = (double)(e.misses() - m0);
        logf("q4e: bench: prompt %d tokens %.1f ms/token; %d generated tokens %.2f ms/token = %.1f tok/s; cache hits %.2f %% "
             "(%.1f MB misses/token)", np, t_prompt * 1000 / np, n_gen, t_gen * 1000 / n_gen, n_gen / t_gen,
             h + ms > 0 ? 100.0 * h / (h + ms) : 0.0, ms * SLOT / 1e6 / std::max(1, n_gen));
        if (const char* ap = getenv("Q4E_APPENDS")) {  // "2,4,8": appends of fresh prompt text after the generation, from
            // one snapshot: decode steps and a prefill chunk in turn, 3 each; medians (TTFT of a short new turn)
            const int P = (int)hist.size();
            std::vector<uint8_t> snap(e.snap_bytes());
            e.snap_save(snap.data());
            int trial = 0;
            for (const char* q = ap; *q;) {
                const int n = atoi(q);
                std::vector<double> ts[3];  // NT = 1 steps, a prefill chunk, NT = 4 steps
                for (int r = 0; r < 9 && n > 0 && n < np && n <= std::max(1, e.ub); r++, trial++) {
                    e.snap_load(snap.data(), hist.data(), P);
                    const int32_t* w = toks.data() + (size_t)(trial * 7919) % (np - n);
                    const double c0 = now_s();
                    if (r % 3 == 1) e.prefill(w, n, P, nullptr, tl, ti);
                    else {
                        const int nt = r % 3 ? NTMAX : 1;
                        for (int i = 0; i < n; i += nt) {
                            const int k = std::min(nt, n - i);
                            e.step_n(w + i, k, P + i, nullptr, i + k == n ? tl : nullptr, ti);
                        }
                    }
                    ts[r % 3].push_back(now_s() - c0);
                }
                for (auto& v : ts) std::sort(v.begin(), v.end());
                if (ts[1].size() == 3)
                    logf("q4e: bench: append %d tokens at %d: decode steps %.1f ms, NT=%d steps %.1f ms, prefill chunk %.1f ms", n, P,
                         1e3 * ts[0][1], NTMAX, 1e3 * ts[2][1], 1e3 * ts[1][1]);
                while (*q && *q != ',') q++;
                if (*q) q++;
            }
        }
        return 0;
    }
    if (a[0] == "dump") {
        e.dumping = true;
        e.dump_re = std::regex(dump_re.empty() ? "." : dump_re);
        e.feed_dir = feed;
        e.mtp_on = mtp;
        std::vector<float> logits(NVOCAB);
        FILE* lf = logits_path.empty() ? nullptr : fopen(logits_path.c_str(), "wb");
        const double t0 = now_s();
        e.reset();
        for (int i = 0; i < n_ctx; i++) {
            e.step(toks[i], i, logits.data());
            if (lf) fwrite(logits.data(), 4, NVOCAB, lf);
        }
        if (lf) fclose(lf);
        logf("q4e: %d tokens in %.1f s (%.1f ms/token)", n_ctx, now_s() - t0, (now_s() - t0) * 1000 / n_ctx);
        e.write_dumps(dump_dir);
        return 0;
    }
    FILE* kf = fopen(out.c_str(), "wb");
    if (!kf) { logf("q4e: cannot write %s", out.c_str()); return 1; }
    kld_header(kf, n_ctx, NVOCAB, n_chunk, toks.data());
    FILE* mf = nullptr;  // MTP-context logits: row i = blk.40 on (token i, trunk h of i - 1), same rows as the trunk file
    std::vector<float> mlog(NVOCAB);
    if (!mtp_out.empty()) {
        mf = fopen(mtp_out.c_str(), "wb");
        if (!mf) { logf("q4e: cannot write %s", mtp_out.c_str()); return 1; }
        kld_header(mf, n_ctx, NVOCAB, n_chunk, toks.data());
        e.mtp_on = true;
    }
    if (!feed.empty()) {
        if (n_chunk != 1) { logf("q4e: --feed needs a one-chunk base"); return 1; }
        e.feed_dir = feed;
    }
    const int first = n_ctx / 2;
    std::vector<float> logits(NVOCAB);
    std::vector<uint16_t> packed(kld_row_u16(NVOCAB));
    int n_match = 0, n_scored = 0;
    const double t0 = now_s();
    if (e.ub && mf) { logf("q4e: --mtp-out needs the decode path (no --ub)"); return 1; }
    for (int c = 0; c < n_chunk; c++) {
        e.reset();
        const int32_t* t = toks.data() + (size_t)c * n_ctx;
        if (e.ub) {  // prefill path: the chunk's tokens in ub-token chunks, logits of the scored rows
            e.prefill(t, n_ctx - 1, 0, nullptr, nullptr, nullptr, [&](int i, const float* lg) {
                int best = 0;
                for (int v = 1; v < NVOCAB; v++)
                    if (lg[v] > lg[best]) best = v;
                n_match += best == t[i + 1];
                n_scored++;
                kld_pack(NVOCAB, lg, packed.data());
                fwrite(packed.data(), 2, packed.size(), kf);
            }, first);
            logf("q4e: chunk %d/%d done (prefill, ub %d), %.1f s, argmax == next token %.2f %%", c + 1, n_chunk, e.ub, now_s() - t0,
                 100.0 * n_match / n_scored);
            continue;
        }
        for (int i = 0; i < n_ctx - 1; i++) {
            const bool score = i >= first;
            e.mtp_logits_host = score && mf ? mlog.data() : nullptr;
            e.step(t[i], i, score ? logits.data() : nullptr);
            if (!score) continue;
            if (mf) {
                kld_pack(NVOCAB, mlog.data(), packed.data());
                fwrite(packed.data(), 2, packed.size(), mf);
            }
            int best = 0;
            for (int v = 1; v < NVOCAB; v++)
                if (logits[v] > logits[best]) best = v;
            n_match += best == t[i + 1];
            n_scored++;
            kld_pack(NVOCAB, logits.data(), packed.data());
            fwrite(packed.data(), 2, packed.size(), kf);
        }
        logf("q4e: chunk %d/%d done, %.1f s, argmax == next token %.2f %%, cache hits %llu misses %llu so far", c + 1, n_chunk,
             now_s() - t0, 100.0 * n_match / n_scored, e.hits(), e.misses());
    }
    fclose(kf);
    if (mf) fclose(mf);
    const double h = (double)e.hits(), ms = (double)e.misses();
    logf("q4e: kld: %d chunks of %d, %d scored, %.1f ms/token, expert cache hits %.2f %% (%.1f MB misses/token)", n_chunk, n_ctx,
         n_scored, (now_s() - t0) * 1000 / (n_chunk * (n_ctx - 1)), h + ms > 0 ? 100.0 * h / (h + ms) : 0.0,
         ms * SLOT / 1e6 / std::max(1, n_chunk * (n_ctx - 1)));
    return 0;
}

namespace {
struct EngineAdapter : EngineIface {
    Engine e;
    int n_ctx() const override { return e.n_ctx; }
    void reset() override { e.reset(); }
    void step(int token, int pos, float* logits) override { e.step(token, pos, logits); }
    // Appends of up to Q4E_APPEND_STEPS tokens (default 20) are NT = 4 decode steps; longer ones are prefill chunks,
    // which upload only the experts they route to (job 49: 16 tokens 95 ms as steps vs 128 ms, 32 tokens 197 vs 139).
    int append_steps = getenv("Q4E_APPEND_STEPS") ? atoi(getenv("Q4E_APPEND_STEPS")) : 20;
    void prefill(const int32_t* toks, int n, int pos0, const std::function<void(int)>& chunk_end) override {
        if (n <= append_steps || !e.ub) e.append(toks, n, pos0);
        else e.prefill(toks, n, pos0, nullptr, nullptr, nullptr, nullptr, 0, chunk_end);
    }
    int max_d = 0;
    int max_drafts() const override { return max_d; }
    void verify(const int32_t* toks, int nt, int pos, float* top_l, int* top_i) override { e.verify(toks, nt, pos, top_l, top_i); }
    void logits_col(int c, float* out) override { e.fetch_logits_col(c, out); }
    int commit(int n_keep, int next, int32_t* drafts, int max_d) override { return e.commit(n_keep, next, drafts, max_d); }
    void step_top(int token, int pos, float* top_l, int* top_i) override { e.step(token, pos, nullptr, top_l, top_i); }
    void logits(float* out) override { e.fetch_logits(out); }
    size_t snap_bytes() const override { return e.snap_bytes(); }
    void snap_save(void* dst) override { e.snap_save(dst); }
    void snap_load(const void* src, const int32_t* toks, int n) override { e.snap_load(src, toks, n); }
    size_t kv_bytes(int n) const override { return e.kv_bytes(n); }
    void kv_save(int n, void* dst) override { e.kv_copy(n, dst, true); }
    void kv_load(int n, const void* src) override { e.kv_copy(n, const_cast<void*>(src), false); }
    void* host_alloc(size_t bytes) override {
        void* p = nullptr;
        return cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess ? p : nullptr;
    }
    void host_free(void* p) override { cudaFreeHost(p); }
    std::string stats() override {
        const unsigned long long h = e.hits(), m = e.misses();
        char b[96];
        snprintf(b, sizeof b, "cache hits %.1f %%", h + m ? 100.0 * h / (h + m) : 0.0);
        return b;
    }
};
}  // namespace

EngineIface* engine_open(const std::string& model, int n_ctx, int cache_mib, std::string& err, int ubatch, int max_drafts) {
    auto* a = new EngineAdapter;
    // The MTP KV of a prompt is filled in its prefill chunks. Verify keeps its columns' states in 3 rotating copies, so
    // a step has at most 3 columns: 2 drafts.
    a->max_d = ubatch ? std::max(0, std::min(2, max_drafts)) : 0;
    a->e.mtp_draft = a->max_d > 0;
    if (!a->e.load(model, n_ctx, cache_mib, err, ubatch)) { delete a; return nullptr; }
    return a;
}
