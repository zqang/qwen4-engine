// q4e_test spike: the M0 calibration measurements (PLAN.md 8, GPU session 2). Run inside tools/hold.sh.
//   q4e_test spike MODEL [--skip-slab]
// Prints "spike: <section> <key> <value>" lines and the M0 gate verdicts. Every matvec case is checked against a
// host emulation of the same q8_1 sums before it is timed.
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "cuda/matvec.cuh"
#include "gguf.h"

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            fprintf(stderr, "spike: %s failed: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__);     \
            exit(1);                                                                                       \
        }                                                                                                  \
    } while (0)

static double now_s() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER v; QueryPerformanceFrequency(&v); return v; }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
static double commit_mib() {
    PROCESS_MEMORY_COUNTERS_EX p{};
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&p, sizeof(p));
    return p.PrivateUsage / 1048576.0;
}
static void out(const char* sec, const char* key, double v, const char* unit = "") {
    printf("spike: %-8s %-44s %12.3f %s\n", sec, key, v, unit);
    fflush(stdout);
}
static int fails = 0;
static void gate(const char* what, bool ok, double v, const char* rule) {
    printf("spike: GATE %-40s %-4s (%.3f; %s)\n", what, ok ? "ok" : "FAIL", v, rule);
    fflush(stdout);
    if (!ok) fails++;
}

// ---------------------------------------------------------------------------------------------------------------
// Host emulation of one row against q8_1 activations: the GPU formula in double, exact integer block sums.
static double emu_row(int type, const uint8_t* w, int nb, const int8_t* aq, const float* ad, const float*, double* mag) {
    double r = 0, m = 0;
    for (int b = 0; b < nb; b++) {
        const int8_t* q8 = aq + (size_t)b * (type == T_Q8_0 ? 32 : 256);
        const float* d8 = ad + (size_t)b * (type == T_Q8_0 ? 1 : 8);
        if (type == T_Q8_0) {
            const uint8_t* bl = w + 34 * b;
            long s = 0;
            for (int i = 0; i < 32; i++) s += (long)(int8_t)bl[2 + i] * q8[i];
            double t = (double)f16_f32(ld16(bl)) * d8[0] * s;
            r += t; m += fabs(t);
        } else if (type == T_Q4_K || type == T_Q5_K) {
            const int bytes = type == T_Q4_K ? 144 : 176;
            const uint8_t* bl = w + (size_t)bytes * b;
            const double d = f16_f32(ld16(bl)), dmin = f16_f32(ld16(bl + 2));
            const uint8_t* qs = bl + (type == T_Q4_K ? 16 : 48);
            const uint8_t* qh = bl + 16;
            for (int j = 0; j < 8; j++) {
                int sc, mn;
                k4_scale_min(bl + 4, j, sc, mn);
                long s = 0, u = 0;
                for (int i = 0; i < 32; i++) {
                    int q = (qs[(j / 2) * 32 + i] >> ((j & 1) * 4)) & 15;
                    if (type == T_Q5_K) q |= ((qh[i] >> j) & 1) << 4;
                    s += (long)q * q8[32 * j + i];
                    u += q8[32 * j + i];
                }
                double t1 = d * sc * d8[j] * s, t2 = dmin * mn * d8[j] * u;
                r += t1 - t2; m += fabs(t1) + fabs(t2);
            }
        } else if (type == T_Q6_K) {
            const uint8_t* bl = w + 210 * b;
            const uint8_t *ql = bl, *qh = bl + 128;
            const int8_t* sc = (const int8_t*)(bl + 192);
            const double d = f16_f32(ld16(bl + 208));
            for (int g = 0; g < 16; g++) {
                long s = 0;
                for (int e = 16 * g; e < 16 * g + 16; e++) {
                    int rr = e / 32, i = e % 32, h = rr / 4, r4 = rr % 4;
                    int lo = (ql[h * 64 + (r4 & 1) * 32 + i] >> (4 * (r4 >> 1))) & 15;
                    int hi = (qh[h * 32 + i] >> (2 * r4)) & 3;
                    s += (long)((lo | (hi << 4)) - 32) * q8[e];
                }
                double t = d * sc[g] * d8[g / 2] * s;
                r += t; m += fabs(t);
            }
        } else if (type == T_IQ4_XS) {
            static const int kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
            const uint8_t* bl = w + 136 * b;
            const double d = f16_f32(ld16(bl));
            const uint16_t sh = ld16(bl + 2);
            for (int j = 0; j < 8; j++) {
                const int ls = ((bl[4 + j / 2] >> (4 * (j & 1))) & 15) | (((sh >> (2 * j)) & 3) << 4);
                const uint8_t* q = bl + 8 + 16 * j;
                long s = 0;
                for (int i = 0; i < 16; i++) s += (long)kv[q[i] & 15] * q8[32 * j + i] + (long)kv[q[i] >> 4] * q8[32 * j + 16 + i];
                double t = d * (ls - 32) * d8[j] * s;
                r += t; m += fabs(t);
            }
        }
    }
    *mag = m;
    return r;
}

// Native rows -> repacked (per row: nb quant blocks, then the d table separately).
static void repack(int type, const uint8_t* src, size_t rows, int nb, std::vector<uint8_t>& q, std::vector<uint8_t>& d) {
    const int bytes = type == T_Q8_0 ? 34 : 210, qb = type == T_Q8_0 ? 32 : 208, doff = type == T_Q8_0 ? 0 : 208;
    q.resize(rows * nb * qb);
    d.resize(rows * nb * 2);
    for (size_t r = 0; r < rows; r++)
        for (int b = 0; b < nb; b++) {
            const uint8_t* bl = src + (r * nb + b) * bytes;
            memcpy(&d[(r * nb + b) * 2], bl + doff, 2);
            memcpy(&q[(r * nb + b) * qb], bl + (type == T_Q8_0 ? 2 : 0), qb);
        }
}

static void launch(int type, bool rp, const MvArgs& m, int slots, cudaStream_t st) {
    switch (type) {
    case T_Q8_0:   rp ? mv_launch<T_Q8_0, true>(m, slots, st) : mv_launch<T_Q8_0, false>(m, slots, st); break;
    case T_Q6_K:   rp ? mv_launch<T_Q6_K, true>(m, slots, st) : mv_launch<T_Q6_K, false>(m, slots, st); break;
    case T_Q4_K:   mv_launch<T_Q4_K, false>(m, slots, st); break;
    case T_Q5_K:   mv_launch<T_Q5_K, false>(m, slots, st); break;
    case T_IQ4_XS: mv_launch<T_IQ4_XS, false>(m, slots, st); break;
    }
}

struct Act {
    int n = 0;
    Q8Act dev{};
    std::vector<int8_t> q;
    std::vector<float> d, s;
};
static Act make_act(int n, uint32_t seed) {
    Act a;
    a.n = n;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(n);
    for (auto& v : x) v = nd(rng) * (rng() % 64 == 0 ? 8.f : 1.f);  // a few outliers, like real activations
    float* dx;
    CK(cudaMalloc(&dx, n * 4));
    CK(cudaMalloc(&a.dev.q, n));
    CK(cudaMalloc(&a.dev.d, n / 32 * 4));
    CK(cudaMalloc(&a.dev.s, n / 32 * 4));
    CK(cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice));
    k_quant_q8_1<<<(n + 255) / 256, 256>>>(dx, a.dev, n);
    CK(cudaDeviceSynchronize());
    a.q.resize(n); a.d.resize(n / 32); a.s.resize(n / 32);
    CK(cudaMemcpy(a.q.data(), a.dev.q, n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a.d.data(), a.dev.d, n / 32 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(a.s.data(), a.dev.s, n / 32 * 4, cudaMemcpyDeviceToHost));
    CK(cudaFree(dx));
    return a;
}

static double g_peak = 0;  // measured DRAM read GB/s
static float graph_ms(cudaGraphExec_t ge, int reps);

// Per-launch time of fn(i, stream), i < N, captured once into a graph and replayed (best of 5 after 3 warm-ups). Decode
// runs as one graph, and plain stream launches on WDDM can leave the GPU idle between kernels.
template <class F> static double graph_us(int N, F fn) {
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    cudaGraph_t gr;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < N; i++) fn(i, st);
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&ge, gr, 0));
    for (int i = 0; i < 3; i++) graph_ms(ge, 1);
    float best = 1e30f;
    for (int r = 0; r < 5; r++) best = std::min(best, graph_ms(ge, 1));
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr)); CK(cudaStreamDestroy(st));
    return best * 1000.0 / N;
}

// A plain 2-D tensor: correctness on sampled rows, then GB/s cycling copies so the data is not L2-resident.
static double mv_case(const Gguf& g, const char* name, bool rp) {
    const GgufTensor* t = g.get(name);
    if (!t) { printf("spike: no tensor %s\n", name); fails++; return 0; }
    const int type = t->type, QK = type == T_Q8_0 ? 32 : 256;
    const int nb = (int)(t->ne[0] / QK), rows = (int)t->ne[1];
    std::vector<uint8_t> rq, rd;
    if (rp) repack(type, t->data, rows, nb, rq, rd);
    const size_t qbytes = rp ? rq.size() : t->nbytes, dbytes = rp ? rd.size() : 0, per = qbytes + dbytes;
    const int K = (int)std::max<size_t>(1, std::min<size_t>(64, (96u << 20) / per + 1));
    uint8_t* dw;
    CK(cudaMalloc(&dw, per * K));
    for (int k = 0; k < K; k++) {
        CK(cudaMemcpy(dw + per * k, rp ? rq.data() : t->data, qbytes, cudaMemcpyHostToDevice));
        if (rp) CK(cudaMemcpy(dw + per * k + qbytes, rd.data(), dbytes, cudaMemcpyHostToDevice));
    }
    Act a = make_act((int)t->ne[0], 1234u + type);
    float* dy;
    CK(cudaMalloc(&dy, rows * 4));
    MvArgs m{};
    m.row_bytes = rp ? (size_t)nb * (type == T_Q8_0 ? 32 : 208) : t->row_bytes;
    m.nb = nb; m.nrows = rows; m.a = a.dev; m.y = dy;
    auto set = [&](int k) { m.W = dw + per * k; m.Wd = rp ? dw + per * k + qbytes : nullptr; };
    set(0);
    launch(type, rp, m, 1, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> y(rows);
    CK(cudaMemcpy(y.data(), dy, rows * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int i = 0; i < 512; i++) {
        const int r = (int)((long long)i * (rows - 1) / 511);
        double mag;
        const double e = emu_row(type, t->data + (size_t)r * t->row_bytes, nb, a.q.data(), a.d.data(), a.s.data(), &mag);
        worst = std::max(worst, fabs(y[r] - e) / (mag + 1e-30));
    }
    const int N = per > (64u << 20) ? 30 : 300;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int i = 0; i < 5; i++) { set(i % K); launch(type, rp, m, 1, 0); }
    CK(cudaEventRecord(e0));
    for (int i = 0; i < N; i++) { set(i % K); launch(type, rp, m, 1, 0); }
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    const double us_stream = ms * 1000.0 / N;
    const double us = graph_us(N, [&](int i, cudaStream_t st) { set(i % K); launch(type, rp, m, 1, st); }), gbs = per / (us * 1e3);
    char key[160];
    snprintf(key, sizeof key, "%s %s%s %dx%d", qtype_info(type)->name, name, rp ? " [repacked]" : "", rows, (int)t->ne[0]);
    printf("spike: matvec   %-58s %8.2f us %7.1f GB/s (%.0f%% of peak) err %.1e %s (stream launches %.2f us)\n", key, us, gbs,
           100 * gbs / g_peak, worst, worst < 1e-5 ? "ok" : "FAIL", us_stream);
    fflush(stdout);
    if (worst >= 1e-5) fails++;
    CK(cudaFree(dw)); CK(cudaFree(dy));
    CK(cudaFree(a.dev.q)); CK(cudaFree(a.dev.d)); CK(cudaFree(a.dev.s));
    return gbs;
}

// 8 routed experts: gate+up (one launch over 16 slots: gate experts, then up experts at +256) and down (8 slots, each
// with its own activation). Fresh random experts per call, as in decode.
static void mv_experts(const Gguf& g, int layer) {
    char n1[64], n2[64], n3[64];
    snprintf(n1, 64, "blk.%d.ffn_gate_exps.weight", layer);
    snprintf(n2, 64, "blk.%d.ffn_up_exps.weight", layer);
    snprintf(n3, 64, "blk.%d.ffn_down_exps.weight", layer);
    const GgufTensor *tg = g.get(n1), *tu = g.get(n2), *td = g.get(n3);
    if (!tg || !tu || !td) { printf("spike: expert tensors missing\n"); fails++; return; }
    std::mt19937 rng(7);
    const int N = 300;
    std::vector<int32_t> ids_gu(N * 16), ids_d(N * 8);
    for (int i = 0; i < N; i++) {
        std::vector<int> e(256);
        for (int k = 0; k < 256; k++) e[k] = k;
        std::shuffle(e.begin(), e.end(), rng);
        for (int k = 0; k < 8; k++) { ids_gu[i * 16 + k] = e[k]; ids_gu[i * 16 + 8 + k] = 256 + e[k]; ids_d[i * 8 + k] = e[k]; }
    }
    int32_t *dig, *did;
    CK(cudaMalloc(&dig, ids_gu.size() * 4)); CK(cudaMalloc(&did, ids_d.size() * 4));
    CK(cudaMemcpy(dig, ids_gu.data(), ids_gu.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(did, ids_d.data(), ids_d.size() * 4, cudaMemcpyHostToDevice));
    // gate and up must share one expert stride for the +256 trick
    if (tg->nbytes != tu->nbytes || tg->type != T_IQ4_XS || td->type != T_Q4_K) { printf("spike: unexpected expert types\n"); fails++; return; }
    uint8_t *dgu, *dd;
    CK(cudaMalloc(&dgu, tg->nbytes * 2)); CK(cudaMalloc(&dd, td->nbytes));
    CK(cudaMemcpy(dgu, tg->data, tg->nbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dgu + tg->nbytes, tu->data, tu->nbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dd, td->data, td->nbytes, cudaMemcpyHostToDevice));
    const int rows_gu = (int)tg->ne[1], nb_gu = (int)(tg->ne[0] / 256), rows_d = (int)td->ne[1], nb_d = (int)(td->ne[0] / 256);
    const size_t eb_gu = tg->nbytes / 256, eb_d = td->nbytes / 256;
    Act a1 = make_act((int)tg->ne[0], 99), a2 = make_act((int)td->ne[0] * 8, 98);
    float *y1, *y2;
    CK(cudaMalloc(&y1, 16 * rows_gu * 4)); CK(cudaMalloc(&y2, 8 * rows_d * 4));
    MvArgs m1{}, m2{};
    m1.W = dgu; m1.row_bytes = tg->row_bytes; m1.nb = nb_gu; m1.nrows = rows_gu; m1.expert_bytes = eb_gu; m1.a = a1.dev; m1.y = y1;
    m2.W = dd; m2.row_bytes = td->row_bytes; m2.nb = nb_d; m2.nrows = rows_d; m2.expert_bytes = eb_d; m2.act_stride = (int)td->ne[0];
    m2.a = a2.dev; m2.y = y2;
    m1.ids = dig; m2.ids = did;
    mv_launch<T_IQ4_XS, false>(m1, 16, 0);
    mv_launch<T_Q4_K, false>(m2, 8, 0);
    CK(cudaDeviceSynchronize());
    std::vector<float> h1(16 * rows_gu), h2(8 * rows_d);
    CK(cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h2.data(), y2, h2.size() * 4, cudaMemcpyDeviceToHost));
    double w1 = 0, w2 = 0;
    for (int s = 0; s < 16; s++)
        for (int r = 0; r < rows_gu; r += 37) {
            const int e = ids_gu[s];
            const uint8_t* row = (e < 256 ? tg->data + (size_t)e * eb_gu : tu->data + (size_t)(e - 256) * eb_gu) + (size_t)r * tg->row_bytes;
            double mag, v = emu_row(T_IQ4_XS, row, nb_gu, a1.q.data(), a1.d.data(), a1.s.data(), &mag);
            w1 = std::max(w1, fabs(h1[s * rows_gu + r] - v) / (mag + 1e-30));
        }
    for (int s = 0; s < 8; s++)
        for (int r = 0; r < rows_d; r += 37) {
            const uint8_t* row = td->data + (size_t)ids_d[s] * eb_d + (size_t)r * td->row_bytes;
            const int o = s * (int)td->ne[0];
            double mag, v = emu_row(T_Q4_K, row, nb_d, a2.q.data() + o, a2.d.data() + o / 32, a2.s.data() + o / 32, &mag);
            w2 = std::max(w2, fabs(h2[s * rows_d + r] - v) / (mag + 1e-30));
        }
    cudaEvent_t e0, e1, e2;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < N; i++) { m1.ids = dig + 16 * i; mv_launch<T_IQ4_XS, false>(m1, 16, 0); }
    CK(cudaEventRecord(e1));
    for (int i = 0; i < N; i++) { m2.ids = did + 8 * i; mv_launch<T_Q4_K, false>(m2, 8, 0); }
    CK(cudaEventRecord(e2));
    CK(cudaEventSynchronize(e2));
    float ms1, ms2;
    CK(cudaEventElapsedTime(&ms1, e0, e1)); CK(cudaEventElapsedTime(&ms2, e1, e2));
    const double b1 = 16.0 * eb_gu, b2 = 8.0 * eb_d;
    const double us1 = graph_us(N, [&](int i, cudaStream_t st) { m1.ids = dig + 16 * i; mv_launch<T_IQ4_XS, false>(m1, 16, st); });
    const double us2 = graph_us(N, [&](int i, cudaStream_t st) { m2.ids = did + 8 * i; mv_launch<T_Q4_K, false>(m2, 8, st); });
    printf("spike: matvec   experts with stream launches: gate+up %.2f us, down %.2f us\n", ms1 * 1000 / N, ms2 * 1000 / N);
    printf("spike: matvec   %-58s %8.2f us %7.1f GB/s (%.0f%% of peak) err %.1e %s\n", "IQ4_XS 8 experts gate+up (16 x 512x2048)", us1,
           b1 / (us1 * 1e3), 100 * b1 / (us1 * 1e3) / g_peak, w1, w1 < 1e-5 ? "ok" : "FAIL");
    printf("spike: matvec   %-58s %8.2f us %7.1f GB/s (%.0f%% of peak) err %.1e %s\n", "Q4_K 8 experts down (8 x 2048x512)", us2,
           b2 / (us2 * 1e3), 100 * b2 / (us2 * 1e3) / g_peak, w2, w2 < 1e-5 ? "ok" : "FAIL");
    fflush(stdout);
    if (w1 >= 1e-5 || w2 >= 1e-5) fails++;
    CK(cudaFree(dgu)); CK(cudaFree(dd)); CK(cudaFree(y1)); CK(cudaFree(y2)); CK(cudaFree(dig)); CK(cudaFree(did));
}

// ---------------------------------------------------------------------------------------------------------------
__global__ void k_empty() {}
__global__ void k_read(const int4* __restrict__ p, size_t n16, int* out) {
    int4 acc = make_int4(0, 0, 0, 0);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
        const int4 v = p[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x7fffffff) *out = 1;  // keeps the loads
}
__global__ void k_fill(const int4* __restrict__ src, int4* __restrict__ dst, size_t n16) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) dst[i] = src[i];
}
__global__ void k_flag(volatile int* f, int v) { *f = v; }
static void CUDART_CB host_noop(void*) {}

static float graph_ms(cudaGraphExec_t ge, int reps) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaGraphLaunch(ge, 0));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; i++) CK(cudaGraphLaunch(ge, 0));
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    return ms / reps;
}

static void peak_bw(int sms) {
    const size_t n = 1ull << 30;
    int4* p;
    int* o;
    CK(cudaMalloc(&p, n)); CK(cudaMalloc(&o, 4));
    CK(cudaMemset(p, 1, n));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    k_read<<<sms * 8, 256>>>(p, n / 16, o);
    CK(cudaEventRecord(e0));
    for (int i = 0; i < 10; i++) k_read<<<sms * 8, 256>>>(p, n / 16, o);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    g_peak = 10.0 * n / (ms * 1e6);
    out("device", "read bandwidth, 1 GiB streaming read", g_peak, "GB/s");
    CK(cudaFree(p)); CK(cudaFree(o));
}

static void boundaries(int sms) {
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    // (1) a real launch, capture, instantiate, replay: 480 dependent empty kernels
    cudaGraph_t gr;
    cudaGraphExec_t ge;
    double t0 = now_s();
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 480; i++) k_empty<<<1, 32, 0, st>>>();
    CK(cudaStreamEndCapture(st, &gr));
    double t1 = now_s();
    CK(cudaGraphInstantiate(&ge, gr, 0));
    double t2 = now_s();
    out("graph", "capture 480 kernels", (t1 - t0) * 1e3, "ms");
    out("graph", "instantiate 480 kernels", (t2 - t1) * 1e3, "ms");
    const float ms_empty = graph_ms(ge, 50);
    out("graph", "boundary: empty kernel in a graph", ms_empty * 1000 / 480, "us");
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
    // (3) kernels that each read 1 or 2 MB of distinct data (not L2-resident)
    for (double mb : {1.0, 2.0}) {
        const size_t n = (size_t)(mb * 1048576), nbuf = 48;
        int4* p;
        int* o;
        CK(cudaMalloc(&p, n * nbuf)); CK(cudaMalloc(&o, 4));
        CK(cudaMemset(p, 3, n * nbuf));
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 480; i++) k_read<<<sms * 2, 256, 0, st>>>(p + (i % nbuf) * n / 16, n / 16, o);
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        const double per = graph_ms(ge, 20) * 1000 / 480, ideal = n / (g_peak * 1e3);
        char k[80];
        snprintf(k, sizeof k, "boundary: %.0f MB read kernel, minus ideal %.2f us", mb, ideal);
        out("graph", k, per - ideal, "us");
        snprintf(k, sizeof k, "%.0f MB read kernel in a graph (per kernel)", mb);
        out("graph", k, per, "us");
        if (mb == 1.0) gate("boundary <= 3 us in a graph", per - ideal <= 3.0, per - ideal, "M0 spike");
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
        CK(cudaFree(p)); CK(cudaFree(o));
    }
    // (6) host node inside a graph
    for (int host = 0; host < 2; host++) {
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        k_empty<<<1, 32, 0, st>>>();
        if (host) CK(cudaLaunchHostFunc(st, host_noop, nullptr));
        k_empty<<<1, 32, 0, st>>>();
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        static float base;
        const float ms = graph_ms(ge, 500);
        if (!host) base = ms;
        else {
            out("graph", "host node latency (graph with - without)", (ms - base) * 1000, "us");
            gate("host node <= 100 us", (ms - base) * 1000 <= 100, (ms - base) * 1000, "M0 spike");
        }
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
    }
    // (7) host round trips
    {
        const int N = 2000;
        double a = now_s();
        for (int i = 0; i < N; i++) { k_empty<<<1, 32, 0, st>>>(); CK(cudaStreamSynchronize(st)); }
        out("host", "launch + cudaStreamSynchronize", (now_s() - a) / N * 1e6, "us");
        int* hf;
        CK(cudaHostAlloc(&hf, 4, cudaHostAllocMapped));
        int* df;
        CK(cudaHostGetDevicePointer(&df, hf, 0));
        *(volatile int*)hf = 0;
        a = now_s();
        for (int i = 1; i <= N; i++) {
            k_flag<<<1, 1, 0, st>>>(df, i);
            while (*(volatile int*)hf != i) {}
        }
        out("host", "launch + spin on a mapped flag", (now_s() - a) / N * 1e6, "us");
        CK(cudaStreamSynchronize(st));
        cudaEvent_t ev;
        CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
        a = now_s();
        for (int i = 0; i < N; i++) {
            k_empty<<<1, 32, 0, st>>>();
            CK(cudaEventRecord(ev, st));
            while (cudaEventQuery(ev) == cudaErrorNotReady) {}
        }
        out("host", "launch + poll cudaEventQuery", (now_s() - a) / N * 1e6, "us");
        CK(cudaFreeHost(hf));
    }
    CK(cudaStreamDestroy(st));
}

// ---------------------------------------------------------------------------------------------------------------
struct Piece { const uint8_t* src; size_t off, len; };

static void slab(const Gguf& g, int sms) {
    const size_t SLAB = 17501ull << 20;
    std::vector<Piece> pieces;
    size_t total = 0;
    for (const auto& t : g.tensors)
        if (t.name.find("_exps.weight") != std::string::npos) {
            for (size_t o = 0; o < t.nbytes; o += 64u << 20)
                pieces.push_back({t.data + o, total + o, std::min<size_t>(64u << 20, t.nbytes - o)});
            total += t.nbytes;
        }
    out("slab", "expert bytes in the model", total / 1048576.0, "MiB");
    const double c0 = commit_mib();
    double a = now_s();
    uint8_t* h;
    CK(cudaHostAlloc(&h, SLAB, cudaHostAllocMapped | cudaHostAllocPortable));
    const double t_alloc = now_s() - a;
    out("slab", "cudaHostAlloc(17,501 MiB, mapped): alloc + pin", t_alloc, "s");
    out("slab", "commit growth after alloc", commit_mib() - c0, "MiB");
    uint8_t* dh;
    CK(cudaHostGetDevicePointer(&dh, h, 0));
    // dense upload source: the first 2 GiB of non-expert tensors, from the mapping (pageable)
    std::vector<Piece> dense;
    size_t dtotal = 0;
    for (const auto& t : g.tensors)
        if (t.name.find("_exps.weight") == std::string::npos && t.name.find("per_layer_token_embd") == std::string::npos &&
            dtotal < (2ull << 30)) {
            dense.push_back({t.data, dtotal, t.nbytes});
            dtotal += t.nbytes;
        }
    uint8_t* ddense;
    const double cm0 = commit_mib();
    CK(cudaMalloc(&ddense, dtotal));
    const double dev_commit = commit_mib() - cm0;  // WDDM may charge device memory to the process commit
    char dk[96];
    snprintf(dk, sizeof dk, "commit growth from cudaMalloc(%.0f MiB of VRAM)", dtotal / 1048576.0);
    out("slab", dk, dev_commit, "MiB");
    double t6 = 0;
    for (int nt : {2, 4, 6}) {
        std::atomic<size_t> next{0};
        std::thread up;
        double t_up = 0;
        if (nt == 6)
            up = std::thread([&] {
                const double u = now_s();
                for (const auto& p : dense) cudaMemcpy(ddense + p.off, p.src, p.len, cudaMemcpyHostToDevice);
                t_up = now_s() - u;
            });
        a = now_s();
        std::vector<std::thread> th;
        for (int i = 0; i < nt; i++)
            th.emplace_back([&] {
                for (size_t k; (k = next.fetch_add(1)) < pieces.size();) memcpy(h + pieces[k].off, pieces[k].src, pieces[k].len);
            });
        for (auto& x : th) x.join();
        const double t = now_s() - a;
        char key[96];
        snprintf(key, sizeof key, "copy %.0f MiB from the mmap, %d threads%s", total / 1048576.0, nt, nt == 6 ? " + 2 GiB upload" : "");
        out("slab", key, t, "s");
        if (nt == 6) {
            up.join();
            out("slab", "dense upload (pageable mmap -> device), parallel", t_up, "s");
            out("slab", "dense upload rate", dtotal / (t_up * 1e9), "GB/s");
            t6 = t;
        }
    }
    const double commit = commit_mib();
    out("slab", "process commit after touching every slab page", commit, "MiB");
    gate("slab commit <= 18,000 MiB", commit - c0 - dev_commit <= 18000, commit - c0 - dev_commit, "M0 spike (growth less the VRAM buffer)");
    gate("slab alloc + pin <= 5 s", t_alloc <= 5, t_alloc, "M0 spike");
    gate("threaded 17.5 GB copy <= 5 s (6 threads)", t6 <= 5, t6, "M0 spike");
    gate("start path <= 15 s (alloc + copy)", t_alloc + t6 <= 15, t_alloc + t6, "M0 spike");
    // in-graph SM copy fill: 28 random experts (~47 MB, one token's misses) from the mapped slab into VRAM
    const size_t ex = 1786880;  // 1.704 MB, one expert's gate+up+down
    uint8_t* dst;
    CK(cudaMalloc(&dst, ex * 28));
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(5);
    double best = 0;
    for (int blocks : {4, 8, 16, 32}) {
        cudaGraph_t gr;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 28; i++) {
            const size_t off = (rng() % (total / ex - 1)) * ex;
            k_fill<<<blocks, 512, 0, st>>>((const int4*)(dh + off), (int4*)(dst + i * ex), ex / 16);
        }
        CK(cudaStreamEndCapture(st, &gr));
        CK(cudaGraphInstantiate(&ge, gr, 0));
        const double ms = graph_ms(ge, 20), gbs = 28.0 * ex / (ms * 1e6);
        char key[80];
        snprintf(key, sizeof key, "in-graph SM fill, 28 experts, %d CTAs x 512", blocks);
        out("fill", key, gbs, "GB/s");
        best = std::max(best, gbs);
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
    }
    {
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, st));
        for (int r = 0; r < 20; r++)
            for (int i = 0; i < 28; i++) CK(cudaMemcpyAsync(dst + i * ex, h + (size_t)(rng() % (total / ex - 1)) * ex, ex, cudaMemcpyHostToDevice, st));
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        out("fill", "copy engine (cudaMemcpyAsync), 28 experts", 20 * 28.0 * ex / (ms * 1e6), "GB/s");
    }
    gate("in-graph fill >= 18 GB/s", best >= 18, best, ">= 18 go, 15-18 lower M2 target, < 15 re-plan");
    a = now_s();
    CK(cudaFreeHost(h));
    out("slab", "cudaFreeHost", now_s() - a, "s");
    CK(cudaFree(ddense));
    // (5) cudaHostRegister of shard 1's expert range, in place in the file mapping (experiment)
    const uint8_t *lo = nullptr, *hi = nullptr;
    for (const auto& t : g.tensors)
        if (t.shard == 0 && t.name.find("_exps.weight") != std::string::npos) {
            if (!lo || t.data < lo) lo = t.data;
            if (!hi || t.data + t.nbytes > hi) hi = t.data + t.nbytes;
        }
    if (lo) {
        const uintptr_t pa = (uintptr_t)lo & ~(uintptr_t)4095, pe = ((uintptr_t)hi + 4095) & ~(uintptr_t)4095;
        a = now_s();
        cudaError_t e = cudaHostRegister((void*)pa, pe - pa, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        const double tr = now_s() - a;
        printf("spike: register shard-1 expert range %.0f MiB: %s in %.3f s\n", (pe - pa) / 1048576.0, cudaGetErrorString(e), tr);
        if (e == cudaSuccess) {
            uint8_t* dr;
            CK(cudaHostGetDevicePointer(&dr, (void*)pa, 0));
            cudaGraph_t gr;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            for (int i = 0; i < 28; i++)
                k_fill<<<16, 512, 0, st>>>((const int4*)(dr + (rng() % ((pe - pa) / ex - 1)) * ex), (int4*)(dst + i * ex), ex / 16);
            CK(cudaStreamEndCapture(st, &gr));
            CK(cudaGraphInstantiate(&ge, gr, 0));
            out("fill", "in-graph SM fill from the registered mapping", 28.0 * ex / (graph_ms(ge, 20) * 1e6), "GB/s");
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
            a = now_s();
            CK(cudaHostUnregister((void*)pa));
            out("slab", "cudaHostUnregister", now_s() - a, "s");
        } else {
            cudaGetLastError();
        }
    }
    CK(cudaFree(dst));
    CK(cudaStreamDestroy(st));
}

int spike_main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: q4e_test spike MODEL [--skip-slab | --only-slab]\n"); return 2; }
    const std::string opt = argc > 3 ? argv[3] : "";
    const bool skip_slab = opt == "--skip-slab", only_slab = opt == "--only-slab";
    Gguf g;
    std::string err;
    if (!g.open(argv[2], err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    size_t fr, tot;
    CK(cudaMemGetInfo(&fr, &tot));
    printf("spike: device %s, %d SMs, sm_%d%d\n", p.name, p.multiProcessorCount, p.major, p.minor);
    out("device", "cudaMemGetInfo free (desktop apps open)", fr / 1048576.0, "MiB");
    out("device", "cudaMemGetInfo total", tot / 1048576.0, "MiB");
    peak_bw(p.multiProcessorCount);
    if (only_slab) {
        slab(g, p.multiProcessorCount);
        printf("spike: %s, %d check or gate failures\n", fails ? "FAIL" : "PASS", fails);
        return fails ? 1 : 0;
    }
    // (2) matvec, GGUF-native vs repacked
    const double big1 = mv_case(g, "blk.0.attn_qkv_gate.weight", false);
    mv_case(g, "blk.3.attn_q.weight", false);
    mv_case(g, "blk.3.attn_q.weight", true);
    mv_case(g, "blk.0.ssm_out.weight", false);
    mv_case(g, "blk.0.ssm_out.weight", true);
    const double head = mv_case(g, "output.weight", false);
    const double head_rp = mv_case(g, "output.weight", true);
    mv_case(g, "blk.0.hc_attn_down_inject.weight", false);
    mv_case(g, "blk.0.hc_attn_down_inject.weight", true);
    mv_case(g, "blk.0.hc_attn_up.weight", false);
    mv_case(g, "blk.0.hc_attn_up.weight", true);
    mv_experts(g, 0);
    const double big = std::max({big1, head, head_rp});
    gate("big-shape matvec >= 0.6 x 912 GB/s", big >= 0.6 * 912, big, "best of Q5_K qkv / Q6_K head");
    boundaries(p.multiProcessorCount);
    if (!skip_slab) slab(g, p.multiProcessorCount);
    CK(cudaMemGetInfo(&fr, &tot));
    out("device", "cudaMemGetInfo free at the end", fr / 1048576.0, "MiB");
    printf("spike: %s, %d check or gate failures\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
