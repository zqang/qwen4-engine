// refdump: test-only (never shipped). Drives llama.cpp b13171's llama.dll through its C API to make reference data:
// teacher-forced argmax and llama-perplexity-format log-probs (.kld) for a token file, and named graph tensors (.npy).
//
//   refdump --mode tok -m FIRST_SHARD --docs DOCS.bin --out IDS.bin [--special]
//   refdump --mode cpu|cuda -m FIRST_SHARD --tokens T.i32 [--ctx N] [--first F] [--kld OUT.kld] [--argmax OUT.i32] [--logits OUT.f32]
//           [--mtp-kld MTP.kld] [--dump REGEX --dump-dir DIR (one chunk; -ub 1 stacks decode calls)] [-t THREADS] [-b BATCH] [-ub UBATCH] [--prefill P] [--split A,B,..] [--kv CELLS] [--dll-dir C:\llama\b13171]
//
// --prefill P splits positions 0..P-1 as llama-server b13171 splits a P-token prompt for a hybrid model (batches of
// up to 2048, cut 4 + 512 and 4 tokens before the end for its checkpoints; server-context.cpp 4496-4513), then
// decodes every later position alone, as greedy output does. --split A,B,.. gives the batch sizes per chunk
// explicitly (positions after them are decoded alone). Each scored position whose argmax is not the next
// token is logged with its gap.
//
// Tokens are split into chunks of --ctx (default: the whole file); memory is cleared per chunk; positions first..ctx-2
// of each chunk are scored against the next token (first defaults to ctx/2, as llama-perplexity does). The .kld file is
// written only when first == ctx/2, so llama-perplexity --kl-divergence can read it.
//
// tok mode loads the vocabulary only and tokenizes each document of DOCS.bin ([u32 bytes][UTF-8] repeated) with
// add_special off and parse_special as --special says; IDS.bin gets [i32 n][n x i32] per document (tokenizer goldens).
//
// cpu mode is pure CPU math: run it with CUDA_VISIBLE_DEVICES=-1 (tools/refdump.sh does). devices = {CPU},
// n_gpu_layers = 0, no_host, op_offload off. cuda mode is PLAN.md's gate config: experts of layers 0-39 and the PLE
// table in host memory, 4,400 MiB in-graph MoE cache with CPU share 0, load mode none, flash attention on.
#include <windows.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>

#include "llama.h"

#define FN(f) static decltype(&f) p_##f;
#define LLAMA_FNS(X)                                                                                                     \
    X(llama_backend_init) X(llama_model_default_params) X(llama_context_default_params) X(llama_model_load_from_file)   \
    X(llama_init_from_model) X(llama_model_get_vocab) X(llama_vocab_n_tokens) X(llama_get_memory) X(llama_memory_clear) \
    X(llama_batch_ext_init) X(llama_batch_ext_free) X(llama_batch_ext_clear) X(llama_batch_ext_add_token)               \
    X(llama_batch_ext_set_pos) X(llama_batch_ext_set_output_logits) X(llama_process) X(llama_get_logits)               \
    X(llama_synchronize) X(llama_free) X(llama_model_free) X(llama_tokenize) X(llama_set_embeddings_nextn)           \
    X(llama_get_embeddings_nextn) X(llama_batch_ext_set_embd_state) X(llama_model_n_embd_out)
#define GGML_FNS(X)                                                                                                      \
    X(ggml_backend_load_all_from_path) X(ggml_backend_dev_by_type) X(ggml_backend_dev_buffer_type)                      \
    X(ggml_backend_tensor_get) X(ggml_nbytes) X(ggml_is_contiguous)
LLAMA_FNS(FN)
GGML_FNS(FN)

static HMODULE g_mods[3];

static void* sym(const char* name) {
    for (HMODULE m : g_mods)
        if (m)
            if (void* p = (void*)GetProcAddress(m, name)) return p;
    fprintf(stderr, "refdump: %s not found in llama.dll / ggml.dll / ggml-base.dll\n", name);
    exit(1);
}

static bool load_dlls(const std::string& dir) {
    std::wstring w(dir.begin(), dir.end());
    SetDllDirectoryW(w.c_str());
    const wchar_t* names[] = {L"\\llama.dll", L"\\ggml.dll", L"\\ggml-base.dll"};
    for (int i = 0; i < 3; i++)
        if (!(g_mods[i] = LoadLibraryExW((w + names[i]).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH))) {
            fprintf(stderr, "refdump: cannot load %ls (error %lu)\n", (w + names[i]).c_str(), GetLastError());
            return false;
        }
#define BIND(f) p_##f = (decltype(&f))sym(#f);
    LLAMA_FNS(BIND)
    GGML_FNS(BIND)
    return true;
}

// llama-perplexity's nearest_int and log_softmax packing (tools/perplexity/perplexity.cpp 72-106), unchanged.
static inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

static void pack_log_probs(int n_vocab, const float* logits, uint16_t* log_prob) {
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
        for (int i = 0; i < n_vocab; ++i) log_prob[i] = logits[i] > min_logit ? nearest_int(inv_scale * (logits[i] - min_logit)) : 0;
    } else {
        memset(log_prob, 0, n_vocab * sizeof(uint16_t));
    }
}

struct Dump {
    std::regex re;
    std::string dir;
    std::unordered_map<std::string, int> seen;  // per decode call: name -> count, for the "#n" suffix
    struct Acc { std::vector<float> data; int64_t ne[5]; int nd = 0, calls = 0; bool is_int = false; };
    std::unordered_map<std::string, Acc> acc;   // rows of every decode call, written once at the end
    std::vector<std::string> order;
    int n_written = 0;
};

static void write_npy(const std::string& path, const void* data, const int64_t* ne, int nd, const char* descr = "<f4") {
    std::string shape = "(";
    for (int d = nd - 1; d >= 0; d--) shape += std::to_string(ne[d]) + (nd == 1 ? "," : d ? ", " : "");
    shape += ")";
    std::string hdr = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': " + shape + ", }";
    while ((10 + hdr.size() + 1) % 64) hdr += ' ';
    hdr += '\n';
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "refdump: cannot write %s\n", path.c_str()); exit(1); }
    unsigned short n = (unsigned short)hdr.size();
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&n, 2, 1, f);
    fwrite(hdr.data(), 1, hdr.size(), f);
    int64_t count = 1;
    for (int d = 0; d < nd; d++) count *= ne[d];
    fwrite(data, 4, (size_t)count, f);
    fclose(f);
}

static bool eval_cb(ggml_tensor* t, bool ask, void* ud) {
    Dump* d = (Dump*)ud;
    if (!std::regex_search(t->name, d->re)) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) {
        fprintf(stderr, "refdump: skip %s (type %d)\n", t->name, (int)t->type);
        return true;
    }
    // views are gathered element by element from their byte span (ggml_nbytes covers the strided extent)
    std::vector<uint8_t> raw(p_ggml_nbytes(t));
    p_ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> buf((size_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]));
    size_t k0 = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++)
                    memcpy(&buf[k0++], raw.data() + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], 4);
    int k = d->seen[t->name]++;
    std::string name = t->name;
    for (char& c : name)
        if (c == '/' || c == '\\' || c == ':' || c == ' ') c = '_';
    if (k) name += "#" + std::to_string(k);
    int nd = 4;
    while (nd > 1 && t->ne[nd - 1] == 1) nd--;
    auto it = d->acc.find(name);
    if (it == d->acc.end()) {
        it = d->acc.emplace(name, Dump::Acc{}).first;
        for (int i = 0; i < 4; i++) it->second.ne[i] = t->ne[i];
        it->second.nd = nd;
        it->second.is_int = t->type == GGML_TYPE_I32;
        d->order.push_back(name);
    }
    it->second.data.insert(it->second.data.end(), buf.begin(), buf.end());
    it->second.calls++;
    return true;
}

// One .npy per name: the tensor of a single decode call keeps its shape; several calls (decode, -ub 1) are stacked
// on a new outer axis, so token-major tensors read as [calls, per-call shape].
static void write_dumps(Dump& d) {
    for (const auto& name : d.order) {
        Dump::Acc& a = d.acc[name];
        int nd = a.nd;
        if (a.calls > 1) a.ne[nd++] = a.calls;
        write_npy(d.dir + "\\" + name + ".npy", a.data.data(), a.ne, nd, a.is_int ? "<i4" : "<f4");
        d.n_written++;
    }
}

int main(int argc, char** argv) {
    std::string mtp_path;
    std::string mode = "cpu", model, tok_path, kld_path, argmax_path, logits_path, dump_re, dump_dir, dll_dir = "C:\\llama\\b13171";
    std::vector<int> split;
    std::string docs_path, out_path;
    bool special = false;
    int n_ctx = 0, first = -1, threads = 4, n_batch = 2048, n_ubatch = 512, prefill = 0, kv_cells = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "refdump: missing value for %s\n", a.c_str()); exit(2); }
            return argv[++i];
        };
        if (a == "--mode") mode = next();
        else if (a == "-m") model = next();
        else if (a == "--tokens") tok_path = next();
        else if (a == "--ctx") n_ctx = atoi(next().c_str());
        else if (a == "--first") first = atoi(next().c_str());
        else if (a == "--kld") kld_path = next();
        else if (a == "--argmax") argmax_path = next();
        else if (a == "--logits") logits_path = next();
        else if (a == "--dump") dump_re = next();
        else if (a == "--mtp-kld") mtp_path = next();
        else if (a == "--dump-dir") dump_dir = next();
        else if (a == "-t") threads = atoi(next().c_str());
        else if (a == "-b") n_batch = atoi(next().c_str());
        else if (a == "-ub") n_ubatch = atoi(next().c_str());
        else if (a == "--dll-dir") dll_dir = next();
        else if (a == "--prefill") prefill = atoi(next().c_str());
        else if (a == "--kv") kv_cells = atoi(next().c_str());
        else if (a == "--docs") docs_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--special") special = true;
        else if (a == "--split") { std::string v = next(); for (size_t i = 0; i < v.size();) { split.push_back(atoi(v.c_str() + i)); i = v.find(',', i); if (i == std::string::npos) break; i++; } }
        else { fprintf(stderr, "refdump: unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mode == "tok") {
        if (model.empty() || docs_path.empty() || out_path.empty()) { fprintf(stderr, "usage: refdump --mode tok -m MODEL --docs F --out F [--special]\n"); return 2; }
        if (!load_dlls(dll_dir)) return 1;
        p_llama_backend_init();
        llama_model_params mp = p_llama_model_default_params();
        mp.vocab_only = true;
        llama_model* vm = p_llama_model_load_from_file(model.c_str(), mp);
        if (!vm) { fprintf(stderr, "refdump: cannot load the vocabulary of %s\n", model.c_str()); return 1; }
        const llama_vocab* voc = p_llama_model_get_vocab(vm);
        FILE *fi = fopen(docs_path.c_str(), "rb"), *fo = fopen(out_path.c_str(), "wb");
        if (!fi || !fo) { fprintf(stderr, "refdump: cannot open %s or %s\n", docs_path.c_str(), out_path.c_str()); return 1; }
        std::string text;
        std::vector<llama_token> ids;
        size_t n_docs = 0, n_ids = 0;
        for (uint32_t len; fread(&len, 4, 1, fi) == 1; n_docs++) {
            text.resize(len);
            if (len && fread(&text[0], 1, len, fi) != len) { fprintf(stderr, "refdump: truncated %s\n", docs_path.c_str()); return 1; }
            ids.resize(len + 16);
            int32_t n = p_llama_tokenize(voc, text.data(), (int32_t)len, ids.data(), (int32_t)ids.size(), false, special);
            if (n < 0) { ids.resize(-n); n = p_llama_tokenize(voc, text.data(), (int32_t)len, ids.data(), (int32_t)ids.size(), false, special); }
            if (n < 0) { fprintf(stderr, "refdump: tokenize failed on document %zu\n", n_docs); return 1; }
            fwrite(&n, 4, 1, fo);
            fwrite(ids.data(), 4, (size_t)n, fo);
            n_ids += (size_t)n;
        }
        fclose(fi); fclose(fo);
        fprintf(stderr, "refdump: %zu documents, %zu tokens\n", n_docs, n_ids);
        p_llama_model_free(vm);
        return 0;
    }
    if ((mode != "cpu" && mode != "cuda") || model.empty() || tok_path.empty() || (!dump_re.empty() && dump_dir.empty())) {
        fprintf(stderr, "usage: refdump --mode cpu|cuda -m MODEL --tokens T.i32 [--ctx N] [--first F] [--kld F] [--argmax F] "
                        "[--dump REGEX --dump-dir DIR] [-t N] [-b N] [-ub N]\n");
        return 2;
    }
    if (mode == "cpu") {
        char v[16] = {};
        if (!GetEnvironmentVariableA("CUDA_VISIBLE_DEVICES", v, sizeof v) || strcmp(v, "-1") != 0) {
            fprintf(stderr, "refdump: cpu mode needs CUDA_VISIBLE_DEVICES=-1 (no CUDA device may be visible)\n");
            return 2;
        }
        SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);  // the live service shares this CPU
    }
    std::vector<int32_t> tokens;
    {
        FILE* f = fopen(tok_path.c_str(), "rb");
        if (!f) { fprintf(stderr, "refdump: cannot read %s\n", tok_path.c_str()); return 1; }
        for (int32_t t; fread(&t, 4, 1, f) == 1;) tokens.push_back(t);
        fclose(f);
    }
    if (n_ctx <= 0) n_ctx = (int)tokens.size();
    if (first < 0) first = n_ctx / 2;
    const int n_chunk = (int)tokens.size() / n_ctx;
    if (n_chunk < 1 || first >= n_ctx - 1) { fprintf(stderr, "refdump: %zu tokens, ctx %d, first %d: nothing to score\n", tokens.size(), n_ctx, first); return 1; }
    n_batch = std::min(n_batch, n_ctx);
    n_ubatch = std::min(n_ubatch, n_batch);
    Dump dump;
    if (!dump_re.empty()) {
        if (n_chunk != 1) { fprintf(stderr, "refdump: --dump needs one chunk\n"); return 2; }
        n_batch = n_ubatch;  // one ubatch per decode call, so "#n" counts repeats inside one ubatch only
        dump.re = std::regex(dump_re);
        dump.dir = dump_dir;
        CreateDirectoryA(dump_dir.c_str(), nullptr);
    }

    if (!load_dlls(dll_dir)) return 1;
    p_llama_backend_init();
    p_ggml_backend_load_all_from_path(dll_dir.c_str());
    ggml_backend_dev_t cpu = p_ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) { fprintf(stderr, "refdump: no CPU backend\n"); return 1; }

    llama_model_params mp = p_llama_model_default_params();
    llama_context_params cp = p_llama_context_default_params();
    ggml_backend_dev_t cpu_only[2] = {cpu, nullptr};
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> ot;
    if (mode == "cpu") {
        mp.devices = cpu_only;
        mp.n_gpu_layers = 0;
        mp.no_host = true;
        cp.op_offload = false;
    } else {
        // -ngl 99 -ncmoe 40 -ot per_layer_token_embd=CPU -lm none --moe-cache-mib 4400 --moe-cache-cpu-share 0 -fa on
        mp.n_gpu_layers = 99;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        patterns.push_back("per_layer_token_embd");
        for (int il = 0; il < 40; il++) patterns.push_back("blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate|gate_up)_(ch|)exps");
        for (const auto& p : patterns) ot.push_back({p.c_str(), p_ggml_backend_dev_buffer_type(cpu)});
        ot.push_back({nullptr, nullptr});
        mp.tensor_buft_overrides = ot.data();
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.moe_cache_size = 4400ull << 20;
        cp.moe_cache_cpu_share = 0.0f;
    }
    cp.n_ctx = (uint32_t)std::max(n_ctx, kv_cells);  // --kv: allocate as many cells as the server's -c
    cp.n_batch = (uint32_t)n_batch;
    cp.n_ubatch = (uint32_t)n_ubatch;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    if (!dump_re.empty()) { cp.cb_eval = eval_cb; cp.cb_eval_user_data = &dump; }

    mp.load_mtp = !mtp_path.empty();
    llama_model* model_p = p_llama_model_load_from_file(model.c_str(), mp);
    if (!model_p) { fprintf(stderr, "refdump: model load failed\n"); return 1; }
    llama_context* ctx = p_llama_init_from_model(model_p, cp);
    if (!ctx) { fprintf(stderr, "refdump: context init failed\n"); return 1; }
    const int n_vocab = p_llama_vocab_n_tokens(p_llama_model_get_vocab(model_p));
    const int nv = 2 * ((n_vocab + 1) / 2) + 4;

    // --mtp-kld: MTP-context logits as common/speculative.cpp's draft-mtp catch-up makes them: token k paired with the
    // trunk's h_nextn row of token k - 1 (zero at a chunk's first token), one MTP decode per trunk decode. Row i of the
    // file is position first + i, as in the trunk file.
    llama_context* mctx = nullptr;
    FILE* mkld = nullptr;
    const int n_embd_out = p_llama_model_n_embd_out(model_p);
    std::vector<float> pending_h, mlogits;
    if (!mtp_path.empty()) {
        if (first != n_ctx / 2) { fprintf(stderr, "refdump: --mtp-kld needs first == ctx/2\n"); return 2; }
        llama_context_params mcp = cp;
        mcp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        mcp.cb_eval = nullptr;
        mctx = p_llama_init_from_model(model_p, mcp);
        if (!mctx) { fprintf(stderr, "refdump: MTP context init failed\n"); return 1; }
        p_llama_set_embeddings_nextn(ctx, true, false);
        mkld = fopen(mtp_path.c_str(), "wb");
        fwrite("_logits_", 1, 8, mkld);
        int32_t c = n_ctx;
        fwrite(&c, 4, 1, mkld);
        fwrite(&n_vocab, 4, 1, mkld);
        fwrite(&n_chunk, 4, 1, mkld);
        fwrite(tokens.data(), 4, (size_t)n_chunk * n_ctx, mkld);
    }
    llama_batch_ext* mbatch = mctx ? p_llama_batch_ext_init(mctx) : nullptr;

    FILE* kld = nullptr;
    if (!kld_path.empty()) {
        if (first != n_ctx / 2) { fprintf(stderr, "refdump: --kld needs first == ctx/2 (llama-perplexity format)\n"); return 2; }
        kld = fopen(kld_path.c_str(), "wb");
        fwrite("_logits_", 1, 8, kld);
        int32_t c = n_ctx;
        fwrite(&c, 4, 1, kld);
        fwrite(&n_vocab, 4, 1, kld);
        fwrite(&n_chunk, 4, 1, kld);
        fwrite(tokens.data(), 4, (size_t)n_chunk * n_ctx, kld);
    }
    FILE* am = argmax_path.empty() ? nullptr : fopen(argmax_path.c_str(), "wb");
    FILE* lg = logits_path.empty() ? nullptr : fopen(logits_path.c_str(), "wb");  // f32 [scored, n_vocab]
    llama_batch_ext* batch = p_llama_batch_ext_init(ctx);
    std::vector<float> logits;
    std::vector<uint16_t> packed(nv);
    int n_match = 0, n_scored = 0;
    const DWORD t0 = GetTickCount();
    for (int c = 0; c < n_chunk; c++) {
        const int start = c * n_ctx;
        p_llama_memory_clear(p_llama_get_memory(ctx), true);
        logits.clear();
        if (mctx) {
            p_llama_memory_clear(p_llama_get_memory(mctx), true);
            pending_h.assign((size_t)n_embd_out, 0.f);
            mlogits.clear();
        }
        size_t si = 0;
        for (int b0 = 0; b0 < n_ctx;) {
            int bs = std::min(n_batch, n_ctx - b0);
            if (!split.empty()) bs = std::min(si < split.size() ? split[si++] : 1, n_ctx - b0);
            if (prefill > 0 && b0 >= prefill) bs = 1;
            else if (prefill > 0) {
                int end = std::min(prefill, b0 + 2048);  // the server's -b and -ub defaults, not ours
                for (int off : {4 + 512, 4})
                    if (prefill - off > b0 && prefill - off < end) end = prefill - off;
                bs = end - b0;
            }
            int n_out = 0;
            p_llama_batch_ext_clear(batch);
            for (int k = 0; k < bs; k++) {
                const llama_pos pos = b0 + k;
                int32_t idx = p_llama_batch_ext_add_token(batch, 0, tokens[start + pos]);
                if (idx < 0 || !p_llama_batch_ext_set_pos(batch, idx, &pos)) { fprintf(stderr, "refdump: batch add failed (%d)\n", idx); return 1; }
                const bool out = pos >= first;
                p_llama_batch_ext_set_output_logits(batch, idx, out);
                n_out += out;
            }
            dump.seen.clear();
            if (int r = p_llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) { fprintf(stderr, "refdump: decode failed (%d)\n", r); return 1; }
            if (n_out) {
                const float* l = p_llama_get_logits(ctx);
                logits.insert(logits.end(), l, l + (size_t)n_out * n_vocab);
            }
            if (mctx) {
                const std::vector<float> h(p_llama_get_embeddings_nextn(ctx), p_llama_get_embeddings_nextn(ctx) + (size_t)bs * n_embd_out);
                p_llama_batch_ext_clear(mbatch);
                for (int k = 0; k < bs; k++) {
                    const llama_pos pos = b0 + k;
                    const int32_t idx = p_llama_batch_ext_add_token(mbatch, 0, tokens[start + pos]);
                    const float* hr = k == 0 ? pending_h.data() : h.data() + (size_t)(k - 1) * n_embd_out;
                    if (idx < 0 || !p_llama_batch_ext_set_pos(mbatch, idx, &pos) ||
                        !p_llama_batch_ext_set_embd_state(mbatch, idx, {hr, 1, (size_t)n_embd_out})) {
                        fprintf(stderr, "refdump: MTP batch add failed\n");
                        return 1;
                    }
                    p_llama_batch_ext_set_output_logits(mbatch, idx, pos >= first);
                }
                if (int r = p_llama_process(mctx, LLAMA_PROCESS_TYPE_DECODE, mbatch)) { fprintf(stderr, "refdump: MTP decode failed (%d)\n", r); return 1; }
                if (n_out) {
                    const float* l = p_llama_get_logits(mctx);
                    mlogits.insert(mlogits.end(), l, l + (size_t)n_out * n_vocab);
                }
                pending_h.assign(h.end() - n_embd_out, h.end());
            }
            b0 += bs;
        }
        p_llama_synchronize(ctx);
        for (int i = 0; i + first < n_ctx - 1; i++) {
            const float* row = logits.data() + (size_t)i * n_vocab;
            int32_t best = 0;
            for (int v = 1; v < n_vocab; v++)
                if (row[v] > row[best]) best = v;
            if (am) fwrite(&best, 4, 1, am);
            if (lg) fwrite(row, 4, n_vocab, lg);
            const int32_t want = tokens[start + first + i + 1];
            n_match += best == want;
            if (best != want)
                fprintf(stderr, "refdump: position %d: argmax %d, next token %d, logit gap %.4f\n", first + i, best, want, row[best] - row[want]);
            n_scored++;
            if (kld) {
                pack_log_probs(n_vocab, row, packed.data());
                fwrite(packed.data(), 2, nv, kld);
            }
            if (mkld) {
                pack_log_probs(n_vocab, mlogits.data() + (size_t)i * n_vocab, packed.data());
                fwrite(packed.data(), 2, nv, mkld);
            }
        }
        fprintf(stderr, "refdump: chunk %d/%d done, %.1f s\n", c + 1, n_chunk, (GetTickCount() - t0) / 1000.0);
    }
    if (!dump_re.empty()) write_dumps(dump);
    if (kld) fclose(kld);
    if (mkld) fclose(mkld);
    if (am) fclose(am);
    if (lg) fclose(lg);
    fprintf(stderr, "refdump: mode %s, %d chunks of %d, scored %d positions, argmax == next token at %d (%.2f%%), %d tensors dumped, %.1f s\n",
            mode.c_str(), n_chunk, n_ctx, n_scored, n_match, 100.0 * n_match / n_scored, dump.n_written, (GetTickCount() - t0) / 1000.0);
    p_llama_batch_ext_free(batch);
    p_llama_free(ctx);
    p_llama_model_free(model_p);
    return 0;
}
