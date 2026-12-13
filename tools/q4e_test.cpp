// q4e_test: test-only runner (never shipped).
//   q4e_test dequant MODEL TENSOR ROWS.i64 OUT.f32   dequantize the listed flat rows of TENSOR to raw f32 (M0)
//   q4e_test spike MODEL [--skip-slab]               the M0 GPU calibration spike (tools/spike.cu)
//   q4e_test tok MODEL GOLDEN_DIR                    tokenizer vs llama.cpp's ids (tools/tok_goldens.py), CPU only
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "gguf.h"
#include "quant.h"
#include "tok.h"

int spike_main(int argc, char** argv);

static std::string escape(const std::string& s, size_t max) {
    std::string o;
    char buf[8];
    for (size_t i = 0; i < s.size() && i < max; i++) {
        unsigned char c = s[i];
        if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (c == '\r') o += "\\r";
        else if (c == '\\') o += "\\\\";
        else if (c >= 0x20 && c < 0x7F) o += (char)c;
        else { snprintf(buf, sizeof buf, "\\x%02x", c); o += buf; }
    }
    return s.size() > max ? o + "..." : o;
}

static std::string ids_str(const std::vector<int32_t>& v, size_t from, size_t n) {
    std::string o = from ? "... " : "";
    for (size_t i = from; i < v.size() && i < from + n; i++) o += std::to_string(v[i]) + " ";
    return from + n < v.size() ? o + "..." : o;
}

// Tokenizes every golden document with parse_special off and on, compares with llama.cpp's ids, and checks that
// detokenize(tokenize(doc)) == doc. Exit 0 only when everything is equal.
static int tok_main(const char* model, const std::string& dir) {
    Gguf g;
    Tokenizer tk;
    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    if (!g.open(model, err) || !tk.load(g, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    printf("vocab: %zu tokens, loaded in %.2f s\n", tk.text.size(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    bool all = true;
    for (const char* set : {"mixed", "sweep"}) {
        std::vector<std::string> docs;
        std::string path = dir + "/tok-" + set + ".docs.bin";
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); return 1; }
        for (uint32_t len; fread(&len, 4, 1, f) == 1;) {
            docs.emplace_back(len, '\0');
            if (len && fread(&docs.back()[0], 1, len, f) != len) { fprintf(stderr, "truncated %s\n", path.c_str()); return 1; }
        }
        fclose(f);
        for (bool special : {false, true}) {
            std::string name = std::string("tok-") + set + (special ? ".special" : "") + ".ids.bin";
            std::vector<std::vector<int32_t>> want;
            if (!(f = fopen((dir + "/" + name).c_str(), "rb"))) { fprintf(stderr, "cannot read %s\n", name.c_str()); return 1; }
            for (int32_t n; fread(&n, 4, 1, f) == 1;) {
                want.emplace_back(n < 0 ? 0 : (size_t)n);
                if (n < 0 || (n && fread(want.back().data(), 4, (size_t)n, f) != (size_t)n)) { fprintf(stderr, "bad %s\n", name.c_str()); return 1; }
            }
            fclose(f);
            if (want.size() != docs.size()) { fprintf(stderr, "%s: %zu id lists for %zu documents\n", name.c_str(), want.size(), docs.size()); return 1; }
            std::vector<std::vector<int32_t>> got(docs.size());
            size_t n_tok = 0, n_bytes = 0, n_diff = 0, n_rt = 0;
            t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < docs.size(); i++) got[i] = tk.tokenize(docs[i], special);
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            for (size_t i = 0; i < docs.size(); i++) {
                n_tok += got[i].size();
                n_bytes += docs[i].size();
                if (got[i] != want[i] && n_diff++ < 5) {
                    size_t k = 0;
                    while (k < got[i].size() && k < want[i].size() && got[i][k] == want[i][k]) k++;
                    size_t from = k > 8 ? k - 8 : 0;
                    printf("  doc %zu \"%s\"\n    first difference at id %zu\n    expected %s\n    actual   %s\n", i,
                           escape(docs[i], 160).c_str(), k, ids_str(want[i], from, 24).c_str(), ids_str(got[i], from, 24).c_str());
                }
                // round trip: detokenize, and the same pieces streamed through Utf8Stream (no chunk ends mid-character)
                std::string streamed;
                Utf8Stream st;
                bool cut = false;
                for (int32_t id : got[i]) {
                    std::string o = st.push(tk.piece(id, special));
                    cut = cut || utf8_complete_len(o) != o.size();
                    streamed += o;
                }
                if ((tk.detokenize(got[i], special) != docs[i] || streamed != docs[i] || !st.held.empty() || cut) && n_rt++ < 3)
                    printf("  round trip differs: doc %zu \"%s\"\n", i, escape(docs[i], 160).c_str());
            }
            printf("%s: %zu documents, %zu equal, %zu different; round trip (detokenize, stream) %zu equal, %zu different; %zu tokens, "
                   "%.0f tokens/s (%.1f MB/s)\n", name.c_str(), docs.size(), docs.size() - n_diff, n_diff, docs.size() - n_rt,
                   n_rt, n_tok, n_tok / sec, n_bytes / sec / 1e6);
            fflush(stdout);
            all = all && n_diff == 0 && n_rt == 0;
        }
    }
    printf("%s\n", all ? "tok: PASS" : "tok: FAIL");
    return all ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "spike") return spike_main(argc, argv);
    if (argc == 4 && std::string(argv[1]) == "tok") return tok_main(argv[2], argv[3]);
    if (argc != 6 || std::string(argv[1]) != "dequant") {
        fprintf(stderr, "usage: q4e_test dequant MODEL TENSOR ROWS.i64 OUT.f32 | spike MODEL [--skip-slab] | tok MODEL GOLDEN_DIR\n");
        return 2;
    }
    Gguf g;
    std::string err;
    if (!g.open(argv[2], err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const GgufTensor* t = g.get(argv[3]);
    if (!t) { fprintf(stderr, "no tensor %s\n", argv[3]); return 1; }
    FILE* f = fopen(argv[4], "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", argv[4]); return 1; }
    std::vector<int64_t> rows;
    for (int64_t r; fread(&r, 8, 1, f) == 1;) rows.push_back(r);
    fclose(f);
    std::vector<float> y((size_t)t->ne[0]);
    FILE* o = fopen(argv[5], "wb");
    if (!o) { fprintf(stderr, "cannot write %s\n", argv[5]); return 1; }
    for (int64_t r : rows) {
        if (r < 0 || r >= t->rows() || !dequant_row(t->type, t->data + r * t->row_bytes, y.data(), t->ne[0])) {
            fprintf(stderr, "bad row %lld or type %d\n", (long long)r, t->type);
            return 1;
        }
        fwrite(y.data(), 4, y.size(), o);
    }
    fclose(o);
    return 0;
}
