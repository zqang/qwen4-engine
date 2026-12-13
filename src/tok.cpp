#include "tok.h"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <queue>
#include <string_view>

#include "gguf.h"
#include "unicode_tables.inc"

namespace {
enum : uint8_t { F_N = 1, F_L = 2, F_M = 4, F_WS = 8 };  // kCpFlags bits; 16 = defined, 0 = past the end

uint8_t cpt_flags(uint32_t c) {
    return kCpFlags[std::upper_bound(std::begin(kCpStart), std::end(kCpStart), c) - std::begin(kCpStart) - 1];
}

uint32_t cpt_lower(uint32_t c) {  // unicode_tolower, enough to compare the result with ASCII letters
    for (const auto& e : kLower)
        if (e[0] == c) return e[1];
    return c;
}

// unicode_cpt_from_utf8 as unicode_cpts_from_utf8 calls it (unicode.cpp 31-80, 1549-1563): a byte that does not start
// a valid sequence becomes U+FFFD and decoding resumes at the next byte. Surrogates are accepted.
uint32_t next_cpt(const unsigned char* s, size_t n, size_t& i) {
    const uint32_t c = s[i];
    auto cont = [&](size_t k) { return i + k < n && (s[i + k] & 0xC0) == 0x80; };
    if (c < 0x80) { i += 1; return c; }
    if ((c & 0xE0) == 0xC0 && cont(1)) {
        uint32_t r = (c & 0x1F) << 6 | (s[i + 1] & 0x3F);
        if (r >= 0x80) { i += 2; return r; }
    } else if ((c & 0xF0) == 0xE0 && cont(1) && cont(2)) {
        uint32_t r = (c & 0x0F) << 12 | (s[i + 1] & 0x3F) << 6 | (s[i + 2] & 0x3F);
        if (r >= 0x800) { i += 3; return r; }
    } else if ((c & 0xF8) == 0xF0 && cont(1) && cont(2) && cont(3)) {
        uint32_t r = (c & 0x07) << 18 | (s[i + 1] & 0x3F) << 12 | (s[i + 2] & 0x3F) << 6 | (s[i + 3] & 0x3F);
        if (r >= 0x10000 && r <= 0x10FFFF) { i += 4; return r; }
    }
    i += 1;
    return 0xFFFD;
}

void put_utf8(uint32_t c, std::string& o) {
    if (c < 0x80) { o += (char)c; return; }
    if (c < 0x800) { o += (char)(0xC0 | c >> 6); }
    else {
        if (c < 0x10000) o += (char)(0xE0 | c >> 12);
        else { o += (char)(0xF0 | c >> 18); o += (char)(0x80 | (c >> 12 & 0x3F)); }
        o += (char)(0x80 | (c >> 6 & 0x3F));
    }
    o += (char)(0x80 | (c & 0x3F));
}

// GPT-2 bytes_to_unicode (unicode.cpp 155-174): the code point that stands for each byte in vocab strings.
struct ByteMap {
    int16_t byte_of[324];
    ByteMap() {
        std::fill(std::begin(byte_of), std::end(byte_of), (int16_t)-1);
        for (int b = 0, n = 0; b < 256; b++)
            byte_of[(b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE ? b : 256 + n++] = (int16_t)b;
    }
};
const ByteMap kBytes;

// llama_decode_text (llama-vocab.cpp 3797): byte-level text to raw bytes. A code point that is not a byte stand-in
// becomes "[UNK_BYTE_0x<its UTF-8 in hex><the whole text>]", and the result is false.
bool decode_text(const std::string& t, std::string& out) {
    bool ok = true;
    for (size_t i = 0; i < t.size();) {
        uint32_t c = next_cpt((const unsigned char*)t.data(), t.size(), i);
        if (c < 324 && kBytes.byte_of[c] >= 0) { out += (char)kBytes.byte_of[c]; continue; }
        ok = false;
        std::string u;
        put_utf8(c, u);
        out += "[UNK_BYTE_0x";
        char hex[3];
        for (unsigned char b : u) { snprintf(hex, sizeof hex, "%02x", b); out += hex; }
        out += t + "]";
    }
    return ok;
}
}  // namespace

bool Tokenizer::load(const Gguf& g, std::string& err) {
    const GgufValue *tv = g.val("tokenizer.ggml.tokens"), *yv = g.val("tokenizer.ggml.token_type"),
                    *mv = g.val("tokenizer.ggml.merges");
    if (g.str("tokenizer.ggml.model") != "gpt2" || g.str("tokenizer.ggml.pre") != "qwen4" ||
        g.i64("tokenizer.ggml.add_bos_token", 0) || g.i64("tokenizer.ggml.add_eos_token", 0)) {
        err = "tokenizer: q4e implements only the gpt2 'qwen4' tokenizer without BOS or EOS";
        return false;
    }
    if (!tv || tv->type != V_ARR || tv->arr_type != V_STR || tv->arr_n == 0 || tv->arr_n > INT32_MAX || !yv ||
        yv->type != V_ARR || yv->arr_type != V_I32 || yv->arr_n < tv->arr_n || !mv || mv->type != V_ARR || mv->arr_type != V_STR) {
        err = "tokenizer: tokenizer.ggml.tokens, .token_type or .merges is missing or malformed";
        return false;
    }
    // ponytail: llama.cpp also adds CONTROL to a fixed list of control-looking texts (llama-vocab.cpp 3080-3330:
    // <|im_end|>, <|endoftext|>, <|fim_*|>, <|repo_name|>, <|file_sep|>); they are all CONTROL in this GGUF already.
    const size_t n = (size_t)tv->arr_n;
    text = tv->arr_s;
    type.assign(n, UNDEFINED);
    piece_.assign(n, std::string());
    raw_id_.reserve(n);
    for (size_t i = 0; i < n; i++) {
        if (text[i].empty()) text[i] = "[EMPTY_" + std::to_string(i) + "]";  // llama-vocab.cpp 2873
        int64_t t = yv->arr_i(i);
        type[i] = t >= NORMAL && t <= BYTE ? (uint8_t)t : UNDEFINED;
        if (type[i] == BYTE) { err = "tokenizer: BYTE tokens are not supported"; return false; }
        std::string raw;
        bool bytes = decode_text(text[i], raw);
        if (bytes) raw_id_[raw] = (int32_t)i;  // token_to_id[word] = i: the last one wins
        if (type[i] == NORMAL) piece_[i] = raw;
        if (type[i] == CONTROL || type[i] == UNKNOWN || type[i] == USER_DEFINED) {
            piece_[i] = text[i];
            special_.push_back((int32_t)i);
        }
    }
    // llama.cpp std::sort's these by length only. Ties cannot matter here: no CONTROL text has a '<' after its first
    // byte, so two different ones of the same length never overlap in a string.
    std::stable_sort(special_.begin(), special_.end(), [&](int32_t a, int32_t b) { return text[a].size() > text[b].size(); });
    for (int b = 0; b < 256; b++) {
        auto it = raw_id_.find(std::string(1, (char)b));
        if (it == raw_id_.end()) { err = "tokenizer: no token for byte " + std::to_string(b); return false; }
        byte_id_[b] = it->second;
    }
    // ponytail: BPE runs on token ids, so every merge must join two vocab tokens into a vocab token (true for all
    // 247,587 here). llama.cpp would carry such a string and fall back to byte tokens; load refuses it instead.
    merge_.reserve((size_t)mv->arr_n);
    for (size_t k = 0; k < mv->arr_n; k++) {
        const std::string& m = mv->arr_s[k];
        size_t sep = m.empty() ? std::string::npos : m.find(' ', 1);  // load_bpe_ranks: the first space after byte 0
        std::string l, r;
        bool ok = sep != std::string::npos && decode_text(m.substr(0, sep), l) && decode_text(m.substr(sep + 1), r);
        auto il = raw_id_.find(l), ir = raw_id_.find(r), im = raw_id_.find(l + r);
        if (!ok || il == raw_id_.end() || ir == raw_id_.end() || im == raw_id_.end()) {
            err = "tokenizer: merge " + std::to_string(k) + " '" + m + "' does not join two tokens into a token";
            return false;
        }
        merge_.emplace((uint64_t)il->second << 32 | (uint32_t)ir->second, (uint64_t)k << 32 | (uint32_t)im->second);  // first rank wins
    }
    return true;
}

std::vector<int32_t> Tokenizer::tokenize(const std::string& s, bool parse_special) const {
    struct Frag { size_t off, len; int32_t id; };  // id -1: raw text
    std::vector<int32_t> out;
    if (s.empty()) return out;
    std::vector<Frag> frags{{0, s.size(), -1}}, next;
    // tokenizer_st_partition (llama-vocab.cpp 3656): each special token in turn, longest first, cuts every raw fragment
    // at its leftmost non-overlapping occurrences. No token of this vocab has LSTRIP or RSTRIP.
    for (int32_t id : special_) {
        if (!parse_special && type[id] != USER_DEFINED) continue;
        const std::string& t = text[id];
        next.clear();
        for (const Frag& f : frags) {
            if (f.id >= 0) { next.push_back(f); continue; }
            const std::string_view v(s.data(), f.off + f.len);
            size_t pos = f.off, m;
            while ((m = v.find(t, pos)) != std::string_view::npos) {
                if (m > pos) next.push_back({pos, m - pos, -1});
                next.push_back({m, t.size(), id});
                pos = m + t.size();
            }
            if (pos < f.off + f.len) next.push_back({pos, f.off + f.len - pos, -1});
        }
        frags.swap(next);
    }
    for (const Frag& f : frags) {
        if (f.id >= 0) out.push_back(f.id);
        else encode_text(s.data() + f.off, f.len, out);
    }
    return out;
}

void Tokenizer::encode_text(const char* p, size_t n, std::vector<int32_t>& out) const {
    std::vector<uint32_t> cp;
    cp.reserve(n);
    for (size_t i = 0; i < n;) cp.push_back(next_cpt((const unsigned char*)p, n, i));
    const size_t len = cp.size();
    const uint32_t kEnd = 0xFFFFFFFF;
    auto c_at = [&](size_t i) { return i < len ? cp[i] : kEnd; };
    auto f_at = [&](size_t i) -> uint8_t { return i < len ? cpt_flags(cp[i]) : 0; };
    std::string w;
    size_t prev = 0;
    auto emit = [&](size_t end) {  // the pre-token cp[prev, end), re-encoded as llama.cpp does (U+FFFD stays)
        if (end <= prev) return;
        w.clear();
        for (size_t i = prev; i < end; i++) put_utf8(cp[i], w);
        prev = end;
        auto it = raw_id_.find(w);
        if (it != raw_id_.end()) out.push_back(it->second);  // ignore_merges: a whole vocab entry is one token
        else bpe(w, out);
    };
    // unicode_regex_split_custom_qwen35 (unicode.cpp 766-890), line for line:
    // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|
    //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    for (size_t pos = 0; pos < len;) {
        const uint32_t c = cp[pos];
        const uint8_t f = f_at(pos);
        if (c == '\'' && pos + 1 < len) {
            uint32_t c1 = cpt_lower(cp[pos + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { emit(pos += 2); continue; }
            if (pos + 2 < len) {
                uint32_t c2 = cpt_lower(cp[pos + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) { emit(pos += 3); continue; }
            }
        }
        if (!(c == '\r' || c == '\n' || (f & F_N)) && ((f | f_at(pos + 1)) & (F_L | F_M))) {
            pos++;
            while (f_at(pos) & (F_L | F_M)) pos++;
            emit(pos);
            continue;
        }
        if (f & F_N) { emit(++pos); continue; }
        uint8_t f2 = c == ' ' ? f_at(pos + 1) : f;
        if (!(f2 & (F_WS | F_L | F_M | F_N)) && f) {
            pos += c == ' ';
            while (!(f2 & (F_WS | F_L | F_M | F_N)) && f2) f2 = f_at(++pos);
            for (uint32_t c2 = c_at(pos); c2 == '\r' || c2 == '\n';) c2 = c_at(++pos);
            emit(pos);
            continue;
        }
        size_t nws = 0, last_rn = 0;
        for (; f_at(pos + nws) & F_WS; nws++)
            if (cp[pos + nws] == '\r' || cp[pos + nws] == '\n') last_rn = pos + nws + 1;
        if (last_rn) { emit(pos = last_rn); continue; }                              // \s*[\r\n]+
        if (nws > 1 && c_at(pos + nws) != kEnd) { emit(pos += nws - 1); continue; }  // \s+(?!\S)
        if (nws) { emit(pos += nws); continue; }                                     // \s+
        emit(++pos);
    }
}

void Tokenizer::bpe(const std::string& w, std::vector<int32_t>& out) const {
    // llm_tokenizer_bpe_session::tokenize (llama-vocab.cpp 736-805): one symbol per byte, then merge the adjacent pair
    // with the lowest rank, the leftmost on a tie. A queued pair is stale once either side has changed size.
    if (w.size() == 1) { out.push_back(byte_id_[(uint8_t)w[0]]); return; }
    struct Sym { int32_t id; int prev, next, n; };
    struct Pair { uint32_t rank; int left, right, size; int32_t id; };
    auto worse = [](const Pair& a, const Pair& b) { return a.rank > b.rank || (a.rank == b.rank && a.left > b.left); };
    std::vector<Sym> sym(w.size());
    for (size_t i = 0; i < w.size(); i++) sym[i] = {byte_id_[(uint8_t)w[i]], (int)i - 1, i + 1 == w.size() ? -1 : (int)i + 1, 1};
    std::priority_queue<Pair, std::vector<Pair>, decltype(worse)> q(worse);
    auto add = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        auto it = merge_.find((uint64_t)sym[l].id << 32 | (uint32_t)sym[r].id);
        if (it != merge_.end()) q.push({(uint32_t)(it->second >> 32), l, r, sym[l].n + sym[r].n, (int32_t)(uint32_t)it->second});
    };
    for (int i = 1; i < (int)sym.size(); i++) add(i - 1, i);
    while (!q.empty()) {
        const Pair p = q.top();
        q.pop();
        Sym &l = sym[p.left], &r = sym[p.right];
        if (!l.n || !r.n || l.n + r.n != p.size) continue;
        l.id = p.id;
        l.n += r.n;
        r.n = 0;
        l.next = r.next;
        if (r.next >= 0) sym[r.next].prev = p.left;
        add(l.prev, p.left);
        add(p.left, l.next);
    }
    for (const Sym& s : sym)
        if (s.n) out.push_back(s.id);
}

const std::string& Tokenizer::piece(int32_t id, bool special) const {
    static const std::string none;
    if (id < 0 || (size_t)id >= piece_.size() || (!special && (type[id] == CONTROL || type[id] == UNKNOWN))) return none;
    return piece_[id];
}

std::string Tokenizer::detokenize(const std::vector<int32_t>& ids, bool special) const {
    std::string s;  // clean_spaces is off and there is no BOS, so llama_detokenize only joins the pieces
    for (int32_t id : ids) s += piece(id, special);
    return s;
}

size_t utf8_complete_len(const std::string& s) {
    const size_t len = s.size();
    for (size_t i = 1; i <= 4 && i <= len; ++i) {
        const unsigned char c = s[len - i];
        if (((c & 0xE0) == 0xC0 && i < 2) || ((c & 0xF0) == 0xE0 && i < 3) || ((c & 0xF8) == 0xF0 && i < 4)) return len - i;
    }
    return len;
}
