// Tokenizer (PLAN.md 3.9): exactly llama.cpp b13171's token ids for this model. gpt2 byte-level BPE, pre-tokenizer
// "qwen4" (the QWEN35 split plus ignore_merges), no BOS, clean_spaces off. Vocab, merges and token types come from the
// GGUF. Checked against llama.cpp's own ids by `q4e_test tok`.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct Gguf;

struct Tokenizer {
    enum : uint8_t { UNDEFINED = 0, NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE };  // GGUF token types
    std::vector<std::string> text;  // the vocab as stored (byte-level encoded)
    std::vector<uint8_t> type;

    bool load(const Gguf& g, std::string& err);
    // llama_tokenize with add_special off. CONTROL (and UNKNOWN) tokens are split out of the text only with
    // parse_special; USER_DEFINED tokens always are.
    std::vector<int32_t> tokenize(const std::string& s, bool parse_special) const;
    // llama_token_to_piece: the token's bytes. CONTROL and UNKNOWN tokens are '' unless special; UNUSED ones are ''.
    const std::string& piece(int32_t id, bool special) const;
    std::string detokenize(const std::vector<int32_t>& ids, bool special) const;

  private:
    std::vector<std::string> piece_;                   // what each token renders as with special on
    std::unordered_map<std::string, int32_t> raw_id_;  // raw bytes -> id, for every token that is byte-level text
    std::unordered_map<uint64_t, uint64_t> merge_;     // left id << 32 | right id  ->  rank << 32 | merged id
    std::vector<int32_t> special_;                     // the split-out candidates, longest text first
    int32_t byte_id_[256] = {};
    void encode_text(const char* p, size_t n, std::vector<int32_t>& out) const;
    void bpe(const std::string& w, std::vector<int32_t>& out) const;
};

// llama-server's validate_utf8 (server-common.cpp 1126): the length of s without a UTF-8 sequence cut off at its end.
size_t utf8_complete_len(const std::string& s);

// Streamed output: push() returns the bytes that can be sent now and holds back an incomplete UTF-8 tail.
struct Utf8Stream {
    std::string held;
    std::string push(const std::string& piece) {
        held += piece;
        size_t n = utf8_complete_len(held);
        std::string out = held.substr(0, n);
        held.erase(0, n);
        return out;
    }
};
