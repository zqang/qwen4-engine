// Read-only GGUF v3 reader over Win32 file mappings: every shard of a split model (NAME-0000N-of-0000M.gguf) as one
// tensor table. The file is a trust boundary: every length and offset is bounds-checked before use.
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct TypeInfo { int type; const char* name; int block, bytes; };
const TypeInfo* qtype_info(int type);  // null for a type q4e does not decode

enum GgufValType : uint32_t { V_U8 = 0, V_I8, V_U16, V_I16, V_U32, V_I32, V_F32, V_BOOL, V_STR, V_ARR, V_U64, V_I64, V_F64 };

struct GgufValue {
    uint32_t type = 0;
    uint64_t u = 0;      // unsigned and bool scalars
    int64_t i = 0;       // signed scalars (also set for unsigned ones that fit)
    double f = 0;        // float scalars
    std::string s;
    uint32_t arr_type = 0;
    uint64_t arr_n = 0;
    const uint8_t* arr = nullptr;     // scalar array elements, in the mapping
    std::vector<std::string> arr_s;   // string array elements
    int64_t arr_i(uint64_t k) const;  // element k of an integer or bool array
};

struct GgufTensor {
    std::string name;
    int type = 0, nd = 0;
    int64_t ne[4] = {1, 1, 1, 1};  // ggml order: ne[0] is the row length
    const uint8_t* data = nullptr;
    uint64_t nbytes = 0, row_bytes = 0;
    int shard = 0;
    int64_t rows() const { return ne[1] * ne[2] * ne[3]; }
};

struct Gguf {
    std::vector<std::string> paths;
    std::unordered_map<std::string, GgufValue> kv;  // the first shard's keys
    std::vector<GgufTensor> tensors;
    std::unordered_map<std::string, size_t> by_name;
    uint64_t mapped_bytes = 0;

    bool open(const std::string& first_shard, std::string& err);
    ~Gguf();
    const GgufTensor* get(const std::string& name) const;
    const GgufValue* val(const std::string& key) const;
    int64_t i64(const std::string& key, int64_t def) const;
    std::string str(const std::string& key) const;

  private:
    struct Map { void *file = nullptr, *mapping = nullptr; const uint8_t* base = nullptr; uint64_t size = 0; };
    std::vector<Map> maps_;
    bool parse(int shard, const Map& m, std::string& err);
};

std::string sha256_hex(const void* data, size_t n);  // Windows CNG
