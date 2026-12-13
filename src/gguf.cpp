#include "gguf.h"

#include <windows.h>
#include <bcrypt.h>

#include <cstring>
#include <regex>

static const TypeInfo kTypes[] = {
    {0, "F32", 1, 4},       {1, "F16", 1, 2},      {8, "Q8_0", 32, 34},     {12, "Q4_K", 256, 144},
    {13, "Q5_K", 256, 176}, {14, "Q6_K", 256, 210}, {20, "IQ4_NL", 32, 18}, {23, "IQ4_XS", 256, 136},
    {30, "BF16", 1, 2},
};

const TypeInfo* qtype_info(int type) {
    for (const auto& t : kTypes)
        if (t.type == type) return &t;
    return nullptr;
}

int64_t GgufValue::arr_i(uint64_t k) const {
    if (k >= arr_n || !arr) return 0;
    const uint8_t* p = arr;
    switch (arr_type) {
    case V_U8: case V_BOOL: return p[k];
    case V_I8: return (int8_t)p[k];
    case V_U16: { uint16_t v; memcpy(&v, p + 2 * k, 2); return v; }
    case V_I16: { int16_t v; memcpy(&v, p + 2 * k, 2); return v; }
    case V_U32: { uint32_t v; memcpy(&v, p + 4 * k, 4); return v; }
    case V_I32: { int32_t v; memcpy(&v, p + 4 * k, 4); return v; }
    case V_U64: case V_I64: { int64_t v; memcpy(&v, p + 8 * k, 8); return v; }
    }
    return 0;
}

namespace {
struct Cur {
    const uint8_t* p;
    uint64_t n, pos = 0;
    bool bad = false;
    bool need(uint64_t k) {
        if (bad || k > n - pos) bad = true;
        return !bad;
    }
    template <class T> T get() {
        T v{};
        if (need(sizeof(T))) { memcpy(&v, p + pos, sizeof(T)); pos += sizeof(T); }
        return v;
    }
    std::string str() {
        uint64_t len = get<uint64_t>();
        if (!need(len)) return {};
        std::string s((const char*)p + pos, (size_t)len);
        pos += len;
        return s;
    }
};

int scalar_size(uint32_t t) {
    switch (t) {
    case V_U8: case V_I8: case V_BOOL: return 1;
    case V_U16: case V_I16: return 2;
    case V_U32: case V_I32: case V_F32: return 4;
    case V_U64: case V_I64: case V_F64: return 8;
    }
    return 0;
}

bool read_value(Cur& c, uint32_t t, GgufValue& v) {
    v.type = t;
    switch (t) {
    case V_U8: v.u = c.get<uint8_t>(); v.i = (int64_t)v.u; break;
    case V_I8: v.i = c.get<int8_t>(); break;
    case V_U16: v.u = c.get<uint16_t>(); v.i = (int64_t)v.u; break;
    case V_I16: v.i = c.get<int16_t>(); break;
    case V_U32: v.u = c.get<uint32_t>(); v.i = (int64_t)v.u; break;
    case V_I32: v.i = c.get<int32_t>(); break;
    case V_F32: v.f = c.get<float>(); break;
    case V_BOOL: v.u = c.get<uint8_t>(); v.i = (int64_t)v.u; break;
    case V_STR: v.s = c.str(); break;
    case V_U64: v.u = c.get<uint64_t>(); v.i = (int64_t)v.u; break;
    case V_I64: v.i = c.get<int64_t>(); break;
    case V_F64: v.f = c.get<double>(); break;
    case V_ARR: {
        v.arr_type = c.get<uint32_t>();
        v.arr_n = c.get<uint64_t>();
        if (v.arr_type == V_STR) {
            if (v.arr_n > c.n / 8) return false;  // each element needs at least its 8-byte length
            v.arr_s.reserve((size_t)v.arr_n);
            for (uint64_t k = 0; k < v.arr_n && !c.bad; k++) v.arr_s.push_back(c.str());
        } else {
            int sz = scalar_size(v.arr_type);
            if (!sz || v.arr_n > c.n / sz || !c.need(v.arr_n * sz)) return false;
            v.arr = c.p + c.pos;
            c.pos += v.arr_n * sz;
        }
        break;
    }
    default: return false;
    }
    return !c.bad;
}

std::wstring widen(const std::string& s) {
    int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w(n > 0 ? n - 1 : 0, L'\0');
    if (n > 1) MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, &w[0], n);
    return w;
}
}  // namespace

bool Gguf::parse(int shard, const Map& m, std::string& err) {
    Cur c{m.base, m.size};
    const std::string& path = paths[shard];
    if (c.get<uint32_t>() != 0x46554747u) { err = path + ": not a GGUF file"; return false; }
    if (c.get<uint32_t>() != 3) { err = path + ": only GGUF v3 is supported"; return false; }
    uint64_t n_t = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    if (c.bad || n_t > 100000 || n_kv > 100000) { err = path + ": bad header counts"; return false; }
    std::unordered_map<std::string, GgufValue> kvs;
    for (uint64_t k = 0; k < n_kv; k++) {
        std::string key = c.str();
        GgufValue v;
        if (c.bad || !read_value(c, c.get<uint32_t>(), v)) { err = path + ": bad metadata at key '" + key + "'"; return false; }
        kvs[key] = std::move(v);
    }
    auto it = kvs.find("split.no");
    if (paths.size() > 1 && (it == kvs.end() || it->second.i != shard)) { err = path + ": split.no is not " + std::to_string(shard); return false; }
    uint64_t align = 32;
    if ((it = kvs.find("general.alignment")) != kvs.end()) align = it->second.u;
    if (align == 0 || (align & (align - 1)) || align > 65536) { err = path + ": bad general.alignment"; return false; }
    struct Info { std::string name; int type, nd; int64_t ne[4]; uint64_t off; };
    std::vector<Info> infos((size_t)n_t);
    for (auto& t : infos) {
        t.name = c.str();
        t.nd = (int)c.get<uint32_t>();
        if (c.bad || t.nd < 1 || t.nd > 4) { err = path + ": bad tensor dims for '" + t.name + "'"; return false; }
        for (int d = 0; d < 4; d++) t.ne[d] = 1;
        for (int d = 0; d < t.nd; d++) t.ne[d] = (int64_t)c.get<uint64_t>();
        t.type = (int)c.get<uint32_t>();
        t.off = c.get<uint64_t>();
        if (c.bad) { err = path + ": truncated tensor table"; return false; }
    }
    uint64_t base = (c.pos + align - 1) / align * align;
    if (base > m.size) { err = path + ": tensor data starts past the end"; return false; }
    for (auto& t : infos) {
        const TypeInfo* ti = qtype_info(t.type);
        if (!ti) { err = path + ": tensor '" + t.name + "' has type " + std::to_string(t.type) + ", which q4e does not support"; return false; }
        uint64_t n = 1;
        for (int d = 0; d < 4; d++) {
            if (t.ne[d] <= 0 || (uint64_t)t.ne[d] > (1ull << 40) / n) { err = path + ": bad shape for '" + t.name + "'"; return false; }
            n *= (uint64_t)t.ne[d];
        }
        if (t.ne[0] % ti->block) { err = path + ": row of '" + t.name + "' is not a whole number of blocks"; return false; }
        GgufTensor g;
        g.name = t.name; g.type = t.type; g.nd = t.nd;
        memcpy(g.ne, t.ne, sizeof g.ne);
        g.row_bytes = (uint64_t)t.ne[0] / ti->block * ti->bytes;
        g.nbytes = g.row_bytes * (n / (uint64_t)t.ne[0]);
        if (t.off % align || t.off > m.size - base || g.nbytes > m.size - base - t.off) {
            err = path + ": data of '" + t.name + "' is outside the file"; return false;
        }
        g.data = m.base + base + t.off;
        g.shard = shard;
        if (by_name.count(g.name)) { err = path + ": duplicate tensor '" + g.name + "'"; return false; }
        by_name[g.name] = tensors.size();
        tensors.push_back(std::move(g));
    }
    if (shard == 0) kv = std::move(kvs);
    return true;
}

bool Gguf::open(const std::string& first, std::string& err) {
    std::smatch sm;
    if (std::regex_match(first, sm, std::regex(R"((.*)-(\d{5})-of-(\d{5})\.gguf)"))) {
        int count = std::stoi(sm[3].str());
        if (sm[2].str() != "00001" || count < 1 || count > 99) { err = first + ": give the first shard (-00001-of-N)"; return false; }
        char buf[32];
        for (int i = 1; i <= count; i++) {
            snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, count);
            paths.push_back(sm[1].str() + buf);
        }
    } else {
        paths.push_back(first);
    }
    for (size_t s = 0; s < paths.size(); s++) {
        Map m;
        m.file = CreateFileW(widen(paths[s]).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                             OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (m.file == INVALID_HANDLE_VALUE) { err = paths[s] + ": cannot open (error " + std::to_string(GetLastError()) + ")"; return false; }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(m.file, &sz) || sz.QuadPart < 32) { CloseHandle(m.file); err = paths[s] + ": empty or unreadable"; return false; }
        m.size = (uint64_t)sz.QuadPart;
        m.mapping = CreateFileMappingW(m.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        m.base = m.mapping ? (const uint8_t*)MapViewOfFile(m.mapping, FILE_MAP_READ, 0, 0, 0) : nullptr;
        maps_.push_back(m);
        if (!m.base) { err = paths[s] + ": cannot map (error " + std::to_string(GetLastError()) + ")"; return false; }
        mapped_bytes += m.size;
        if (!parse((int)s, m, err)) return false;
    }
    int64_t want = i64("split.tensors.count", (int64_t)tensors.size());
    if (want != (int64_t)tensors.size()) { err = "the shards hold " + std::to_string(tensors.size()) + " tensors, split.tensors.count says " + std::to_string(want); return false; }
    return true;
}

Gguf::~Gguf() {
    for (auto& m : maps_) {
        if (m.base) UnmapViewOfFile(m.base);
        if (m.mapping) CloseHandle(m.mapping);
        if (m.file && m.file != INVALID_HANDLE_VALUE) CloseHandle(m.file);
    }
}

const GgufTensor* Gguf::get(const std::string& name) const {
    auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : &tensors[it->second];
}

const GgufValue* Gguf::val(const std::string& key) const {
    auto it = kv.find(key);
    return it == kv.end() ? nullptr : &it->second;
}

int64_t Gguf::i64(const std::string& key, int64_t def) const {
    const GgufValue* v = val(key);
    return v && v->type != V_STR && v->type != V_ARR && v->type != V_F32 && v->type != V_F64 ? v->i : def;
}

std::string Gguf::str(const std::string& key) const {
    const GgufValue* v = val(key);
    return v && v->type == V_STR ? v->s : std::string();
}

std::string sha256_hex(const void* data, size_t n) {
    unsigned char h[32] = {};
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, (PUCHAR)data, (ULONG)n, h, sizeof h) != 0) return "";
    static const char* hex = "0123456789abcdef";
    std::string s;
    for (unsigned char b : h) { s += hex[b >> 4]; s += hex[b & 15]; }
    return s;
}
