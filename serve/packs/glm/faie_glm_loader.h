// faie_glm v0: GGUF shard loader (mmap + tensor directory).
// Parses all 4 Q3_K_M_fixed shard headers; tensor bytes stay mapped
// (OS-paged, like llama.cpp) — QK kernels read quants in place.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>
#include <windows.h>

struct FgTensor {
    std::string name;
    int shard = -1;
    uint64_t off = 0;  // absolute file offset of tensor data
    std::vector<uint64_t> dims;  // GGUF order (reversed vs numpy)
    uint32_t dt = 0;
    uint64_t n = 0;
    uint64_t data_rel = 0;  // tensor-data offset relative to data_start
};

struct FgShard {
    HANDLE hFile = INVALID_HANDLE_VALUE, hMap = NULL;
    uint8_t* base = nullptr;
    uint64_t size = 0;
};

static uint64_t fg_u64(const uint8_t* p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}
static uint32_t fg_u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

struct FgModel {
    std::vector<FgShard> shards;
    std::unordered_map<std::string, FgTensor> tensors;

    static size_t skip_val(const uint8_t* b, size_t o, uint32_t t) {
        if (t <= 1 || t == 7) return o + 1;
        if (t == 2 || t == 3) return o + 2;
        if (t >= 4 && t <= 6) return o + 4;
        if (t >= 10 && t <= 12) return o + 8;
        if (t == 8) return o + 8 + fg_u64(b + o);
        if (t == 9) {
            uint32_t at = fg_u32(b + o);
            uint64_t n = fg_u64(b + o + 4);
            o += 12;
            for (uint64_t i = 0; i < n; i++) o = skip_val(b, o, at);
            return o;
        }
        return 0;  // bad type
    }

    bool open(const std::vector<std::string>& paths) {
        for (auto& path : paths) {
            FgShard s;
            s.hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL, NULL);
            if (s.hFile == INVALID_HANDLE_VALUE) {
                printf("open failed: %s\n", path.c_str());
                return false;
            }
            LARGE_INTEGER sz;
            GetFileSizeEx(s.hFile, &sz);
            s.size = (uint64_t)sz.QuadPart;
            s.hMap = CreateFileMappingA(s.hFile, NULL, PAGE_READONLY, 0, 0, NULL);
            s.base = (uint8_t*)MapViewOfFile(s.hMap, FILE_MAP_READ, 0, 0, 0);
            if (!s.base) {
                printf("mmap failed: %s\n", path.c_str());
                return false;
            }
            // parse header from the mapping
            const uint8_t* b = s.base;
            if (memcmp(b, "GGUF", 4) != 0) {
                printf("bad magic: %s\n", path.c_str());
                return false;
            }
            int shard_id = (int)shards.size();
            uint64_t nt = fg_u64(b + 8), nkv = fg_u64(b + 16);
            size_t o = 24;
            for (uint64_t i = 0; i < nkv; i++) {
                uint64_t ln = fg_u64(b + o);
                o += 8 + ln;
                o = skip_val(b, o + 4, fg_u32(b + o));
            }
            for (uint64_t i = 0; i < nt; i++) {
                uint64_t ln = fg_u64(b + o);
                std::string name((const char*)b + o + 8, (size_t)ln);
                o += 8 + ln;
                uint32_t nd = fg_u32(b + o);
                o += 4;
                FgTensor t;
                t.name = name;
                t.shard = shard_id;
                t.n = 1;
                for (uint32_t d = 0; d < nd; d++) {
                    uint64_t dd = fg_u64(b + o);
                    o += 8;
                    t.dims.push_back(dd);
                    t.n *= dd;
                }
                t.dt = fg_u32(b + o);
                o += 4;
                uint64_t rel = fg_u64(b + o);
                o += 8;
                size_t data_start = (o + 32 - 1) / 32 * 32;  // NOTE: fixed below
                t.off = rel;  // relative; resolved with data_start after loop
                t.data_rel = rel;
                tensors[name] = t;
            }
            size_t data_start = (o + 32 - 1) / 32 * 32;
            for (auto& kv : tensors)
                if (kv.second.shard == shard_id) kv.second.off = data_start + kv.second.data_rel;
            shards.push_back(std::move(s));
            printf("shard %d: %s tensors=%llu size=%.2f GB\n", shard_id, path.c_str(),
                   (unsigned long long)nt, s.size / 1e9);
        }
        printf("tensors total: %llu\n", (unsigned long long)tensors.size());
        return true;
    }

    const FgTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    // pointer to raw tensor bytes (quant or f32) in the mapping
    const uint8_t* bytes(const FgTensor* t) const { return shards[t->shard].base + t->off; }

    ~FgModel() {
        for (auto& s : shards) {
            if (s.base) UnmapViewOfFile(s.base);
            if (s.hMap) CloseHandle(s.hMap);
            if (s.hFile != INVALID_HANDLE_VALUE) CloseHandle(s.hFile);
        }
    }
};
