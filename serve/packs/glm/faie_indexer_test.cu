// faie_indexer gate binary (host-only C++ via nvcc).
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "faie_indexer.h"

static std::vector<float> read_npy(const char* path) {
    std::ifstream f(path, std::ios::binary);
    char magic[6];
    f.read(magic, 6);
    char ver[2];
    f.read(ver, 2);
    uint16_t hlen;
    f.read((char*)&hlen, 2);
    std::string h(hlen, 0);
    f.read(h.data(), hlen);
    auto sp = h.find("'shape': (");
    auto p = h.find('(', sp);
    auto q = h.find(')', p);
    std::string dims = h.substr(p + 1, q - p - 1) + ",";
    size_t n = 1, i = 0;
    while (i < dims.size()) {
        while (i < dims.size() && !isdigit(dims[i])) i++;
        size_t v = 0;
        bool any = false;
        while (i < dims.size() && isdigit(dims[i])) {
            v = v * 10 + (dims[i++] - '0');
            any = true;
        }
        if (any) n *= v;
    }
    std::vector<float> d(n);
    f.read((char*)d.data(), n * 4);
    return d;
}

static std::vector<uint8_t> read_bin(const char* path) {
    FILE* f = fopen(path, "rb");
    fseek(f, 0, SEEK_END);
    size_t n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> d(n);
    if (fread(d.data(), 1, n, f) != n) return d;
    fclose(f);
    return d;
}

int main(int argc, char** argv) {
    // hs qr wqb.bin wk.bin knw knb gate.bin proj ape S topk sel.npy
    if (argc != 13) {
        printf("usage: %s hs qr wqb wk knw knb gate proj ape S topk sel.npy\n", argv[0]);
        return 1;
    }
    auto hs = read_npy(argv[1]);
    auto qr = read_npy(argv[2]);
    auto Bwqb = read_bin(argv[3]), Bwk = read_bin(argv[4]), Bgate = read_bin(argv[7]);
    auto knw = read_npy(argv[5]);
    auto knb = read_npy(argv[6]);
    auto proj = read_npy(argv[8]);
    auto ape = read_npy(argv[9]);
    int S = atoi(argv[10]), topk = atoi(argv[11]);
    std::vector<float> wqb(4096 * 1536), wk(128 * 4096), gate(128 * 4096);
    fg_deq(Bwqb.data(), wqb.data(), wqb.size(), 8);
    fg_deq(Bwk.data(), wk.data(), wk.size(), 8);
    fg_deq(Bgate.data(), gate.data(), gate.size(), 8);
    int KSEL = topk + IX_KPOOL - 1;
    std::vector<int32_t> sel((size_t)S * KSEL);
    fg_indexer(hs.data(), qr.data(), wqb.data(), wk.data(), knw.data(), knb.data(), gate.data(),
               proj.data(), ape.data(), S, topk, sel.data());
    // decode self-check: keys/gsc cache + 1q must match full row S-1 (sets)
    std::vector<float> q1(32 * 128), h1(4096), keys(S * 128), gsc(S * 128);
    for (int i = 0; i < 32 * 128; i++) {
        double acc = 0;
        for (int j = 0; j < 1536; j++) acc += qr[(size_t)(S - 1) * 1536 + j] * wqb[(size_t)i * 1536 + j];
        q1[i] = (float)acc;
    }
    for (int j = 0; j < 4096; j++) h1[j] = hs[(size_t)(S - 1) * 4096 + j];
    for (int sp = 0; sp < S; sp++) {
        double kw[128];
        for (int i = 0; i < 128; i++) {
            double acc = 0, acc2 = 0;
            for (int j = 0; j < 4096; j++) {
                acc += hs[(size_t)sp * 4096 + j] * wk[(size_t)i * 4096 + j];
                acc2 += hs[(size_t)sp * 4096 + j] * gate[(size_t)i * 4096 + j];
            }
            kw[i] = acc;
            gsc[(size_t)sp * 128 + i] = (float)acc2;
        }
        double mu = 0;
        for (int i = 0; i < 128; i++) mu += kw[i];
        mu /= 128;
        double va = 0;
        for (int i = 0; i < 128; i++) va += (kw[i] - mu) * (kw[i] - mu);
        va = va / 128 + 1e-6;
        for (int i = 0; i < 128; i++)
            keys[(size_t)sp * 128 + i] = (float)((kw[i] - mu) / sqrt(va) * knw[i] + knb[i]);
    }
    std::vector<int32_t> sel1(KSEL);
    fg_indexer_1q(q1.data(), h1.data(), keys.data(), gsc.data(), proj.data(), ape.data(), S, topk,
                  sel1.data());
    {
        // set-compare sel1 vs sel row S-1 (ignore -1 and order)
        bool sm[2048] = {false}, sg[2048] = {false};
        for (int i = 0; i < KSEL; i++) {
            if (sel1[i] >= 0 && sel1[i] < S) sm[sel1[i]] = true;
            int v = sel[(size_t)(S - 1) * KSEL + i];
            if (v >= 0 && v < S) sg[v] = true;
        }
        bool same = true;
        for (int i = 0; i < S; i++)
            if (sm[i] != sg[i]) same = false;
        printf("decode1q_sets_match=%d\n", same ? 1 : 0);
    }
    std::string hdr =
        "{'descr': '<i4', 'fortran_order': False, 'shape': (" + std::to_string(S) + ", " +
        std::to_string(KSEL) + "), }";
    hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
    hdr += '\n';
    std::ofstream f(argv[12], std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    f.write((char*)&hl, 2);
    f.write(hdr.data(), hdr.size());
    f.write((char*)sel.data(), sel.size() * 4);
    printf("S=%d topk=%d KSEL=%d ok\n", S, topk, KSEL);
    return 0;
}
