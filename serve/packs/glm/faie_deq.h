// faie_glm: CPU QK dequant (Q3/Q4/Q5/Q6/Q8_0/F16/F32), bit-exact vs ggufx.
// Standalone gate: raw.bin + N + DT -> f32 out.bin. faie_glm links this.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static float fg_half_to_float(uint16_t h) {
    // IEEE-754 exact (incl. subnormals/NaN); proven by the bit-exact gate.
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x03FF;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                exp++;
            }
            mant &= 0x03FF;
            f = sign | ((uint32_t)(114 - exp) << 23) | (mant << 13);  // 114-e: subnormal 2^-24 base
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000 | (mant << 13);
    } else {
        f = sign | ((uint32_t)(exp - 15 + 127) << 23) | (mant << 13);
    }
    float r;
    memcpy(&r, &f, 4);
    return r;
}

static void fg_k4_sm(const uint8_t* sc, uint8_t* scales, uint8_t* mins) {
    uint32_t u0, u1, u2;
    memcpy(&u0, sc, 4);
    memcpy(&u1, sc + 4, 4);
    memcpy(&u2, sc + 8, 4);
    uint32_t s32[2], m32[2];
    s32[0] = u0 & 0x3F3F3F3F;
    s32[1] = (u2 & 0x0F0F0F0F) | (((u0 >> 6) & 0x03030303) << 4);
    m32[0] = u1 & 0x3F3F3F3F;
    m32[1] = ((u2 >> 4) & 0x0F0F0F0F) | (((u1 >> 6) & 0x03030303) << 4);
    memcpy(scales, s32, 8);
    memcpy(mins, m32, 8);
}

static void fg_deq_q8_0(const uint8_t* raw, float* out, size_t n) {
    size_t nb = n / 32;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t* sb = raw + b * 34;
        uint16_t dh;
        memcpy(&dh, sb, 2);
        float d = fg_half_to_float(dh);
        for (int i = 0; i < 32; i++) out[b * 32 + i] = (float)((const int8_t*)(sb + 2))[i] * d;
    }
}

static void fg_deq_q4_k(const uint8_t* raw, float* out, size_t n) {
    size_t nb = n / 256;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t* sb = raw + b * 144;
        uint16_t dh, dm;
        memcpy(&dh, sb, 2);
        memcpy(&dm, sb + 2, 2);
        float d = fg_half_to_float(dh), dmin = fg_half_to_float(dm);
        uint8_t scales[8], mins[8];
        fg_k4_sm(sb + 4, scales, mins);
        const uint8_t* qs = sb + 16;
        float* o = out + b * 256;
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < 32; i++) {
                int v0 = qs[j * 32 + i] & 0xF, v1 = qs[j * 32 + i] >> 4;
                o[j * 64 + i] = d * scales[(j * 64 + i) / 32] * v0 - dmin * mins[(j * 64 + i) / 32];
                o[j * 64 + 32 + i] =
                    d * scales[(j * 64 + 32 + i) / 32] * v1 - dmin * mins[(j * 64 + 32 + i) / 32];
            }
        }
    }
}

static void fg_deq_q5_k(const uint8_t* raw, float* out, size_t n) {
    size_t nb = n / 256;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t* sb = raw + b * 176;
        uint16_t dh, dm;
        memcpy(&dh, sb, 2);
        memcpy(&dm, sb + 2, 2);
        float d = fg_half_to_float(dh), dmin = fg_half_to_float(dm);
        const uint8_t* qs = sb + 4;
        const uint8_t* qh = sb + 132;
        uint8_t scales[8], mins[8];
        fg_k4_sm(sb + 164, scales, mins);
        float* o = out + b * 256;
        int m = 1;
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < 32; i++) {
                int lo = (qs[j * 32 + i] & 0xF) + ((qh[i] & m) ? 16 : 0);
                o[j * 64 + i] = d * scales[(j * 64 + i) / 32] * lo - dmin * mins[(j * 64 + i) / 32];
            }
            m <<= 1;
            for (int i = 0; i < 32; i++) {
                int hi = (qs[j * 32 + i] >> 4) + ((qh[i] & m) ? 16 : 0);
                o[j * 64 + 32 + i] =
                    d * scales[(j * 64 + 32 + i) / 32] * hi - dmin * mins[(j * 64 + 32 + i) / 32];
            }
            m <<= 1;
        }
    }
}

static void fg_deq_q3_k(const uint8_t* raw, float* out, size_t n) {
    size_t nb = n / 256;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t* sb = raw + b * 110;
        const uint8_t* hm = sb;
        const uint8_t* qs = sb + 32;
        const uint8_t* sc = sb + 96;
        uint16_t dh;
        memcpy(&dh, sb + 108, 2);
        float d = fg_half_to_float(dh);
        uint32_t a0, a1, a2;
        memcpy(&a0, sc, 4);
        memcpy(&a1, sc + 4, 4);
        memcpy(&a2, sc + 8, 4);
        uint32_t s32[4];
        s32[0] = (a0 & 0x0F0F0F0F) | (((a2 >> 0) & 0x03030303) << 4);
        s32[1] = (a1 & 0x0F0F0F0F) | (((a2 >> 2) & 0x03030303) << 4);
        s32[2] = ((a0 >> 4) & 0x0F0F0F0F) | (((a2 >> 4) & 0x03030303) << 4);
        s32[3] = ((a1 >> 4) & 0x0F0F0F0F) | (((a2 >> 6) & 0x03030303) << 4);
        const int8_t* scl = (const int8_t*)s32;
        float* o = out + b * 256;
        int m = 1;
        for (int j = 0; j < 2; j++) {
            for (int k = 0; k < 4; k++) {
                int sh = k * 2, seg = j * 128 + k * 32;
                for (int i = 0; i < 32; i++) {
                    int two = (qs[j * 32 + i] >> sh) & 3;
                    int qv = (hm[i] & m) ? two : two - 4;
                    o[seg + i] = d * (scl[(seg + i) / 16] - 32.0f) * qv;
                }
                m <<= 1;
            }
        }
    }
}

static void fg_deq_q6_k(const uint8_t* raw, float* out, size_t n) {
    size_t nb = n / 256;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t* sb = raw + b * 210;
        const uint8_t* ql = sb;
        const uint8_t* qh = sb + 128;
        const int8_t* scales = (const int8_t*)(sb + 192);
        uint16_t dh;
        memcpy(&dh, sb + 208, 2);
        float d = fg_half_to_float(dh);
        float* o = out + b * 256;
        for (int j = 0; j < 2; j++) {
            int oo = j * 128;
            for (int i = 0; i < 32; i++) {
                int h = qh[j * 32 + i];
                int a0 = ql[j * 64 + i], a1 = ql[j * 64 + 32 + i];
                o[oo + i] = d * scales[(oo + i) / 16] * (((a0 & 0xF) | (((h >> 0) & 3) << 4)) - 32);
                o[oo + 32 + i] =
                    d * scales[(oo + 32 + i) / 16] * (((a1 & 0xF) | (((h >> 2) & 3) << 4)) - 32);
                o[oo + 64 + i] =
                    d * scales[(oo + 64 + i) / 16] * (((a0 >> 4) | (((h >> 4) & 3) << 4)) - 32);
                o[oo + 96 + i] =
                    d * scales[(oo + 96 + i) / 16] * (((a1 >> 4) | (((h >> 6) & 3) << 4)) - 32);
            }
        }
    }
}

static void fg_deq(const uint8_t* raw, float* out, size_t n, int dt) {
    if (dt == 0) {
        memcpy(out, raw, n * 4);
    } else if (dt == 1) {
        const uint16_t* h = (const uint16_t*)raw;
        for (size_t i = 0; i < n; i++) {
            uint16_t v;
            memcpy(&v, &h[i], 2);
            out[i] = fg_half_to_float(v);
        }
    } else if (dt == 8) fg_deq_q8_0(raw, out, n);
    else if (dt == 11) fg_deq_q3_k(raw, out, n);
    else if (dt == 12) fg_deq_q4_k(raw, out, n);
    else if (dt == 13) fg_deq_q5_k(raw, out, n);
    else if (dt == 14) fg_deq_q6_k(raw, out, n);
}

#ifdef FG_DEQ_TEST_MAIN
int main(int argc, char** argv) {
    // raw.bin N DT -> out f32 .bin
    if (argc != 5) {
        printf("usage: %s raw.bin N DT out.bin\n", argv[0]);
        return 1;
    }
    FILE* f = fopen(argv[1], "rb");
    fseek(f, 0, SEEK_END);
    size_t rn = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> raw(rn);
    if (fread(raw.data(), 1, rn, f) != rn) return 1;
    fclose(f);
    size_t n = (size_t)atoll(argv[2]);
    int dt = atoi(argv[3]);
    std::vector<float> out(n);
    fg_deq(raw.data(), out.data(), n, dt);
    FILE* fo = fopen(argv[4], "wb");
    fwrite(out.data(), 4, n, fo);
    fclose(fo);
    printf("deq N=%llu DT=%d ok\n", (unsigned long long)n, dt);
    return 0;
}
#endif
