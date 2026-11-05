// S1-CUDA-6b: KDA single-step decode (explicit S-state + conv-history
// carry) vs T=2 prefill. This kernel is the faie_glm decode path.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

#define NH 64
#define HD 128
#define DD 4096
#define QD 8192

__device__ float dd_dot_q8_0(const uint8_t* sb, const float* x) {
    float d = __half2float(((const __half*)sb)[0]);
    float acc = 0;
    for (int i = 0; i < 32; i++) acc += ((const int8_t*)(sb + 2))[i] * d * x[i];
    return acc;
}

__device__ float dd_dot_q3_k(const uint8_t* sb, const float* x) {
    const uint8_t* hm = sb;
    const uint8_t* qs = sb + 32;
    const uint8_t* sc = sb + 96;
    float d = __half2float(((const __half*)(sb + 108))[0]);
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
    float acc = 0;
    int m = 1;
    for (int j = 0; j < 2; j++) {
        for (int k = 0; k < 4; k++) {
            int sh = k * 2, seg = j * 128 + k * 32;
            for (int i = 0; i < 32; i++) {
                int two = (qs[j * 32 + i] >> sh) & 3;
                int qv = (hm[i] & m) ? two : two - 4;
                acc += d * (scl[(seg + i) / 16] - 32.0f) * qv * x[seg + i];
            }
            m <<= 1;
        }
    }
    return acc;
}

__device__ void dd_k4_sm(const uint8_t* sc, uint8_t* scales, uint8_t* mins) {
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

__device__ float dd_dot_q4_k(const uint8_t* sb, const float* x) {
    float d = __half2float(((const __half*)sb)[0]);
    float dmin = __half2float(((const __half*)sb)[1]);
    uint8_t scales[8], mins[8];
    dd_k4_sm(sb + 4, scales, mins);
    const uint8_t* qs = sb + 16;
    float acc = 0;
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 32; i++) {
            int v0 = qs[j * 32 + i] & 0xF, v1 = qs[j * 32 + i] >> 4;
            int g0 = (j * 64 + i) / 32, g1 = (j * 64 + 32 + i) / 32;
            acc += (d * scales[g0] * v0 - dmin * mins[g0]) * x[j * 64 + i];
            acc += (d * scales[g1] * v1 - dmin * mins[g1]) * x[j * 64 + 32 + i];
        }
    }
    return acc;
}

__global__ void dd_qk_gemv(const uint8_t* __restrict__ W, const float* __restrict__ x,
                           float* __restrict__ y, int M, int NB, int SB_BYTES, int DT) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const uint8_t* wr = W + (size_t)row * NB * SB_BYTES;
    float acc = 0;
    for (int b = 0; b < NB; b++) {
        const uint8_t* sb = wr + (size_t)b * SB_BYTES;
        const float* xb = x + (size_t)b * ((DT == 8) ? 32 : 256);
        if (DT == 8) acc += dd_dot_q8_0(sb, xb);
        else if (DT == 12) acc += dd_dot_q4_k(sb, xb);
        else acc += dd_dot_q3_k(sb, xb);
    }
    y[row] = acc;
}

// conv step: window [hist(3), cur] + silu + l2norm (Q/K) + hist update
__global__ void dd_conv1(const float* __restrict__ cur, const float* __restrict__ cw,
                         float* __restrict__ hist, float* __restrict__ qn, float* __restrict__ kn,
                         float* __restrict__ vv) {
    int st = blockIdx.x;  // 3 blocks (Q K V)
    int r = threadIdx.x;
    if (st >= 3 || r >= 256) return;
    __shared__ float cv[QD], nm[NH];
    const float* Pc = cur + (size_t)st * QD;
    const float* cws = cw + (size_t)st * QD * 4;
    float* hs = hist + (size_t)st * QD * 3;
    for (int ii = 0; ii < 32; ii++) {
        int c = r * 32 + ii;
        float w0 = hs[c * 3 + 0], w1 = hs[c * 3 + 1], w2 = hs[c * 3 + 2], w3 = Pc[c];
        float acc = cws[c * 4 + 0] * w0 + cws[c * 4 + 1] * w1 + cws[c * 4 + 2] * w2 + cws[c * 4 + 3] * w3;
        cv[c] = acc / (1.0f + expf(-acc));
        hs[c * 3 + 0] = w1;
        hs[c * 3 + 1] = w2;
        hs[c * 3 + 2] = w3;
    }
    __syncthreads();
    if (st == 2) {
        for (int i = r; i < QD; i += 256) vv[i] = cv[i];
        return;
    }
    if (r < NH) {
        double ss = 0;
        for (int d = 0; d < HD; d++) {
            double v = cv[r * HD + d];
            ss += v * v;
        }
        nm[r] = 1.0f / sqrtf((float)(ss + 1e-6));
    }
    __syncthreads();
    float* out = (st == 0) ? qn : kn;
    float sc = (st == 0) ? 0.08838834734637419f : 1.0f;
    for (int i = r; i < QD; i += 256) out[i] = cv[i] * nm[i / HD] * sc;
}

__global__ void dd_elem1(const float* __restrict__ beta_raw, const float* __restrict__ fb_out,
                         const float* __restrict__ dt, const float* __restrict__ A,
                         float* __restrict__ beta, float* __restrict__ gfin) {
    int r = threadIdx.x;
    if (r >= 128) return;
    if (r < NH) beta[r] = 1.0f / (1.0f + expf(-beta_raw[r]));
    for (int ii = 0; ii < 64; ii++) {
        int i = r * 64 + ii;
        float dec = expf(A[i / HD]);
        float g = dec * (fb_out[i] + dt[i]);
        gfin[i] = -5.0f / (1.0f + expf(-g));
    }
}

// single recurrence step (state carried, NOT zeroed)
__global__ void dd_kda_step(const float* __restrict__ q, const float* __restrict__ k,
                            const float* __restrict__ v, const float* __restrict__ beta,
                            const float* __restrict__ gg, const float* __restrict__ gate,
                            const float* __restrict__ onorm, const float* __restrict__ oprojT,
                            float* __restrict__ part, float* __restrict__ state) {
    int h = blockIdx.x;
    int r = threadIdx.x;
    if (h >= NH || r >= HD) return;
    __shared__ float kv[HD], dv[HD], ov[HD], red[HD];
    float* S = state + (size_t)h * HD * HD;
    const float* kh = k + (size_t)h * HD;
    const float* qh = q + (size_t)h * HD;
    const float* vh = v + (size_t)h * HD;
    float b = beta[h];
    const float* gh = gg + (size_t)h * HD;
    for (int c = 0; c < HD; c++) S[c * HD + r] *= expf(gh[c]);
    __syncthreads();
    float acc = 0;
    for (int c = 0; c < HD; c++) acc += S[c * HD + r] * kh[c];
    kv[r] = acc;
    __syncthreads();
    float dl = (vh[r] - kv[r]) * b;
    dv[r] = dl;
    __syncthreads();
    for (int c = 0; c < HD; c++) S[c * HD + r] += kh[c] * dv[r];
    __syncthreads();
    acc = 0;
    for (int c = 0; c < HD; c++) acc += S[c * HD + r] * qh[c];
    ov[r] = acc;
    __syncthreads();
    red[r] = ov[r] * ov[r];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (r < s) red[r] += red[r + s];
        __syncthreads();
    }
    float inv = 1.0f / sqrtf(red[0] / HD + 1e-5f);
    float gsig = 1.0f / (1.0f + expf(-gate[(size_t)h * HD + r]));
    float on = ov[r] * inv * onorm[r] * gsig;
    ov[r] = on;
    __syncthreads();
    const float* oT = oprojT + (size_t)h * 4096 * HD;
    for (int j = 0; j < 32; j++) {
        int c = r * 32 + j;
        float acc_o = 0;
        const float* oTr = oT + (size_t)c * HD;
        for (int rr = 0; rr < HD; rr++) acc_o += ov[rr] * oTr[rr];
        part[(size_t)h * 4096 + c] = acc_o;
    }
}

__global__ void dd_oproj_sum(const float* __restrict__ part, float* __restrict__ out) {
    int g = blockIdx.x;
    int r = threadIdx.x;
    if (g >= 16 || r >= 256) return;
    int c = g * 256 + r;
    float a2 = 0;
    for (int h = 0; h < 64; h++) a2 += part[(size_t)h * 4096 + c];
    out[c] = a2;
}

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
    if (fread(d.data(), 1, n, f) != n) {
        printf("short read %s\n", path);
        exit(1);
    }
    fclose(f);
    return d;
}

static float* CUalloc(size_t n4) {
    void* p = nullptr;
    cudaMalloc(&p, n4 * 4);
    return (float*)p;
}
#define H2D(dd, hh, n4) cudaMemcpy((dd), (hh), (size_t)(n4)*4, cudaMemcpyHostToDevice)

static void qk_call(const uint8_t* W, const float* x, float* y, int M, int N, int DT) {
    int SB = (DT == 8) ? 34 : (DT == 12) ? 144 : 110;
    int SE = (DT == 8) ? 32 : 256;
    dd_qk_gemv<<<(M + 255) / 256, 256>>>(W, x, y, M, N / SE, SB, DT);
}

int main(int argc, char** argv) {
    // 8 .bin + 6 .npy (h conv A dt onorm oproj) + 8 DTs + STEPS + out
    if (argc != 25) {
        printf("usage: %s q.k.v.beta.fa.fb.ga.gb[8bin] h conv A dt onorm oproj[6npy] "
               "DTx8 STEPS out\n",
               argv[0]);
        return 1;
    }
    std::vector<uint8_t> B[8] = {read_bin(argv[1]), read_bin(argv[2]), read_bin(argv[3]),
                                read_bin(argv[4]), read_bin(argv[5]), read_bin(argv[6]),
                                read_bin(argv[7]), read_bin(argv[8])};
    auto h = read_npy(argv[9]);
    auto conv = read_npy(argv[10]);
    auto fA = read_npy(argv[11]);
    auto fdt = read_npy(argv[12]);
    auto onorm = read_npy(argv[13]);
    auto oproj = read_npy(argv[14]);
    int DT[8];
    for (int i = 0; i < 8; i++) DT[i] = atoi(argv[15 + i]);
    int STEPS = atoi(argv[23]);
    uint8_t* dW[8];
    for (int i = 0; i < 8; i++) {
        cudaMalloc(&dW[i], B[i].size());
        cudaMemcpy(dW[i], B[i].data(), B[i].size(), cudaMemcpyHostToDevice);
    }
    float *d_h = CUalloc(h.size()), *d_conv = CUalloc(conv.size()), *d_A = CUalloc(fA.size());
    float *d_dt = CUalloc(fdt.size()), *d_on = CUalloc(onorm.size()), *d_op = CUalloc(oproj.size());
    H2D(d_h, h.data(), h.size());
    H2D(d_conv, conv.data(), conv.size());
    H2D(d_A, fA.data(), fA.size());
    H2D(d_dt, fdt.data(), fdt.size());
    H2D(d_on, onorm.data(), onorm.size());
    H2D(d_op, oproj.data(), oproj.size());
    float *d_P = CUalloc(3 * QD), *d_braw = CUalloc(NH), *d_fa = CUalloc(128),
          *d_fbo = CUalloc(QD), *d_gao = CUalloc(128), *d_gbo = CUalloc(QD);
    float *d_qn = CUalloc(QD), *d_kn = CUalloc(QD), *d_vv = CUalloc(QD), *d_bet = CUalloc(NH),
          *d_gfin = CUalloc(QD);
    float *d_state = CUalloc(NH * HD * HD), *d_hist = CUalloc(3 * QD * 3);
    float *d_o1 = CUalloc(DD), *d_out = CUalloc(STEPS * DD);
    cudaMemset(d_state, 0, (size_t)NH * HD * HD * 4);
    cudaMemset(d_hist, 0, (size_t)3 * QD * 3 * 4);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int s = 0; s < STEPS; s++) {
        const float* hs = d_h + (size_t)s * DD;
        qk_call(dW[0], hs, d_P + 0 * QD, 8192, 4096, DT[0]);
        qk_call(dW[1], hs, d_P + 1 * QD, 8192, 4096, DT[1]);
        qk_call(dW[2], hs, d_P + 2 * QD, 8192, 4096, DT[2]);
        qk_call(dW[3], hs, d_braw, 64, 4096, DT[3]);
        qk_call(dW[4], hs, d_fa, 128, 4096, DT[4]);
        qk_call(dW[5], d_fa, d_fbo, 8192, 128, DT[5]);
        qk_call(dW[6], hs, d_gao, 128, 4096, DT[6]);
        qk_call(dW[7], d_gao, d_gbo, 8192, 128, DT[7]);
        dd_conv1<<<3, 256>>>(d_P, d_conv, d_hist, d_qn, d_kn, d_vv);
        dd_elem1<<<1, 128>>>(d_braw, d_fbo, d_dt, d_A, d_bet, d_gfin);
        cudaMemset(d_o1, 0, (size_t)DD * 4);
        dd_kda_step<<<NH, HD>>>(d_qn, d_kn, d_vv, d_bet, d_gfin, d_gbo, d_on, d_op, d_o1, d_state);
        cudaMemcpy(d_out + (size_t)s * DD, d_o1, (size_t)DD * 4, cudaMemcpyDeviceToDevice);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("STEPS=%d kernel_ms=%.2f launch_err=%d\n", STEPS, ms, (int)cudaGetLastError());
    std::vector<float> out((size_t)STEPS * DD);
    cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost);
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(STEPS) +
                      ", " + std::to_string(DD) + "), }";
    hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
    hdr += '\n';
    std::ofstream f(argv[24], std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    f.write((char*)&hl, 2);
    f.write(hdr.data(), hdr.size());
    f.write((char*)out.data(), out.size() * 4);
    return 0;
}
