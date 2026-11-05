// S1-CUDA-3a: GLM MLA sparse-attention core + o_proj (prefill-style).
// Numpy precomputes q/k/v (post-proj+norm, real blk.19 weights) and
// topk_idx int32 (numpy indexer, K=16 override = real competition).
// GPU: masked softmax attention over selected positions + o_proj GEMV.
// Gate: allclose 1e-4 vs np_mla. B=1, NH=64, HD=256, D=4096, S<=160.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

#define NH 64
#define HD 256
#define DD 4096
#define QD 16384
#define SMAX 160

__global__ void k_mla_attn(const float* __restrict__ q, const float* __restrict__ k,
                           const float* __restrict__ v, const int32_t* __restrict__ sel,
                           float* __restrict__ O, int S, int KSEL) {
    // grid: NH*S blocks, HD threads. block (h,s) -> O[h,s,:].
    int b = blockIdx.x;
    int h = b / S, s = b % S;
    int r = threadIdx.x;
    if (h >= NH || r >= HD) return;
    __shared__ float qv[HD], sc[SMAX];
    qv[r] = q[((size_t)h * S + s) * HD + r];
    __syncthreads();
    // thread 0 scores all j (S*HD MACs serial: simplicity over speed;
    // production parallelizes; the gate proves the math).
    if (r == 0) {
        const float scale = 1.0f / 16.0f;  // HD**-0.5, exact in fp32
        for (int j = 0; j < S; j++) {
            float dot = 0;
            const float* kj = k + ((size_t)h * S + j) * HD;
            for (int rr = 0; rr < HD; rr++) dot += qv[rr] * kj[rr];
            bool valid = false;
            const int32_t* ss = sel + (size_t)s * KSEL;
            for (int e = 0; e < KSEL; e++) {
                if (ss[e] == j) { valid = true; break; }
            }
            sc[j] = valid ? dot * scale : -INFINITY;
        }
        float mx = sc[0];
        for (int j = 1; j < S; j++) mx = fmaxf(mx, sc[j]);
        if (!isfinite(mx)) {
            for (int j = 0; j < S; j++) sc[j] = 0;  // matches nan_to_num path
        } else {
            float se = 0;
            for (int j = 0; j < S; j++) { sc[j] = expf(sc[j] - mx); se += sc[j]; }
            for (int j = 0; j < S; j++) sc[j] /= se;
        }
    }
    __syncthreads();
    float acc = 0;
    for (int j = 0; j < S; j++) acc += sc[j] * v[((size_t)h * S + j) * HD + r];
    O[((size_t)h * S + s) * HD + r] = acc;
}

__global__ void k_mla_oproj(const float* __restrict__ O, const float* __restrict__ W,
                            float* __restrict__ out, int S) {
    // grid: S blocks, HD threads. block s: 4096 outputs, 16 per thread,
    // each fully reduced over all 16384 inputs (no atomics: one writer).
    int s = blockIdx.x;
    int r = threadIdx.x;
    if (s >= S || r >= HD) return;
    for (int jj = 0; jj < 16; jj++) {
        int c = r * 16 + jj;
        float acc = 0;
        for (int hh = 0; hh < NH; hh++) {
            const float* oh = O + ((size_t)hh * S + s) * HD;
            const float* wh = W + (size_t)c * QD + hh * HD;
            for (int rr = 0; rr < HD; rr++) acc += oh[rr] * wh[rr];
        }
        out[(size_t)s * DD + c] = acc;
    }
}

static std::vector<char> read_npy_raw(const char* path, size_t& n) {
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
    n = 1;
    size_t i = 0;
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
    std::vector<char> d(n * 4);
    f.read(d.data(), n * 4);
    return d;
}

int main(int argc, char** argv) {
    // q k v sel oproj S -> out.npy
    if (argc != 8) {
        printf("usage: %s q k v sel oproj S out.npy\n", argv[0]);
        return 1;
    }
    size_t nq, nk, nv, ns, nw;
    auto bq = read_npy_raw(argv[1], nq);
    auto bk = read_npy_raw(argv[2], nk);
    auto bv = read_npy_raw(argv[3], nv);
    auto bs = read_npy_raw(argv[4], ns);
    auto bw = read_npy_raw(argv[5], nw);
    int S = atoi(argv[6]);
    int KSEL = (int)(ns / S);
    const float* q = (const float*)bq.data();
    const float* k = (const float*)bk.data();
    const float* v = (const float*)bv.data();
    const int32_t* sel = (const int32_t*)bs.data();
    const float* W = (const float*)bw.data();
    float *d_q, *d_k, *d_v, *d_O, *d_W, *d_out;
    int32_t* d_sel;
    cudaMalloc(&d_q, nq * 4);
    cudaMalloc(&d_k, nk * 4);
    cudaMalloc(&d_v, nv * 4);
    cudaMalloc(&d_sel, ns * 4);
    cudaMalloc(&d_O, (size_t)NH * S * HD * 4);
    cudaMalloc(&d_W, nw * 4);
    cudaMalloc(&d_out, (size_t)S * DD * 4);
    cudaMemcpy(d_q, q, nq * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k, nk * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v, nv * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sel, sel, ns * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_W, W, nw * 4, cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    k_mla_attn<<<NH * S, HD>>>(d_q, d_k, d_v, d_sel, d_O, S, KSEL);
    k_mla_oproj<<<S, HD>>>(d_O, d_W, d_out, S);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("S=%d KSEL=%d kernel_ms=%.4f\n", S, KSEL, ms);
    std::vector<float> out((size_t)S * DD);
    cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost);
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(S) + ", " +
                      std::to_string(DD) + "), }";
    hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
    hdr += '\n';
    std::ofstream f(argv[7], std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    f.write((char*)&hl, 2);
    f.write(hdr.data(), hdr.size());
    f.write((char*)out.data(), out.size() * 4);
    return 0;
}
