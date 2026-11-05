// S1-CUDA-3b: GLM MoE core (top-8 routed + shared expert) on GPU.
// Numpy routes (proven np_route) and packs the 8 routed experts' weights
// per token; GPU runs SwiGLU per expert + weighted combine + shared.
// Full-288 sweep already proven by slice-6 numpy; this gate proves the
// per-expert math + combine on GPU. D=4096, MID=2048, LIM=10, K=8.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

#define DD 4096
#define MID 2048
#define TOPK 8

__device__ float dot4096(const float* a, const float* b) {
    float acc = 0;
    for (int i = 0; i < DD; i++) acc += a[i] * b[i];
    return acc;
}

__global__ void k_moe_tok(const float* __restrict__ hs, const float* __restrict__ tw,
                          const float* __restrict__ GE, const float* __restrict__ UE,
                          const float* __restrict__ DE, const float* __restrict__ gs,
                          const float* __restrict__ us, const float* __restrict__ ds,
                          float* __restrict__ out, int T) {
    // grid: T blocks (one token each), 256 threads.
    int t = blockIdx.x;
    int r = threadIdx.x;
    if (t >= T || r >= 256) return;
    __shared__ float X[DD], H[MID];
    for (int i = r; i < DD; i += 256) X[i] = hs[(size_t)t * DD + i];
    __syncthreads();
    float* ot = out + (size_t)t * DD;
    // routed experts: slot p -> packed weights (T,8,MID,DD)/(T,8,DD,MID)
    for (int p = 0; p < TOPK; p++) {
        const float* ge = GE + (((size_t)t * TOPK + p) * MID) * DD;
        const float* ue = UE + (((size_t)t * TOPK + p) * MID) * DD;
        const float* de = DE + (((size_t)t * TOPK + p) * DD) * MID;
        for (int ii = 0; ii < 8; ii++) {
            int i = r * 8 + ii;
            float g = dot4096(X, ge + (size_t)i * DD);
            g = fminf(g, 10.0f);
            float u = dot4096(X, ue + (size_t)i * DD);
            u = fminf(fmaxf(u, -10.0f), 10.0f);
            float s = g / (1.0f + expf(-g));
            H[i] = s * u;
        }
        __syncthreads();
        float w = tw[(size_t)t * TOPK + p];
        for (int jj = 0; jj < 16; jj++) {
            int c = r * 16 + jj;
            float y = 0;
            const float* dc = de + (size_t)c * MID;
            for (int i = 0; i < MID; i++) y += H[i] * dc[i];
            ot[c] += w * y;
        }
        __syncthreads();
    }
    // shared expert (unweighted)
    for (int ii = 0; ii < 8; ii++) {
        int i = r * 8 + ii;
        float g = fminf(dot4096(X, gs + (size_t)i * DD), 10.0f);
        float u = fminf(fmaxf(dot4096(X, us + (size_t)i * DD), -10.0f), 10.0f);
        float s = g / (1.0f + expf(-g));
        H[i] = s * u;
    }
    __syncthreads();
    for (int jj = 0; jj < 16; jj++) {
        int c = r * 16 + jj;
        float y = 0;
        const float* dc = ds + (size_t)c * MID;
        for (int i = 0; i < MID; i++) y += H[i] * dc[i];
        ot[c] += y;
    }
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

int main(int argc, char** argv) {
    // hs tw GE UE DE gs us ds T -> out.npy
    if (argc != 11) {
        printf("usage: %s hs tw GE UE DE gs us ds T out.npy\n", argv[0]);
        return 1;
    }
    auto hs = read_npy(argv[1]);
    auto tw = read_npy(argv[2]);
    auto GE = read_npy(argv[3]);
    auto UE = read_npy(argv[4]);
    auto DE = read_npy(argv[5]);
    auto gs = read_npy(argv[6]);
    auto us = read_npy(argv[7]);
    auto ds = read_npy(argv[8]);
    int T = atoi(argv[9]);
    float *d_hs, *d_tw, *d_GE, *d_UE, *d_DE, *d_gs, *d_us, *d_ds, *d_out;
    cudaMalloc(&d_hs, hs.size() * 4);
    cudaMalloc(&d_tw, tw.size() * 4);
    cudaMalloc(&d_GE, GE.size() * 4);
    cudaMalloc(&d_UE, UE.size() * 4);
    cudaMalloc(&d_DE, DE.size() * 4);
    cudaMalloc(&d_gs, gs.size() * 4);
    cudaMalloc(&d_us, us.size() * 4);
    cudaMalloc(&d_ds, ds.size() * 4);
    cudaMalloc(&d_out, (size_t)T * DD * 4);
    cudaMemcpy(d_hs, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tw, tw.data(), tw.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_GE, GE.data(), GE.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_UE, UE.data(), UE.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_DE, DE.data(), DE.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_gs, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_us, us.data(), us.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ds, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, (size_t)T * DD * 4);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    k_moe_tok<<<T, 256>>>(d_hs, d_tw, d_GE, d_UE, d_DE, d_gs, d_us, d_ds, d_out, T);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("T=%d kernel_ms=%.4f\n", T, ms);
    std::vector<float> out((size_t)T * DD);
    cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost);
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(T) + ", " +
                      std::to_string(DD) + "), }";
    hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
    hdr += '\n';
    std::ofstream f(argv[10], std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    f.write((char*)&hl, 2);
    f.write(hdr.data(), hdr.size());
    f.write((char*)out.data(), out.size() * 4);
    return 0;
}
