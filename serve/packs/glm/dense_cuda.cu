// S1-CUDA-3e: GLM dense SwiGLU MLP on GPU (MID=12288).
// Two kernels with global staging (H=12288 exceeds comfy shared).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

#define DD 4096
#define MD 12288

__global__ void k_dense_gu(const float* __restrict__ hs, const float* __restrict__ g,
                           const float* __restrict__ u, float* __restrict__ H, int T) {
    int t = blockIdx.x;
    int r = threadIdx.x;
    if (t >= T || r >= 256) return;
    const float* x = hs + (size_t)t * DD;
    float* h = H + (size_t)t * MD;
    for (int ii = 0; ii < 48; ii++) {
        int i = r * 48 + ii;
        float gv = 0, uv = 0;
        const float* gr = g + (size_t)i * DD;
        const float* ur = u + (size_t)i * DD;
        for (int j = 0; j < DD; j++) { gv += x[j] * gr[j]; uv += x[j] * ur[j]; }
        gv = fminf(gv, 10.0f);
        uv = fminf(fmaxf(uv, -10.0f), 10.0f);
        h[i] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

__global__ void k_dense_dn(const float* __restrict__ H, const float* __restrict__ d,
                           float* __restrict__ out, int T) {
    int t = blockIdx.x;
    int r = threadIdx.x;
    if (t >= T || r >= 256) return;
    const float* h = H + (size_t)t * MD;
    float* ot = out + (size_t)t * DD;
    for (int jj = 0; jj < 16; jj++) {
        int c = r * 16 + jj;
        float acc = 0;
        const float* dc = d + (size_t)c * MD;
        for (int i = 0; i < MD; i++) acc += h[i] * dc[i];
        ot[c] = acc;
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
    // hs g u d T -> out.npy
    if (argc != 7) {
        printf("usage: %s hs g u d T out.npy\n", argv[0]);
        return 1;
    }
    auto hs = read_npy(argv[1]);
    auto g = read_npy(argv[2]);
    auto u = read_npy(argv[3]);
    auto d = read_npy(argv[4]);
    int T = atoi(argv[5]);
    float *d_hs, *d_g, *d_u, *d_H, *d_d, *d_out;
    cudaMalloc(&d_hs, hs.size() * 4);
    cudaMalloc(&d_g, g.size() * 4);
    cudaMalloc(&d_u, u.size() * 4);
    cudaMalloc(&d_H, (size_t)T * MD * 4);
    cudaMalloc(&d_d, d.size() * 4);
    cudaMalloc(&d_out, (size_t)T * DD * 4);
    cudaMemcpy(d_hs, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, g.data(), g.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, u.data(), u.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_d, d.data(), d.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    k_dense_gu<<<T, 256>>>(d_hs, d_g, d_u, d_H, T);
    k_dense_dn<<<T, 256>>>(d_H, d_d, d_out, T);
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
    std::ofstream f(argv[6], std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    f.write((char*)&hl, 2);
    f.write(hdr.data(), hdr.size());
    f.write((char*)out.data(), out.size() * 4);
    return 0;
}
