// S1-CUDA-1: GLM noaux_tc router kernel (top-8, 288 experts, D=4096).
// Test harness: reads W/B/hs .npy (dumped by router_cuda_gate.py from the
// real GGUF), runs one block per token, writes idx/w .npy + kernel us.
// GLM has n_group=topk_group=1, so grouping is a pass-through (asserted).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

#define NE 288
#define NTOP 8
#define DD 4096

__global__ void k_glm_route(const float* __restrict__ h, const float* __restrict__ W,
                            const float* __restrict__ B, int* __restrict__ idx,
                            float* __restrict__ w, int ntok) {
    int t = blockIdx.x;
    if (t >= ntok) return;
    __shared__ float sfc[NE];
    __shared__ float sco[NE];
    int e = threadIdx.x;
    if (e < NE) {
        const float* he = h + (size_t)t * DD;
        const float* we = W + (size_t)e * DD;
        float s = 0;
        for (int i = 0; i < DD; i++) s += he[i] * we[i];
        float sig = 1.0f / (1.0f + expf(-s));
        sco[e] = sig;
        sfc[e] = sig + B[e];
    }
    __syncthreads();
    if (e == 0) {
        int top[NTOP];
        for (int k = 0; k < NTOP; k++) top[k] = -1;
        for (int i = 0; i < NE; i++) {
            float v = sfc[i];
            for (int k = 0; k < NTOP; k++) {
                if (top[k] < 0 || v > sfc[top[k]]) {
                    for (int m = NTOP - 1; m > k; m--) top[m] = top[m - 1];
                    top[k] = i;
                    break;
                }
            }
        }
        float sum = 0;
        for (int k = 0; k < NTOP; k++) sum += sco[top[k]];
        for (int k = 0; k < NTOP; k++) {
            idx[(size_t)t * NTOP + k] = top[k];
            w[(size_t)t * NTOP + k] = sco[top[k]] / (sum + 1e-20f) * 2.5f;
        }
    }
}

static std::vector<float> read_npy(const char* path, std::vector<int64_t>& shape) {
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
    shape.clear();
    size_t n = 1, i = 0;
    while (i < dims.size()) {
        while (i < dims.size() && !isdigit(dims[i])) i++;
        int64_t v = 0;
        bool any = false;
        while (i < dims.size() && isdigit(dims[i])) {
            v = v * 10 + (dims[i++] - '0');
            any = true;
        }
        if (any) { shape.push_back(v); n *= (size_t)v; }
    }
    std::vector<float> d(n);
    f.read((char*)d.data(), n * 4);
    return d;
}

static void write_npy_f32(const char* path, const float* d, size_t n0, size_t n1) {
    std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(n0) + ", " +
                    std::to_string(n1) + "), }";
    h += std::string(64 - (10 + h.size() + 1) % 64, ' ');
    h += '\n';
    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)h.size();
    f.write((char*)&hl, 2);
    f.write(h.data(), h.size());
    f.write((char*)d, n0 * n1 * 4);
}

static void write_npy_i32(const char* path, const int* d, size_t n0, size_t n1) {
    std::string h = "{'descr': '<i4', 'fortran_order': False, 'shape': (" + std::to_string(n0) + ", " +
                    std::to_string(n1) + "), }";
    h += std::string(64 - (10 + h.size() + 1) % 64, ' ');
    h += '\n';
    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)h.size();
    f.write((char*)&hl, 2);
    f.write(h.data(), h.size());
    f.write((char*)d, n0 * n1 * 4);
}

int main(int argc, char** argv) {
    if (argc != 6) {
        printf("usage: %s W.npy B.npy hs.npy idx_out.npy w_out.npy\n", argv[0]);
        return 1;
    }
    std::vector<int64_t> sh;
    auto W = read_npy(argv[1], sh);
    auto B = read_npy(argv[2], sh);
    auto H = read_npy(argv[3], sh);
    int ntok = (int)(H.size() / DD);
    float *d_h, *d_w, *d_b, *d_wo;
    int* d_idx;
    cudaMalloc(&d_h, H.size() * 4);
    cudaMalloc(&d_w, W.size() * 4);
    cudaMalloc(&d_b, B.size() * 4);
    cudaMalloc(&d_idx, (size_t)ntok * NTOP * 4);
    cudaMalloc(&d_wo, (size_t)ntok * NTOP * 4);
    cudaMemcpy(d_h, H.data(), H.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, W.data(), W.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, B.data(), B.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    k_glm_route<<<ntok, 288>>>(d_h, d_w, d_b, d_idx, d_wo, ntok);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("tokens=%d kernel_ms=%.4f us_per_token=%.2f\n", ntok, ms, ms * 1000.0 / ntok);
    std::vector<int> idx((size_t)ntok * NTOP);
    std::vector<float> w((size_t)ntok * NTOP);
    cudaMemcpy(idx.data(), d_idx, idx.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(w.data(), d_wo, w.size() * 4, cudaMemcpyDeviceToHost);
    write_npy_i32(argv[4], idx.data(), ntok, NTOP);
    write_npy_f32(argv[5], w.data(), ntok, NTOP);
    return 0;
}
