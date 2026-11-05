// S1-CUDA-2: GLM KDA recurrence + gated norm + o_proj kernel (decode path).
// Consumes numpy-precomputed q/k/v/beta/g/gate (post-conv, real blk.4
// weights); state S lives in VRAM across the T steps. One kernel launch.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

#define NH 64
#define HD 128
#define DD 4096
#define QD 8192

__global__ void k_glm_kda(const float* __restrict__ q, const float* __restrict__ k,
                          const float* __restrict__ v, const float* __restrict__ beta,
                          const float* __restrict__ gg, const float* __restrict__ gate,
                          const float* __restrict__ onorm, const float* __restrict__ oproj,
                          float* __restrict__ out, float* __restrict__ state, int T,
                          float* __restrict__ dbg) {
    // threads: (NH heads) x (HD rows); shared: k/q vecs per head block
    int h = blockIdx.x;                       // 64 blocks
    int r = threadIdx.x;                      // 128 rows (V dim)
    if (h >= NH || r >= HD) return;
    __shared__ float kv[HD], dv[HD], ov[HD], red[HD];
    float* S = state + (size_t)h * HD * HD;   // [K,V] row-major
    for (int t = 0; t < T; t++) {
        const float* kh = k + ((size_t)t * NH + h) * HD;
        const float* qh = q + ((size_t)t * NH + h) * HD;
        const float* vh = v + ((size_t)t * NH + h) * HD;
        float b = beta[(size_t)t * NH + h];
        const float* gh = gg + ((size_t)t * NH + h) * HD;
        // S[K,V] *= exp(g[K]) (reference: S * g_i with g_i [K,1])
        for (int c = 0; c < HD; c++) S[c * HD + r] *= expf(gh[c]);
        __syncthreads();
        // kv_mem[V] = sum_K S*kh ; need per-V: cooperative over r
        float acc = 0;
        for (int c = 0; c < HD; c++) acc += S[c * HD + r] * kh[c];
        kv[r] = acc;
        __syncthreads();
        // delta[V] = (v - kv)*b ; S += kh outer delta
        float dl = (vh[r] - kv[r]) * b;
        dv[r] = dl;
        __syncthreads();
        for (int c = 0; c < HD; c++) S[c * HD + r] += kh[c] * dv[r];
        __syncthreads();
        // o[V] = sum_K S*qh
        acc = 0;
        for (int c = 0; c < HD; c++) acc += S[c * HD + r] * qh[c];
        ov[r] = acc;
        __syncthreads();
        // gated RMSNorm over HD (shared reduction), then write staged o
        float sq = ov[r] * ov[r];
        // tree reduction in function-scope shared (never block-scope: aliasing risk)
        red[r] = sq;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (r < s) red[r] += red[r + s];
            __syncthreads();
        }
        float inv = 1.0f / sqrtf(red[0] / HD + 1e-5f);
        float gsig = 1.0f / (1.0f + expf(-gate[((size_t)t * NH + h) * HD + r]));
        float on = ov[r] * inv * onorm[r] * gsig;
        if (dbg) dbg[((size_t)t * NH + h) * HD + r] = ov[r];  // tap o_pre
        // o_proj GEMV: stage on[128] in shared (ov dead after this read),
        // each thread sums all 128 inputs for its 32 outputs; heads race
        // on ot -> atomicAdd (fp32, fine for the gate; the production
        // kernel stages per-head then reduces).
        ov[r] = on;
        __syncthreads();
        float* ot = out + (size_t)t * DD;
        for (int j = 0; j < 32; j++) {
            int c = r * 32 + j;
            float acc_o = 0;
            for (int rr = 0; rr < HD; rr++)
                acc_o += ov[rr] * oproj[(size_t)c * QD + h * HD + rr];
            atomicAdd(&ot[c], acc_o);
        }
        __syncthreads();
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
    // q k v beta g gate onorm oproj T -> out.npy
    if (argc != 11) {
        printf("usage: %s q k v beta g gate onorm oproj T out.npy\n", argv[0]);
        return 1;
    }
    auto q = read_npy(argv[1]);
    auto k = read_npy(argv[2]);
    auto v = read_npy(argv[3]);
    auto beta = read_npy(argv[4]);
    auto gg = read_npy(argv[5]);
    auto gate = read_npy(argv[6]);
    auto onorm = read_npy(argv[7]);
    auto oproj = read_npy(argv[8]);
    int T = atoi(argv[9]);
    {
        double s[8] = {0};
        for (auto x : q) s[0] += x;
        for (auto x : k) s[1] += x;
        for (auto x : v) s[2] += x;
        for (auto x : beta) s[3] += x;
        for (auto x : gg) s[4] += x;
        for (auto x : gate) s[5] += x;
        for (auto x : onorm) s[6] += x;
        for (auto x : oproj) s[7] += x;
        printf("rd %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n", s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
    }
    float *d_q, *d_k, *d_v, *d_b, *d_g, *d_ga, *d_n, *d_o, *d_out, *d_s, *d_dbg;
    cudaMalloc(&d_q, q.size() * 4);
    cudaMalloc(&d_k, k.size() * 4);
    cudaMalloc(&d_v, v.size() * 4);
    cudaMalloc(&d_b, beta.size() * 4);
    cudaMalloc(&d_g, gg.size() * 4);
    cudaMalloc(&d_ga, gate.size() * 4);
    cudaMalloc(&d_n, onorm.size() * 4);
    cudaMalloc(&d_o, oproj.size() * 4);
    cudaMalloc(&d_out, (size_t)T * DD * 4);
    cudaMalloc(&d_s, (size_t)NH * HD * HD * 4);
    cudaMalloc(&d_dbg, (size_t)T * NH * HD * 4);
    cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, gg.data(), gg.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ga, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_n, onorm.data(), onorm.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_o, oproj.data(), oproj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, (size_t)T * DD * 4);
    cudaMemset(d_s, 0, (size_t)NH * HD * HD * 4);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    k_glm_kda<<<NH, HD>>>(d_q, d_k, d_v, d_b, d_g, d_ga, d_n, d_o, d_out, d_s, T, d_dbg);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("T=%d kernel_ms=%.4f us_per_step=%.2f\n", T, ms, ms * 1000.0 / T);
    std::vector<float> out((size_t)T * DD);
    cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<float> dbg((size_t)T * NH * HD);
    cudaMemcpy(dbg.data(), d_dbg, dbg.size() * 4, cudaMemcpyDeviceToHost);
    {
        std::string dhdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(T) +
                           ", " + std::to_string(NH * HD) + "), }";
        dhdr += std::string(64 - (10 + dhdr.size() + 1) % 64, ' ');
        dhdr += '\n';
        std::string dp = std::string(argv[10]) + ".dbg.npy";
        std::ofstream df(dp, std::ios::binary);
        df.write("\x93NUMPY\x01\x00", 8);
        uint16_t dhl = (uint16_t)dhdr.size();
        df.write((char*)&dhl, 2);
        df.write(dhdr.data(), dhdr.size());
        df.write((char*)dbg.data(), dbg.size() * 4);
    }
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
