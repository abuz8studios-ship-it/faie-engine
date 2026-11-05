// FAIE-GLM CPU lane interface (see glm_cpu.cpp).
#pragma once
#include <atomic>
#include <cstdint>

struct GlmCpuLayer {             // one MoE layer's routed experts in the mapped GGUF (Q3_K gate/up, Q4_K down)
    const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
};

constexpr int GLM_CPU_ROWS = 16;   // rows (tokens) one job can carry: one forward's batch

struct GlmCpuJob {               // pinned host memory, mapped for the GPU; each counter on its own 128-byte line
    unsigned seq_req;            // GPU -> CPU: jobs posted
    unsigned pad0[31];
    unsigned seq_done;           // CPU -> GPU: jobs finished
    unsigned pad1[31];
    int layer;
    int nrows;                   // rows of this forward (row r's slots are computed here where miss[r] says so)
    unsigned pad2[30];
    unsigned miss[GLM_CPU_ROWS]; // bit k of row r: routed slot k of row r is computed here
    int sel[GLM_CPU_ROWS][8];
    float w[GLM_CPU_ROWS][8];
    float h[GLM_CPU_ROWS][4096]; // FFN input (normalized), per row
    float y[GLM_CPU_ROWS][4096]; // per row: sum of its missed experts' weighted outputs
};

void glm_cpu_experts(const GlmCpuLayer& L, const int* ex, const float* wt, int ne, const float* x, float* y, float* h);
void glm_cpu_rows(const GlmCpuLayer& L, int nrows, const unsigned* miss, const int (*sel)[8], const float (*wt)[8],
                  const float* x, float* y, float* h);
void glm_cpu_worst(double* s);
void glm_cpu_stats(double* busy_s, long long* experts, long long* jobs);
void glm_cpu_lane(GlmCpuJob* job, const GlmCpuLayer* layers, std::atomic<bool>* quit, int threads);
