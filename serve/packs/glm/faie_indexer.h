// faie_glm: CPU indexer (DSA sparse selection), transcribed from np_indexer.
// B=1, f32. Output: top-k index SETS (order-insensitive downstream: the
// MLA mask is membership-tested, so any top-k order is correct).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "faie_deq.h"

#define IX_IH 32
#define IX_ID 128
#define IX_KPOOL 4

static void fg_indexer(const float* hs, const float* qr, const float* wqb, const float* wk,
                       const float* knw, const float* knb, const float* gate, const float* proj,
                       const float* ape, int S, int topk, int32_t* sel) {
    // q (S,32,128)
    std::vector<float> q((size_t)S * IX_IH * IX_ID);
    for (int s = 0; s < S; s++)
        for (int i = 0; i < IX_IH * IX_ID; i++) {
            double acc = 0;
            for (int j = 0; j < 1536; j++) acc += qr[(size_t)s * 1536 + j] * wqb[(size_t)i * 1536 + j];
            q[((size_t)s * IX_IH * IX_ID) + i] = (float)acc;
        }
    // kw = LN(hs @ wk.T) (S,128); gs = hs @ gate.T (S,128)
    std::vector<float> keys((size_t)S * IX_ID), gsc((size_t)S * IX_ID);
    for (int s = 0; s < S; s++) {
        double kw[IX_ID];
        for (int i = 0; i < IX_ID; i++) {
            double acc = 0, acc2 = 0;
            for (int j = 0; j < 4096; j++) {
                acc += hs[(size_t)s * 4096 + j] * wk[(size_t)i * 4096 + j];
                acc2 += hs[(size_t)s * 4096 + j] * gate[(size_t)i * 4096 + j];
            }
            kw[i] = acc;
            gsc[(size_t)s * IX_ID + i] = (float)acc2;
        }
        double mu = 0;
        for (int i = 0; i < IX_ID; i++) mu += kw[i];
        mu /= IX_ID;
        double va = 0;
        for (int i = 0; i < IX_ID; i++) va += (kw[i] - mu) * (kw[i] - mu);
        va = va / IX_ID + 1e-6;
        for (int i = 0; i < IX_ID; i++)
            keys[(size_t)s * IX_ID + i] = (float)((kw[i] - mu) / sqrt(va) * knw[i] + knb[i]);
    }
    // pools (all-valid, first=0)
    int npools = (S + IX_KPOOL - 1) / IX_KPOOL;
    std::vector<int> pidx((size_t)npools * IX_KPOOL);
    std::vector<char> gv((size_t)npools * IX_KPOOL), pvalid(npools);
    for (int p = 0; p < npools; p++) {
        bool all = true;
        for (int e = 0; e < IX_KPOOL; e++) {
            int pi = p * IX_KPOOL + e;
            bool v = pi < S;
            gv[(size_t)p * IX_KPOOL + e] = v;
            pidx[(size_t)p * IX_KPOOL + e] = v ? pi : -1;
            all = all && v;
        }
        pvalid[p] = all;
    }
    // compress: logits = gg + ape, softmax over 4, pkeys
    std::vector<float> pkeys((size_t)npools * IX_ID);
    for (int p = 0; p < npools; p++) {
        float lg[IX_KPOOL][IX_ID];
        for (int e = 0; e < IX_KPOOL; e++) {
            int pi = pidx[(size_t)p * IX_KPOOL + e];
            for (int i = 0; i < IX_ID; i++)
                lg[e][i] = gv[(size_t)p * IX_KPOOL + e]
                               ? gsc[(size_t)pi * IX_ID + i] + ape[(size_t)e * IX_ID + i]
                               : -INFINITY;
        }
        for (int i = 0; i < IX_ID; i++) {
            float mx = lg[0][i];
            for (int e = 1; e < IX_KPOOL; e++)
                if (lg[e][i] > mx) mx = lg[e][i];
            float pr[IX_KPOOL], se = 0;
            if (!isfinite(mx)) {
                for (int e = 0; e < IX_KPOOL; e++) pr[e] = 0;  // nan_to_num path
            } else {
                for (int e = 0; e < IX_KPOOL; e++) {
                    pr[e] = expf(lg[e][i] - mx);
                    se += pr[e];
                }
                for (int e = 0; e < IX_KPOOL; e++) pr[e] /= se;
            }
            float acc = 0;
            for (int e = 0; e < IX_KPOOL; e++) {
                int pi = pidx[(size_t)p * IX_KPOOL + e];
                float kv = (pi >= 0) ? keys[(size_t)pi * IX_ID + i] : 0;
                acc += pr[e] * kv;
            }
            pkeys[(size_t)p * IX_ID + i] = acc;
        }
    }
    // keep = pvalid (B=1)
    std::vector<int> kept;
    for (int p = 0; p < npools; p++)
        if (pvalid[p]) kept.push_back(p);
    int P = (int)kept.size();
    // scores = relu(q @ pkeys.T / sqrt(128)) (S,32,P)
    std::vector<float> scores((size_t)S * IX_IH * (P > 0 ? P : 1), 0);
    for (int s = 0; s < S; s++)
        for (int hh = 0; hh < IX_IH; hh++)
            for (int pp = 0; pp < P; pp++) {
                double acc = 0;
                for (int i = 0; i < IX_ID; i++)
                    acc += q[((size_t)s * IX_IH + hh) * IX_ID + i] *
                           pkeys[(size_t)kept[pp] * IX_ID + i];
                float v = (float)(acc / sqrt(128.0));
                scores[((size_t)s * IX_IH + hh) * P + pp] = v > 0 ? v : 0;
            }
    // weights + iscores (S,P)
    std::vector<float> isc((size_t)S * (P > 0 ? P : 1), -INFINITY);
    for (int s = 0; s < S; s++) {
        double w8[IX_IH];
        for (int hh = 0; hh < IX_IH; hh++) {
            double acc = 0;
            for (int j = 0; j < 4096; j++) acc += hs[(size_t)s * 4096 + j] * proj[(size_t)hh * 4096 + j];
            w8[hh] = acc / sqrt(32.0);
        }
        for (int pp = 0; pp < P; pp++) {
            double acc = 0;
            for (int hh = 0; hh < IX_IH; hh++) acc += w8[hh] * scores[((size_t)s * IX_IH + hh) * P + pp];
            isc[(size_t)s * P + pp] = (float)acc;
        }
    }
    // visibility: causal & valid; pend = pidx[...,-1]
    int selk = topk / IX_KPOOL;
    if (selk > P) selk = P;
    int KSEL = topk + IX_KPOOL - 1;
    // --- DECODE PATH below (fg_indexer_1q); prefill loop follows ---
    for (int s = 0; s < S; s++) {
        // vcand per kept pool
        bool vc[1024];
        for (int pp = 0; pp < P; pp++) {
            int kp = kept[pp];
            int pend = pidx[(size_t)kp * IX_KPOOL + IX_KPOOL - 1];
            if (pend < 0) pend = 0;
            vc[pp] = (pend <= s);  // causal & valid(all) & pvalid(kept)
        }
        // top-selk by isc among vcand (partial selection; ties arbitrary)
        int order[1024];
        for (int pp = 0; pp < P; pp++) order[pp] = pp;
        for (int a = 0; a < selk; a++) {
            int bi = a;
            for (int b = a + 1; b < P; b++) {
                float va = vc[order[b]] ? isc[(size_t)s * P + order[b]] : -INFINITY;
                float vb = vc[order[bi]] ? isc[(size_t)s * P + order[bi]] : -INFINITY;
                if (va > vb) bi = b;
            }
            int t = order[a];
            order[a] = order[bi];
            order[bi] = t;
        }
        int pos = 0;
        for (int a = 0; a < selk; a++) {
            int kp = kept[order[a]];
            bool sv = vc[order[a]];
            for (int e = 0; e < IX_KPOOL; e++)
                sel[(size_t)s * KSEL + pos++] = sv ? pidx[(size_t)kp * IX_KPOOL + e] : -1;
        }
        // tail: vc_all = s+1 (positions 0..s visible), tc, tstart=vc-tc
        int vcall = s + 1, tc = vcall % IX_KPOOL, tstart = vcall - tc;
        for (int e = 0; e < IX_KPOOL - 1; e++) {
            int tidx = tstart + e;
            bool ok = (e < tc) && (tidx < S) && (tidx <= s);
            sel[(size_t)s * KSEL + pos++] = ok ? tidx : -1;
        }
        while (pos < KSEL) sel[(size_t)s * KSEL + pos++] = -1;
    }
}

// Single-query decode selection: query = last prefix position (s = S-1)
// over cached keys/gsc. Must match fg_indexer's row S-1 EXACTLY (sets).
static void fg_indexer_1q(const float* q_new, const float* h_new, const float* keys_c,
                          const float* gsc_c, const float* proj, const float* ape, int S, int topk,
                          int32_t* sel) {
    int npools = (S + IX_KPOOL - 1) / IX_KPOOL;
    int pidx[256 * IX_KPOOL];
    bool gv[256 * IX_KPOOL], pvalid[256];
    for (int p = 0; p < npools; p++) {
        bool all = true;
        for (int e = 0; e < IX_KPOOL; e++) {
            int pi = p * IX_KPOOL + e;
            bool v = pi < S;
            gv[p * IX_KPOOL + e] = v;
            pidx[p * IX_KPOOL + e] = v ? pi : -1;
            all = all && v;
        }
        pvalid[p] = all;
    }
    float pkeys[256 * IX_ID];
    for (int p = 0; p < npools; p++) {
        float lg[IX_KPOOL][IX_ID];
        for (int e = 0; e < IX_KPOOL; e++) {
            int pi = pidx[p * IX_KPOOL + e];
            for (int i = 0; i < IX_ID; i++)
                lg[e][i] = gv[p * IX_KPOOL + e]
                               ? gsc_c[(size_t)pi * IX_ID + i] + ape[(size_t)e * IX_ID + i]
                               : -INFINITY;
        }
        for (int i = 0; i < IX_ID; i++) {
            float mx = lg[0][i];
            for (int e = 1; e < IX_KPOOL; e++)
                if (lg[e][i] > mx) mx = lg[e][i];
            float pr[IX_KPOOL], se = 0;
            if (!isfinite(mx)) {
                for (int e = 0; e < IX_KPOOL; e++) pr[e] = 0;
            } else {
                for (int e = 0; e < IX_KPOOL; e++) {
                    pr[e] = expf(lg[e][i] - mx);
                    se += pr[e];
                }
                for (int e = 0; e < IX_KPOOL; e++) pr[e] /= se;
            }
            float acc = 0;
            for (int e = 0; e < IX_KPOOL; e++) {
                int pi = pidx[p * IX_KPOOL + e];
                float kv = (pi >= 0) ? keys_c[(size_t)pi * IX_ID + i] : 0;
                acc += pr[e] * kv;
            }
            pkeys[(size_t)p * IX_ID + i] = acc;
        }
    }
    int kept[256], P = 0;
    for (int p = 0; p < npools; p++)
        if (pvalid[p]) kept[P++] = p;
    float scores[IX_IH * 256];
    for (int hh = 0; hh < IX_IH; hh++)
        for (int pp = 0; pp < P; pp++) {
            double acc = 0;
            for (int i = 0; i < IX_ID; i++)
                acc += q_new[(size_t)hh * IX_ID + i] * pkeys[(size_t)kept[pp] * IX_ID + i];
            float v = (float)(acc / sqrt(128.0));
            scores[(size_t)hh * P + pp] = v > 0 ? v : 0;
        }
    double w8[IX_IH];
    for (int hh = 0; hh < IX_IH; hh++) {
        double acc = 0;
        for (int j = 0; j < 4096; j++) acc += h_new[j] * proj[(size_t)hh * 4096 + j];
        w8[hh] = acc / sqrt(32.0);
    }
    float isc[256];
    for (int pp = 0; pp < P; pp++) {
        double acc = 0;
        for (int hh = 0; hh < IX_IH; hh++) acc += w8[hh] * scores[(size_t)hh * P + pp];
        isc[pp] = (float)acc;
    }
    int s = S - 1;
    bool vc[256];
    for (int pp = 0; pp < P; pp++) {
        int kp = kept[pp];
        int pend = pidx[kp * IX_KPOOL + IX_KPOOL - 1];
        if (pend < 0) pend = 0;
        vc[pp] = (pend <= s);
    }
    int order[256];
    for (int pp = 0; pp < P; pp++) order[pp] = pp;
    int selk = topk / IX_KPOOL;
    if (selk > P) selk = P;
    for (int a = 0; a < selk; a++) {
        int bi = a;
        for (int b = a + 1; b < P; b++) {
            float va = vc[order[b]] ? isc[order[b]] : -INFINITY;
            float vb = vc[order[bi]] ? isc[order[bi]] : -INFINITY;
            if (va > vb) bi = b;
        }
        int t = order[a];
        order[a] = order[bi];
        order[bi] = t;
    }
    int KSEL = topk + IX_KPOOL - 1;
    int pos = 0;
    for (int a = 0; a < selk; a++) {
        int kp = kept[order[a]];
        bool sv = vc[order[a]];
        for (int e = 0; e < IX_KPOOL; e++) sel[pos++] = sv ? pidx[kp * IX_KPOOL + e] : -1;
    }
    int vcall = s + 1, tc = vcall % IX_KPOOL, tstart = vcall - tc;
    for (int e = 0; e < IX_KPOOL - 1; e++) {
        int tidx = tstart + e;
        bool ok = (e < tc) && (tidx < S) && (tidx <= s);
        sel[pos++] = ok ? tidx : -1;
    }
    while (pos < KSEL) sel[pos++] = -1;
}
