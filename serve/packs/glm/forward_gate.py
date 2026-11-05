"""S1 slice 9: FULL FORWARD PASS on real weights (torch vs numpy).

embed("Hi") -> 4 streams -> 45 decoder layers -> hc_head mean ->
final norm -> lm_head -> logits. Weights streamed per layer (load, run
both sides, free). Reference: Glm5NextTextModel.forward L1448-1511 +
Glm5NextForConditionalGeneration L2257-2258.

Gates: (a) no NaN/inf, torch-vs-numpy allclose atol=1e-3 on logits;
(b) top-1 token reported for the llama.cpp cross-check (temp-0 first
token for the same prompt — run separately, compare by hand).
Exit 0 = PASS on (a); (b) is reported evidence.
"""
import gc
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggufx import load_tensor
from block_gate import (t_block, n_block, load_layer, t_kda_block, n_kda_block,
                        t_mla_block, n_mla_block, t_dense, n_dense,
                        torch_moe, np_moe, D, N)

CFG = r"E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\upstream\config.json"
TOK = r"E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\upstream\tokenizer.json"


def main():
    t = json.load(open(CFG))["text_config"]
    nl = t["num_hidden_layers"]
    ltypes = t["layer_types"]
    mtypes = t["mlp_layer_types"]
    tok = json.load(open(TOK, encoding="utf-8"))
    vocab = {tok["model"]["vocab"][k]: k for k in tok["model"]["vocab"]}
    ids = [13041]  # "Hi" (verified below by decode)
    print("prompt ids:", ids, "decode:", repr("".join(vocab.get(i, "?") for i in ids)))
    assert "".join(vocab.get(i, "?") for i in ids).strip().lower() == "hi", "tokenizer check failed"

    emb = load_tensor("token_embd.weight")
    assert emb.shape == (154880, 4096), emb.shape
    final_norm = load_tensor("output_norm.weight")
    lm_head = load_tensor("output.weight")
    assert lm_head.shape == (154880, 4096), lm_head.shape

    hs = emb[np.array(ids)][None]  # (1, T, D)
    T = hs.shape[1]
    st_t = torch.from_numpy(np.repeat(hs[:, :, None, :], N, 2).copy())
    st_n = np.repeat(hs[:, :, None, :], N, 2).copy()
    t0 = time.time()
    for il in range(nl):
        lk = "kda" if ltypes[il] == "linear_attention" else "mla"
        mk = "dense" if mtypes[il] == "dense" else "moe"
        W = load_layer(il, lk, mk)
        Wt = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in W.items()}
        if lk == "kda":
            ta = lambda h: t_kda_block(h, Wt)
            na = lambda h: n_kda_block(h, W)
        else:
            ta = lambda h: t_mla_block(h, Wt)
            na = lambda h: n_mla_block(h, W)
        if mk == "dense":
            tm = lambda h: t_dense(h, Wt)
            nm = lambda h: n_dense(h, W)
        else:
            tm = lambda h: torch_moe(h.reshape(-1, D), Wt).view(1, T, D)
            nm = lambda h: np_moe(h.reshape(-1, D), W).reshape(1, T, D)
        with torch.no_grad():
            st_t = t_block(st_t, Wt, ta, tm)
        st_n = n_block(st_n, W, na, nm)
        del W, Wt
        gc.collect()
        if il in (0, 2, 3, 22, 44):
            d = np.abs(st_t.numpy() - st_n).max()
            print(f"layer {il:2d} ({lk}+{mk}): streams std={st_t.numpy().std():.4f} "
                  f"max|torch-np|={d:.2e} [{time.time()-t0:.0f}s]", flush=True)
    # head: mean streams -> final norm -> lm_head
    ht = st_t.numpy().mean(2)
    hn = st_n.mean(2)
    ht = ht / np.sqrt((ht.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-5) * final_norm
    hn = hn / np.sqrt((hn.astype(np.float64) ** 2).mean(-1, keepdims=True) + 1e-5) * final_norm
    lt = (ht @ lm_head.T).astype(np.float32)
    ln = (hn @ lm_head.T).astype(np.float32)
    assert np.isfinite(lt).all() and np.isfinite(ln).all(), "NaN/inf in logits"
    d = np.abs(lt - ln).max()
    top1 = int(lt[0, -1].argmax())
    print(f"logits: max|torch-np|={d:.2e} std={lt.std():.3f}", flush=True)
    top5 = [(int(i), round(float(lt[0, -1, i]), 1)) for i in lt[0, -1].argsort()[-5:][::-1]]
    print(f"top-1 id={top1} logit={lt[0, -1, top1]:.2f}", flush=True)
    print(f"top-5 ids={top5}", flush=True)
    print(f"total time {time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "forward_top1.json"), "w") as f:
        json.dump({"top1": top1, "top5": top5,
                   "cross_check_target": 154822,
                   "max_torch_np": float(d)}, f)
    ok = bool(d < 1e-3)
    print("GATE:", "PASS — full forward agrees" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
