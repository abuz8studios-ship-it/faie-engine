# DeepSeek-V4.1-Flash-1017 tensor map (engine/ds41/tensor_map.py, 2026-11-03)
Master `G:\Models\DeepSeek-V4.1-Flash-1017`: 96085 tensors, 475.24 GiB, 48 shards. Shapes checked against the config (`ds41_config.expected_shapes`): **95819 / 95819 expected tensors present, 0 shape/dtype mismatches, 0 unexpected (non-vision), 0 missing.**

| role | tensors | GiB | dtypes (GiB) |
|---|---|---|---|
| routed_experts | 92160 | 268.95 | I8 253.12, F8_E8M0 15.82 |
| engram_table | 4 | 188.83 | F8_E4M3 183.11, F8_E8M0 5.72 |
| mtp_experts | 2304 | 6.72 | I8 6.33, F8_E8M0 0.40 |
| attention | 559 | 5.08 | F8_E4M3 5.07, F8_E8M0 0.00, BF16 0.00, F32 0.00 |
| embed_head | 2 | 2.47 | BF16 2.47 |
| shared_expert | 258 | 1.42 | F8_E4M3 1.42, F8_E8M0 0.00 |
| vision | 266 | 0.90 | BF16 0.90 |
| engram_proj | 8 | 0.29 | F8_E4M3 0.29, F8_E8M0 0.00, BF16 0.00 |
| mtp_dspark | 5 | 0.20 | BF16 0.12, F8_E4M3 0.07, F8_E8M0 0.00 |
| hyper_connection | 258 | 0.16 | F32 0.16 |
| router | 129 | 0.15 | BF16 0.15, F32 0.00 |
| indexer | 32 | 0.04 | F8_E4M3 0.04, BF16 0.00, F8_E8M0 0.00 |
| compressor | 11 | 0.03 | BF16 0.03 |
| norm | 89 | 0.00 | BF16 0.00 |

## One block (layer 2: kv + index source, compress ratio 2), every tensor

| tensor | dtype | shape | bytes |
|---|---|---|---|
| `layers.2.attn.attn_sink` | F32 | [64] | 256 |
| `layers.2.attn.compressor.norm.weight` | BF16 | [512] | 1,024 |
| `layers.2.attn.compressor.wgate.weight` | BF16 | [512, 5120] | 5,242,880 |
| `layers.2.attn.compressor.wkv.weight` | BF16 | [512, 5120] | 5,242,880 |
| `layers.2.attn.indexer.k_norm.weight` | BF16 | [128] | 256 |
| `layers.2.attn.indexer.weights_proj.weight` | BF16 | [32, 5120] | 327,680 |
| `layers.2.attn.indexer.wk.weight` | BF16 | [128, 512] | 131,072 |
| `layers.2.attn.indexer.wq_b.scale` | F8_E8M0 | [128, 40] | 5,120 |
| `layers.2.attn.indexer.wq_b.weight` | F8_E4M3 | [4096, 1280] | 5,242,880 |
| `layers.2.attn.kv_norm.weight` | BF16 | [512] | 1,024 |
| `layers.2.attn.q_norm.weight` | BF16 | [1280] | 2,560 |
| `layers.2.attn.wkv.scale` | F8_E8M0 | [16, 160] | 2,560 |
| `layers.2.attn.wkv.weight` | F8_E4M3 | [512, 5120] | 2,621,440 |
| `layers.2.attn.wo_a.scale` | F8_E8M0 | [256, 128] | 32,768 |
| `layers.2.attn.wo_a.weight` | F8_E4M3 | [8192, 4096] | 33,554,432 |
| `layers.2.attn.wo_b.scale` | F8_E8M0 | [160, 256] | 40,960 |
| `layers.2.attn.wo_b.weight` | F8_E4M3 | [5120, 8192] | 41,943,040 |
| `layers.2.attn.wq_a.scale` | F8_E8M0 | [40, 160] | 6,400 |
| `layers.2.attn.wq_a.weight` | F8_E4M3 | [1280, 5120] | 6,553,600 |
| `layers.2.attn.wq_b.scale` | F8_E8M0 | [1024, 40] | 40,960 |
| `layers.2.attn.wq_b.weight` | F8_E4M3 | [32768, 1280] | 41,943,040 |
| `layers.2.attn_norm.weight` | BF16 | [5120] | 10,240 |
| `layers.2.ffn.gate.bias` | F32 | [384] | 1,536 |
| `layers.2.ffn.gate.bias_vl` | F32 | [384] | 1,536 |
| `layers.2.ffn.gate.weight` | BF16 | [384, 5120] | 3,932,160 |
| `layers.2.ffn.shared_experts.w1.scale` | F8_E8M0 | [72, 160] | 11,520 |
| `layers.2.ffn.shared_experts.w1.weight` | F8_E4M3 | [2304, 5120] | 11,796,480 |
| `layers.2.ffn.shared_experts.w2.scale` | F8_E8M0 | [160, 72] | 11,520 |
| `layers.2.ffn.shared_experts.w2.weight` | F8_E4M3 | [5120, 2304] | 11,796,480 |
| `layers.2.ffn.shared_experts.w3.scale` | F8_E8M0 | [72, 160] | 11,520 |
| `layers.2.ffn.shared_experts.w3.weight` | F8_E4M3 | [2304, 5120] | 11,796,480 |
| `layers.2.ffn_norm.weight` | BF16 | [5120] | 10,240 |
| `layers.2.hc_attn_base` | F32 | [24] | 96 |
| `layers.2.hc_attn_fn` | F32 | [24, 20480] | 1,966,080 |
| `layers.2.hc_attn_scale` | F32 | [3] | 12 |
| `layers.2.hc_ffn_base` | F32 | [24] | 96 |
| `layers.2.hc_ffn_fn` | F32 | [24, 20480] | 1,966,080 |
| `layers.2.hc_ffn_scale` | F32 | [3] | 12 |
| `layers.2.ffn.experts.{0..383}.*` (one expert shown) | | | |
| `layers.2.ffn.experts.0.w1.scale` | F8_E8M0 | [2304, 160] | 368,640 |
| `layers.2.ffn.experts.0.w1.weight` | I8 | [2304, 2560] | 5,898,240 |
| `layers.2.ffn.experts.0.w2.scale` | F8_E8M0 | [5120, 72] | 368,640 |
| `layers.2.ffn.experts.0.w2.weight` | I8 | [5120, 1152] | 5,898,240 |
| `layers.2.ffn.experts.0.w3.scale` | F8_E8M0 | [2304, 160] | 368,640 |
| `layers.2.ffn.experts.0.w3.weight` | I8 | [2304, 2560] | 5,898,240 |

## Layer roles from the config

| layer | compress ratio | kv source | index source | engram | candidate source |
|---|---|---|---|---|---|
| 0 | 0 |  |  |  |  |
| 1 | 0 |  |  | yes |  |
| 2 | 2 | yes | yes |  |  |
| 3 | 2 |  |  |  |  |
| 4 | 2 |  |  |  |  |
| 5 | 2 |  |  |  |  |
| 6 | 2 |  |  |  |  |
| 7 | 2 |  |  |  |  |
| 8 | 2 | yes | yes |  |  |
| 9 | 2 |  |  |  |  |
| 10 | 2 |  |  |  |  |
| 11 | 2 |  |  |  |  |
| 12 | 2 |  |  |  |  |
| 13 | 2 |  |  |  |  |
| 14 | 2 | yes | yes | yes |  |
| 15 | 2 |  |  |  |  |
| 16 | 2 |  |  |  |  |
| 17 | 2 |  |  |  |  |
| 18 | 2 |  |  |  |  |
| 19 | 2 |  |  |  |  |
| 20 | 1 | yes | yes |  | yes |
| 21 | 1 |  |  |  |  |
| 22 | 1 |  |  |  |  |
| 23 | 1 |  |  |  |  |
| 24 | 1 |  | yes |  |  |
| 25 | 1 |  |  |  |  |
| 26 | 1 |  |  |  |  |
| 27 | 1 |  |  |  |  |
| 28 | 1 |  | yes |  |  |
| 29 | 1 |  |  |  |  |
| 30 | 1 |  |  |  |  |
| 31 | 1 |  |  |  |  |
| 32 | 1 |  | yes |  |  |
| 33 | 1 |  |  |  |  |
| 34 | 1 |  |  |  |  |
| 35 | 1 |  |  |  |  |
| 36 | 1 |  | yes |  |  |
| 37 | 1 |  |  |  |  |
| 38 | 1 |  |  |  |  |
| 39 | 1 |  |  |  |  |
