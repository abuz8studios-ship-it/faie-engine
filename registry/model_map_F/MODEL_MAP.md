# FAIE model map

Generated 2026-11-09 04:03 by tools/model_map.py in 782 s. Roots: F:\. 88680 folders walked, 0 unreadable, 0 cloud-only files skipped.
llama.cpp door architectures read from: E:\ABU\FAIE2\engine\core\third_party\llama.cpp\src\llama-arch.cpp (153)

**260 models, 1356.3 GB.** By role: training-checkpoint 99 (41 GB), llm 84 (1225 GB), audio 38 (3 GB), lora 28 (14 GB), vlm 4 (65 GB), embedding 2 (1 GB), mmproj 2 (3 GB), unknown 2 (1 GB), drafter 1 (6 GB)

FAIE status of text brains: no-engine 86, arch-known 3, planned 2

## Loaded right now

GPUs: nvidia-smi not available

GPU memory by process (>0.3 GB):


No model file is named in any running process command line or config.

## Text brains (llm / vlm / drafter / embedding)

| id | role | arch | params B | GB | shards | runnable | FAIE | quant FAIE lacks | live | path |
|---|---|---|---|---|---|---|---|---|---|---|
| glm-5.2-ream | llm | glm-dsa | 380.93 | 146.9 |  | FAIE door (llama.cpp) | arch-known |  |  | F:\SUPERAHMAD\GLM52_FACTOR |
| glm-5.2-ream-2 | llm | glm-dsa | 380.93 | 67.0 |  | FAIE door (llama.cpp) | arch-known |  |  | F:\SUPERAHMAD\GLM52_FACTOR |
| ornith-9b-mtp-kl | drafter | qwen35 | 9.197 | 5.8 |  | FAIE door (llama.cpp) | arch-known |  |  | F:\SUPERAHMAD\models-2026-08-16\ornith-1.0-9b-mtp-draft |
| qwen-agentworld-35b-a3b | llm | qwen35moe | 34.661 | 22.1 |  | FAIE door (llama.cpp) | planned |  |  | F:\SUPERAHMAD\models-2026-08-16\qwen-agentworld-35b-a3b |
| ornith-1.0-35b | llm | qwen35moe | 34.661 | 21.2 |  | FAIE door (llama.cpp) | planned |  |  | F:\SUPERAHMAD\models-2026-08-16\ornith-1.0-35b |
| nvidia-nemotron-3-nano-omni-30b-a3b-reasoning | llm | nemotron_h_moe | 31.578 | 23.9 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\models-2026-08-16\nemotron-omni |
| qwen3-coder-30b-a3b-instruct | llm | qwen3moe | 30.532 | 18.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\models-2026-08-16\qwen3-coder |
| merged-16bit-3 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run7b_a10_gentle\merged_16bit |
| merged-16bit-6 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run7_a10\merged_16bit |
| merged-16bit-9 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run2a\merged_16bit |
| merged-16bit-12 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\merged_16bit |
| merged-16bit-15 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\merged_16bit |
| merged-16bit-16 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\merged_16bit |
| merged-16bit-18 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run5_a9_sft\merged_16bit |
| merged-16bit-20 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\smoke_fanar\merged_16bit |
| soup50-merged-16bit | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\soup50_merged_16bit |
| rl3f-merged-16bit | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\rl3f_merged_16bit |
| rl1f-merged-16bit | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\rl1f_merged_16bit |
| merged-16bit-28 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\merged_16bit |
| merged-16bit-33 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl3\merged_16bit |
| merged-16bit-34 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl1\merged_16bit |
| merged-16bit-47 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\train\run8_weakroots\merged_16bit |
| merged-16bit-55 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\archive\AHMAD-1-2026-10-13\rl3f\merged_16bit |
| merged-16bit-57 | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | F:\archive\AHMAD-1-2026-10-13\rl1f\merged_16bit |
| merged-16bit | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run7b_a10_gentle\gguf |
| merged-16bit-4 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run7_a10\gguf |
| merged-16bit-7 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run2a\gguf |
| merged-16bit-10 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\gguf |
| merged-16bit-13 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\gguf |
| merged-16bit-24 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\soup_g2f_run6\gguf |
| merged-16bit-32 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g2f_math\gguf |
| merged-16bit-37 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g2f_sft\gguf |
| merged-16bit-38 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g2f_rl\gguf |
| merged-16bit-41 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run6_math_grpo\gguf |
| merged-16bit-42 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run5_a9_sft\gguf |
| merged-16bit-43 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run4_a8_quran\gguf |
| merged-16bit-44 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run3_weak\gguf |
| merged-16bit-45 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\train\run8_weakroots\gguf |
| merged-16bit-48 | llm | gemma2 | 8.784 | 17.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\tmp_quant |
| fanar-2-oryx-ivu | vlm | qwen2_5_vl | 8.292 | 16.6 | 4/4 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\Fanar-2-Oryx-IVU |
| merged-16bit-22 | vlm | gemma4 | 7.996 | 16.0 |  | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke2\merged_16bit |
| merged-16bit-23 | vlm | gemma4 | 7.996 | 16.0 |  | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke\merged_16bit |
| gemma-4-e4b-it | vlm | gemma4 | 7.996 | 16.0 |  | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\gemma-4-E4B-it |
| qadir-v2-humble-hf-2 | llm | qwen2 | 7.616 | 15.2 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\native_brain\models\qadir_v2_humble |
| qadir-v1-c-hf | llm | qwen2 | 7.616 | 15.2 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\native_brain\models\qadir_v1 |
| merged-16bit-39 | llm | qwen2vl | 7.616 | 15.2 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\oryx_base\gguf |
| qadir-v1-hf-2 | llm | qwen2 | 7.616 | 15.2 |  | convert to GGUF first | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_merged\qadir_v1_hf |
| qwen25-7b-1m-hf | llm | qwen2 | 7.616 | 15.2 | 4/4 | convert to GGUF first | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\native_brain\models\qwen25_7b_1m_hf |
| qadir-v2-humble-hf-3 | llm | qwen2 | 7.616 | 15.2 | 4/4 | convert to GGUF first | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v2_humble_hf |
| merged-16bit-40 | llm | gemma4 | 7.518 | 15.1 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_base\gguf |
| merged-16bit-25 | llm | gemma4 | 7.518 | 15.1 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_ta\gguf |
| merged-16bit-26 | llm | gemma4 | 7.518 | 15.1 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_morph\gguf |
| merged-16bit-27 | llm | gemma4 | 7.518 | 15.1 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_math\gguf |
| merged-16bit-35 | llm | gemma4 | 7.518 | 15.1 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_sft1\gguf |
| merged-16bit-36 | llm | gemma4 | 7.518 | 15.1 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_rl\gguf |
| qwen25-7b-1m-hf-2 | llm | qwen2 | 7.616 | 8.1 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\native_brain\models\qwen25_7b_1m |
| qadir-v1-plus-hf | llm | qwen2 | 7.616 | 8.1 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\native_brain\models\qadir_v1 |
| qadir-v1-hf | llm | qwen2 | 7.616 | 8.1 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\native_brain\models\qadir_v1 |
| merged-16bit-21 | llm | qwen3 | 4.022 | 8.0 | 2/2 | convert to GGUF first | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\smoke\merged_16bit |
| qadir-v1-c-hf-3 | llm | qwen2 | 7.616 | 8.0 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\abuz8_agent_os\core_lib\native_brain\models\qadir_v1 |
| merged-16bit-31 | llm | gemma2 | 8.784 | 7.2 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\gguf |
| merged-16bit-2 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run7b_a10_gentle\gguf |
| merged-16bit-5 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run7_a10\gguf |
| merged-16bit-8 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run2a\gguf |
| merged-16bit-11 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\gguf |
| merged-16bit-14 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\gguf |
| merged-16bit-17 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\gguf |
| merged-16bit-19 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run5_a9_sft\gguf |
| merged-16bit-30 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\gguf |
| merged-16bit-46 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\train\run8_weakroots\gguf |
| merged-16bit-56 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\archive\AHMAD-1-2026-10-13\rl3f\gguf |
| merged-16bit-58 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\archive\AHMAD-1-2026-10-13\rl1f\gguf |
| merged-16bit-29 | llm | gemma2 | 8.784 | 5.4 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\gguf |
| gemma-4-e4b-it-2 | llm | gemma4 | 7.518 | 5.0 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\2026-10-08_cleanup\C_AppData\ABUZ8 OS Portable\ABUZ8 OS\resources\brain |
| qadir-v2-humble-hf | llm | qwen2 | 7.616 | 4.7 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\native_brain\models\qadir_v2_humble |
| qadir-v1-c-hf-2 | llm | qwen2 | 7.616 | 4.7 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\native_brain\models\qadir_v1 |
| merged-16bit-49 | llm | gemma2 | 8.784 | 4.4 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\tmp_quant |
| merged-16bit-51 | llm | gemma2 | 8.784 | 4.1 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\tmp_quant |
| merged-16bit-54 | llm | gemma2 | 8.784 | 4.0 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\tmp_quant |
| merged-16bit-52 | llm | gemma2 | 8.784 | 4.0 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\tmp_quant |
| merged-16bit-53 | llm | gemma2 | 8.784 | 4.0 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\tmp_quant |
| merged-16bit-50 | llm | gemma2 | 8.784 | 4.0 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\SUPERAHMAD\tmp_quant |
| 050bde4404c96639b75d458c56dcc9d38134cb9e | llm | lfm2 | 2.703 | 1.6 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\native_brain\models\liquid |
| qwen3-tts-12hz-0.6b-base | llm | qwen3-tts | 0.915 | 1.0 |  | nothing (llama.cpp lacks arch) | no-engine |  |  | F:\voice\qwentts.cpp\models |
| qwen3-tts-12hz-0.6b-custom-voice | llm | qwen3-tts | 0.906 | 1.0 |  | nothing (llama.cpp lacks arch) | no-engine |  |  | F:\voice\qwentts.cpp\models |
| 4cd563d5a96af9e7c738b76cd89a0a200db7608f | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\native_brain\models\liquid |
| qwen3-tts-tokenizer-12hz | llm | qwen3-tts-tokenizer | 0.162 | 0.3 |  | nothing (llama.cpp lacks arch) | no-engine |  |  | F:\voice\qwentts.cpp\models |
| nomic-embed-text-v1.5 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\brain |
| nomic-embed-text-v1.5-2 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\brain |
| lfm2.5-350m | llm | lfm2 | 0.354 | 0.2 |  | FAIE door (llama.cpp) | no-engine |  |  | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\brain |
| phonon-31m-en | llm | ? | 0.041 | 0.1 |  | convert to GGUF first | no-engine |  |  | F:\voice\phonon\phonon-31m-en |

## Architectures: what FAIE has and what it still needs

Components = normalized tensor names (layer numbers as #) that appear in this architecture and in no architecture FAIE already serves in the same format. They are the kernels and wiring to add.

FAIE-proven GGUF quant types: 

| arch | fmt | models | GB | FAIE | door | quant FAIE lacks | signature | components FAIE does not have yet |
|---|---|---|---|---|---|---|---|---|
| glm-dsa | gguf | 2 | 213.9 | arch-known | yes |  | moe shared-expert mla indexer | blk.#.attn_k_b, blk.#.attn_kv_a_mqa, blk.#.attn_kv_a_norm, blk.#.attn_norm, blk.#.attn_output, blk.#.attn_q_a, blk.#.attn_q_a_norm, blk.#.attn_q_b, blk.#.attn_v_b, blk.#.exp_probs_b.bias, blk.#.ffn_down, blk.#.ffn_down_exps, blk.#.ffn_down_shexp, blk.#.ffn_gate ... +12 |
| qwen35 | gguf | 1 | 5.8 | arch-known | yes |  | ssm short-conv mtp/nextn | blk.#.attn_gate, blk.#.attn_k, blk.#.attn_k_norm, blk.#.attn_norm, blk.#.attn_output, blk.#.attn_q, blk.#.attn_q_norm, blk.#.attn_qkv, blk.#.attn_v, blk.#.ffn_down, blk.#.ffn_gate, blk.#.ffn_up, blk.#.nextn.eh_proj, blk.#.nextn.enorm ... +10 |
| qwen35moe | gguf | 2 | 43.3 | planned | yes |  | moe shared-expert ssm short-conv | blk.#.attn_gate, blk.#.attn_k, blk.#.attn_k_norm, blk.#.attn_norm, blk.#.attn_output, blk.#.attn_q, blk.#.attn_q_norm, blk.#.attn_qkv, blk.#.attn_v, blk.#.ffn_down_exps, blk.#.ffn_down_shexp, blk.#.ffn_gate_exps, blk.#.ffn_gate_inp, blk.#.ffn_gate_inp_shexp ... +11 |
| gemma2 | gguf | 34 | 369.5 | no-engine | yes |  | sliding-window | blk.#.attn_k, blk.#.attn_norm, blk.#.attn_output, blk.#.attn_q, blk.#.attn_v, blk.#.ffn_down, blk.#.ffn_gate, blk.#.ffn_norm, blk.#.ffn_up, blk.#.post_attention_norm, blk.#.post_ffw_norm |
| gemma2 | hf | 17 | 314.3 | no-engine | needs GGUF |  |  | lm_head, model.embed_tokens, model.layers.#.input_layernorm, model.layers.#.mlp.down_proj, model.layers.#.mlp.gate_proj, model.layers.#.mlp.up_proj, model.layers.#.post_attention_layernorm, model.layers.#.post_feedforward_layernorm, model.layers.#.pre_feedforward_layernorm, model.layers.#.self_attn.k_proj, model.layers.#.self_attn.o_proj, model.layers.#.self_attn.q_proj, model.layers.#.self_attn.v_proj, model.norm |
| gemma4 | gguf | 7 | 95.3 | no-engine | yes |  | per-layer-emb sliding-window | blk.#.attn_k, blk.#.attn_k_norm, blk.#.attn_norm, blk.#.attn_output, blk.#.attn_q, blk.#.attn_q_norm, blk.#.attn_v, blk.#.ffn_down, blk.#.ffn_gate, blk.#.ffn_norm, blk.#.ffn_up, blk.#.inp_gate, blk.#.layer_output_scale, blk.#.post_attention_norm ... +7 |
| qwen2 | gguf | 8 | 72.2 | no-engine | yes |  |  | blk.#.attn_k, blk.#.attn_k.bias, blk.#.attn_norm, blk.#.attn_output, blk.#.attn_q, blk.#.attn_q.bias, blk.#.attn_v, blk.#.attn_v.bias, blk.#.ffn_down, blk.#.ffn_gate, blk.#.ffn_norm, blk.#.ffn_up |
| gemma4 | hf | 3 | 48.0 | no-engine | needs GGUF |  | short-conv per-layer-emb vision-in-file | model.audio_tower.layers.#.feed_forward1.ffw_layer_1.input_max, model.audio_tower.layers.#.feed_forward1.ffw_layer_1.input_min, model.audio_tower.layers.#.feed_forward1.ffw_layer_1.linear, model.audio_tower.layers.#.feed_forward1.ffw_layer_1.output_max, model.audio_tower.layers.#.feed_forward1.ffw_layer_1.output_min, model.audio_tower.layers.#.feed_forward1.ffw_layer_2.input_max, model.audio_tower.layers.#.feed_forward1.ffw_layer_2.input_min, model.audio_tower.layers.#.feed_forward1.ffw_layer_2.linear, model.audio_tower.layers.#.feed_forward1.ffw_layer_2.output_max, model.audio_tower.layers.#.feed_forward1.ffw_layer_2.output_min, model.audio_tower.layers.#.feed_forward1.post_layer_norm, model.audio_tower.layers.#.feed_forward1.pre_layer_norm, model.audio_tower.layers.#.feed_forward2.ffw_layer_1.input_max, model.audio_tower.layers.#.feed_forward2.ffw_layer_1.input_min ... +122 |
| qwen2 | hf | 3 | 45.7 | no-engine | needs GGUF |  |  | lm_head, model.embed_tokens, model.layers.#.input_layernorm, model.layers.#.mlp.down_proj, model.layers.#.mlp.gate_proj, model.layers.#.mlp.up_proj, model.layers.#.post_attention_layernorm, model.layers.#.self_attn.k_proj, model.layers.#.self_attn.k_proj.bias, model.layers.#.self_attn.o_proj, model.layers.#.self_attn.q_proj, model.layers.#.self_attn.q_proj.bias, model.layers.#.self_attn.v_proj, model.layers.#.self_attn.v_proj.bias ... +1 |
| nemotron_h_moe | gguf | 1 | 23.9 | no-engine | yes |  | moe shared-expert ssm short-conv | blk.#.attn_k, blk.#.attn_norm, blk.#.attn_output, blk.#.attn_q, blk.#.attn_v, blk.#.exp_probs_b.bias, blk.#.ffn_down_exps, blk.#.ffn_down_shexp, blk.#.ffn_gate_inp, blk.#.ffn_up_exps, blk.#.ffn_up_shexp, blk.#.ssm_a, blk.#.ssm_conv1d, blk.#.ssm_conv1d.bias ... +5 |
| qwen3moe | gguf | 1 | 18.6 | no-engine | yes |  | moe | blk.#.attn_k, blk.#.attn_k_norm, blk.#.attn_norm, blk.#.attn_output, blk.#.attn_q, blk.#.attn_q_norm, blk.#.attn_v, blk.#.ffn_down_exps, blk.#.ffn_gate_exps, blk.#.ffn_gate_inp, blk.#.ffn_norm, blk.#.ffn_up_exps |
| qwen2_5_vl | hf | 1 | 16.6 | no-engine | needs GGUF |  | vision-in-file | lm_head, model.embed_tokens, model.layers.#.input_layernorm, model.layers.#.mlp.down_proj, model.layers.#.mlp.gate_proj, model.layers.#.mlp.up_proj, model.layers.#.post_attention_layernorm, model.layers.#.self_attn.k_proj, model.layers.#.self_attn.k_proj.bias, model.layers.#.self_attn.o_proj, model.layers.#.self_attn.q_proj, model.layers.#.self_attn.q_proj.bias, model.layers.#.self_attn.v_proj, model.layers.#.self_attn.v_proj.bias ... +17 |
| qwen2vl | gguf | 1 | 15.2 | no-engine | yes |  |  | blk.#.attn_k, blk.#.attn_k.bias, blk.#.attn_norm, blk.#.attn_output, blk.#.attn_q, blk.#.attn_q.bias, blk.#.attn_v, blk.#.attn_v.bias, blk.#.ffn_down, blk.#.ffn_gate, blk.#.ffn_norm, blk.#.ffn_up |
| qwen3 | hf | 1 | 8.0 | no-engine | needs GGUF |  |  | model.embed_tokens, model.layers.#.input_layernorm, model.layers.#.mlp.down_proj, model.layers.#.mlp.gate_proj, model.layers.#.mlp.up_proj, model.layers.#.post_attention_layernorm, model.layers.#.self_attn.k_norm, model.layers.#.self_attn.k_proj, model.layers.#.self_attn.o_proj, model.layers.#.self_attn.q_norm, model.layers.#.self_attn.q_proj, model.layers.#.self_attn.v_proj, model.norm |
| lfm2 | gguf | 3 | 2.6 | no-engine | yes |  | short-conv | blk.#.attn_k, blk.#.attn_k_norm, blk.#.attn_norm, blk.#.attn_output, blk.#.attn_q, blk.#.attn_q_norm, blk.#.attn_v, blk.#.ffn_down, blk.#.ffn_gate, blk.#.ffn_norm, blk.#.ffn_up, blk.#.shortconv.conv, blk.#.shortconv.in_proj, blk.#.shortconv.out_proj ... +1 |
| qwen3-tts | gguf | 2 | 2.0 | no-engine | no |  | short-conv | code_pred.blk.#.attn_k, code_pred.blk.#.attn_k_norm, code_pred.blk.#.attn_norm, code_pred.blk.#.attn_output, code_pred.blk.#.attn_q, code_pred.blk.#.attn_q_norm, code_pred.blk.#.attn_v, code_pred.blk.#.ffn_down, code_pred.blk.#.ffn_gate, code_pred.blk.#.ffn_norm, code_pred.blk.#.ffn_up, code_pred.codec_embd.#, code_pred.lm_head.#, code_pred.output_norm ... +39 |
| nomic-bert | gguf | 2 | 0.6 | no-engine | yes |  |  | blk.#.attn_output, blk.#.attn_output_norm, blk.#.attn_output_norm.bias, blk.#.attn_qkv, blk.#.ffn_down, blk.#.ffn_gate, blk.#.ffn_up, blk.#.layer_output_norm, blk.#.layer_output_norm.bias, token_embd_norm, token_embd_norm.bias, token_types |
| qwen3-tts-tokenizer | gguf | 1 | 0.3 | no-engine | no |  | short-conv sliding-window | tok_dec.dec.#.conv, tok_dec.dec.#.conv.bias, tok_dec.dec.#.conv_t, tok_dec.dec.#.conv_t.bias, tok_dec.dec.#.res.#.act1.alpha, tok_dec.dec.#.res.#.act1.beta, tok_dec.dec.#.res.#.act2.alpha, tok_dec.dec.#.res.#.act2.beta, tok_dec.dec.#.res.#.conv1, tok_dec.dec.#.res.#.conv1.bias, tok_dec.dec.#.res.#.conv2, tok_dec.dec.#.res.#.conv2.bias, tok_dec.dec.#.snake.alpha, tok_dec.dec.#.snake.beta ... +56 |

## Eyes and ears (mmproj, vision and audio encoders)

| name | role | arch / projector | GB | path |
|---|---|---|---|---|
| mmproj-BF16 | mmproj | clip nemotron_v2_vl | 1.59 | F:\SUPERAHMAD\models-2026-08-16\nemotron-omni |
| mmproj-F16 | mmproj | clip  | 0.99 | F:\ABU_ARCHIVE\2026-10-08_cleanup\C_AppData\ABUZ8 OS Portable\ABUZ8 OS\resources\brain |
| en_US-ryan-high | audio |   | 0.12 | F:\archive\abuz8-wp15-20261022-1425\abuz8-os\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | F:\archive\abuz8-wp15-20261022-1336\abuz8-os\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices |
| en_US-lessac-high | audio |   | 0.11 | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\tools\sherpa-onnx-tts\models\vits-piper-en_US-lessac-high |
| en_US-lessac-high | audio |   | 0.11 | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\tools\sherpa-onnx-tts\models\vits-piper-en_US-lessac-high |
| en_GB-alan-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1425\abuz8-os\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1425\abuz8-os\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1425\abuz8-os\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1336\abuz8-os\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1336\abuz8-os\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | F:\archive\abuz8-wp15-20261022-1336\abuz8-os\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices |

## Image, video, 3D and other models

| role | count | GB |
|---|---|---|
| training-checkpoint | 99 | 40.8 |
| lora | 28 | 13.5 |
| unknown | 2 | 0.8 |

Largest 30:

| name | role | GB | path |
|---|---|---|---|
| optimizer | training-checkpoint | 1.2 | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke2\checkpoint-8 |
| optimizer | training-checkpoint | 1.2 | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke\checkpoint-2 |
| optimizer | training-checkpoint | 1.1 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_smoke3\checkpoint-8 |
| adapter_model | lora | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\run7_a10\lora |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\run7_a10\checkpoint-252 |
| adapter_model | lora | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\run2a\lora |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\run2a\checkpoint-7032 |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\run2a\checkpoint-7000 |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\run2a\checkpoint-6500 |
| adapter_model | lora | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\lora |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\checkpoint-2344 |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\checkpoint-2000 |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\checkpoint-1500 |
| adapter_model | lora | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\initlora_test\lora |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\initlora_test\checkpoint-3 |
| adapter_model | lora | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\timing_cl\lora |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\timing_cl\checkpoint-12 |
| adapter_model | lora | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\lora |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\checkpoint-20 |
| adapter_model | lora | 0.9 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run5_a9_sft\lora |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run5_a9_sft\checkpoint-261 |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e1\checkpoint-500 |
| adapter_model | training-checkpoint | 0.9 | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e1\checkpoint-250 |
| GLM-5.2-REAP-504B-imatrix | unknown | 0.8 | F:\SUPERAHMAD\ABU_MODELS\GLM-5.2-504B-Code-GGUF |
| adapter_model | lora | 0.6 | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke2\lora |
| adapter_model | training-checkpoint | 0.6 | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke2\checkpoint-8 |
| adapter_model | lora | 0.6 | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke\lora |
| adapter_model | training-checkpoint | 0.6 | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke\checkpoint-2 |
| adapter_model | lora | 0.6 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_smoke3\lora |
| adapter_model | training-checkpoint | 0.6 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_smoke3\checkpoint-8 |

## Duplicates (same file names and bytes in more than one place)

33 groups, 745.3 GB in extra copies. Report only; deleting is Ahmad's call.

- **merged_16bit** 18.5 GB x17: F:\SUPERAHMAD\AHMAD-12\train\run7b_a10_gentle\merged_16bit | F:\SUPERAHMAD\AHMAD-12\train\run7_a10\merged_16bit | F:\SUPERAHMAD\AHMAD-12\train\run2a\merged_16bit | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\merged_16bit | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\merged_16bit | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\merged_16bit | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run5_a9_sft\merged_16bit | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\smoke_fanar\merged_16bit | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\soup50_merged_16bit | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\rl3f_merged_16bit | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\rl1f_merged_16bit | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\merged_16bit | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl3\merged_16bit | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl1\merged_16bit | F:\SUPERAHMAD\train\run8_weakroots\merged_16bit | F:\archive\AHMAD-1-2026-10-13\rl3f\merged_16bit | F:\archive\AHMAD-1-2026-10-13\rl1f\merged_16bit
- **superbrain1-f16** 17.6 GB x15: F:\SUPERAHMAD\AHMAD-12\train\run7b_a10_gentle\gguf | F:\SUPERAHMAD\AHMAD-12\train\run7_a10\gguf | F:\SUPERAHMAD\AHMAD-12\train\run2a\gguf | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\gguf | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\soup_g2f_run6\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g2f_math\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g2f_sft\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g2f_rl\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run6_math_grpo\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run5_a9_sft\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run4_a8_quran\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run3_weak\gguf | F:\SUPERAHMAD\train\run8_weakroots\gguf | F:\SUPERAHMAD\tmp_quant
- **superbrain1-q5_k_m** 6.3 GB x11: F:\SUPERAHMAD\AHMAD-12\train\run7b_a10_gentle\gguf | F:\SUPERAHMAD\AHMAD-12\train\run7_a10\gguf | F:\SUPERAHMAD\AHMAD-12\train\run2a\gguf | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\gguf | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\gguf | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\gguf | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run5_a9_sft\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\gguf | F:\SUPERAHMAD\train\run8_weakroots\gguf | F:\archive\AHMAD-1-2026-10-13\rl3f\gguf | F:\archive\AHMAD-1-2026-10-13\rl1f\gguf
- **superbrain1-f16** 15.1 GB x5: F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_ta\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_morph\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_math\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_sft1\gguf | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_rl\gguf
- **merged_16bit** 16.0 GB x3: F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke2\merged_16bit | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke\merged_16bit | F:\SUPERAHMAD\AHMAD-1-2026-10-12\gemma-4-E4B-it
- **adapter_model** 0.9 GB x20: F:\SUPERAHMAD\AHMAD-12\train\run7_a10\lora | F:\SUPERAHMAD\AHMAD-12\train\run7_a10\checkpoint-252 | F:\SUPERAHMAD\AHMAD-12\train\run2a\lora | F:\SUPERAHMAD\AHMAD-12\train\run2a\checkpoint-7032 | F:\SUPERAHMAD\AHMAD-12\train\run2a\checkpoint-7000 | F:\SUPERAHMAD\AHMAD-12\train\run2a\checkpoint-6500 | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\lora | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\checkpoint-2344 | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\checkpoint-2000 | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\checkpoint-1500 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\initlora_test\lora | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\initlora_test\checkpoint-3 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\timing_cl\lora | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\timing_cl\checkpoint-12 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\lora | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\checkpoint-20 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run5_a9_sft\lora | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run5_a9_sft\checkpoint-261 | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e1\checkpoint-500 | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e1\checkpoint-250
- **adapter_model** 0.4 GB x27: F:\SUPERAHMAD\AHMAD-12\train\run7b_a10_gentle\lora | F:\SUPERAHMAD\AHMAD-12\train\run7b_a10_gentle\checkpoint-126 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\grpo2_run\lora | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\grpo2_run\checkpoint-2 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\lora | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\checkpoint-400 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\checkpoint-300 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\checkpoint-200 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\checkpoint-100 | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\smoke_fanar\lora | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\smoke_fanar\checkpoint-2 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\lora | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\checkpoint-50 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\checkpoint-200 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\checkpoint-150 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\checkpoint-100 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl3\grpo\lora | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl3\grpo\checkpoint-200 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl3\grpo\checkpoint-100 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl1\grpo\lora | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl1\grpo\checkpoint-200 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl1\grpo\checkpoint-100 | F:\SUPERAHMAD\train\run8_weakroots\lora | F:\SUPERAHMAD\train\run8_weakroots\checkpoint-300 | F:\SUPERAHMAD\train\run8_weakroots\checkpoint-200 | F:\SUPERAHMAD\train\run8_weakroots\checkpoint-100 | F:\archive\AHMAD-1-2026-10-18\eos_tools_run\checkpoint-313
- **optimizer** 0.2 GB x15: F:\SUPERAHMAD\AHMAD-12\train\run7b_a10_gentle\checkpoint-126 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\grpo2_run\checkpoint-2 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\checkpoint-200 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\checkpoint-100 | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\smoke_fanar\checkpoint-2 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\checkpoint-50 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\checkpoint-200 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\checkpoint-150 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\run1_fanar\checkpoint-100 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl3\grpo\checkpoint-200 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl3\grpo\checkpoint-100 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl1\grpo\checkpoint-200 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\rl1\grpo\checkpoint-100 | F:\SUPERAHMAD\train\run8_weakroots\checkpoint-200 | F:\SUPERAHMAD\train\run8_weakroots\checkpoint-100
- **adapter_model** 0.6 GB x6: F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke2\lora | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke2\checkpoint-8 | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke\lora | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke\checkpoint-2 | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_smoke3\lora | F:\SUPERAHMAD\AHMAD-1-2026-10-12\g4_smoke3\checkpoint-8
- **adapter_model** 0.3 GB x9: F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools_f\final | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\iter_3\checkpoint-402 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\iter_2\checkpoint-297 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\iter_1\checkpoint-192 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\final.bak.iter1 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\final.bak.bad_iter3 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\final.bak.bad_iter1 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\final | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\checkpoint-176
- **optimizer** 0.4 GB x6: F:\SUPERAHMAD\AHMAD-12\train\run2a\checkpoint-6500 | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\checkpoint-2344 | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\checkpoint-2000 | F:\SUPERAHMAD\AHMAD-12\train\run2a_pilot\checkpoint-1500 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run5_a9_sft\checkpoint-261 | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e1\checkpoint-500
- **optimizer** 0.4 GB x5: F:\SUPERAHMAD\AHMAD-12\train\run7_a10\checkpoint-252 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\initlora_test\checkpoint-3 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\timing_cl\checkpoint-12 | F:\SUPERAHMAD\AHMAD-12\train\smoke_sft\checkpoint-20 | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e1\checkpoint-250
- **optimizer** 0.3 GB x6: F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\iter_3\checkpoint-402 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\iter_4\checkpoint-556 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\iter_2\checkpoint-297 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\iter_2\checkpoint-594 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\iter_1\checkpoint-384 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\checkpoint-264
- **optimizer** 1.2 GB x2: F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke2\checkpoint-8 | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\g4_smoke\checkpoint-2
- **en_US-ryan-high** 0.1 GB x6: F:\archive\abuz8-wp15-20261022-1425\abuz8-os\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\abuz8-os\attachments\piper\voices | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices
- **optimizer** 0.2 GB x4: F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v2_humility\checkpoint-51 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v2_humility\checkpoint-34 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_personality\checkpoint-60 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_personality\checkpoint-48
- **adapter_model** 0.2 GB x4: F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v2_humility\final | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v2_humility\checkpoint-34 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_personality\final | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_personality\checkpoint-48
- **optimizer** 0.4 GB x2: F:\SUPERAHMAD\AHMAD-12\train\run2a\checkpoint-7032 | F:\SUPERAHMAD\AHMAD-12\train\run2a\checkpoint-7000
- **optimizer** 0.2 GB x3: F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\checkpoint-400 | F:\SUPERAHMAD\AHMAD-1\train_failed_runs_2026-10-12\run3_weak\checkpoint-300 | F:\SUPERAHMAD\train\run8_weakroots\checkpoint-300
- **adapter_model** 0.2 GB x3: F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e4\checkpoint-250 | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e2\checkpoint-500 | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e2\checkpoint-250
- **optimizer** 0.3 GB x2: F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\iter_1\checkpoint-192 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_tools\checkpoint-176
- **en_GB-alan-medium** 0.1 GB x6: F:\archive\abuz8-wp15-20261022-1425\abuz8-os\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\abuz8-os\attachments\piper\voices | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices
- **ar_JO-kareem-medium** 0.1 GB x6: F:\archive\abuz8-wp15-20261022-1425\abuz8-os\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\abuz8-os\attachments\piper\voices | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices
- **en_US-hfc_female-medium** 0.1 GB x6: F:\archive\abuz8-wp15-20261022-1425\abuz8-os\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\abuz8-os\attachments\piper\voices | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices
- **nomic-embed-text-v1.5.f16** 0.3 GB x2: F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\brain | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\brain
- **adapter_model** 0.3 GB x2: F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\smoke\lora | F:\SUPERAHMAD\AHMAD-1\train_smoke_2026-10-12\smoke\checkpoint-2
- **de_DE-thorsten-medium** 0.1 GB x4: F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices
- **es_ES-davefx-medium** 0.1 GB x4: F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices
- **fr_FR-siwis-medium** 0.1 GB x4: F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\attachments\piper\voices | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\attachments\piper\voices | F:\archive\restore-2026-10-22-pre-buildplan\install-abuz8-os-9E6521A1\resources\voice\piper\voices | F:\ABU_ARCHIVE\builds_2026\RiverTest\resources\voice\piper\voices
- **en_US-lessac-high** 0.1 GB x2: F:\archive\abuz8-wp15-20261022-1425\ABUZ8 OS\tools\sherpa-onnx-tts\models\vits-piper-en_US-lessac-high | F:\archive\abuz8-wp15-20261022-1336\ABUZ8 OS\tools\sherpa-onnx-tts\models\vits-piper-en_US-lessac-high
- **optimizer** 0.1 GB x2: F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e4\checkpoint-250 | F:\SUPERAHMAD\AHMAD-1\train_2026-10-07\e2\checkpoint-250
- **optimizer** 0.0 GB x2: F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_personality_clean\checkpoint-70 | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_personality_clean\checkpoint-56
- **adapter_model** 0.0 GB x2: F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_personality_clean\final | F:\ABU_ARCHIVE\ABUZ8\qadir_core_legacy\adapters\qadir_v1_personality_clean\checkpoint-56

