# FAIE model map

Generated 2026-11-09 03:51 by tools/model_map.py in 69 s. Roots: C:\ D:\ E:\ G:\. 845906 folders walked, 53 unreadable, 0 cloud-only files skipped.
llama.cpp door architectures read from: E:\ABU\FAIE2\engine\core\third_party\llama.cpp\src\llama-arch.cpp (153)

**1131 models, 2531.5 GB.** By role: audio 300 (23 GB), llm 228 (1046 GB), training-checkpoint 110 (29 GB), lora 75 (48 GB), torch-other 58 (41 GB), other 57 (30 GB), diffusion-checkpoint 49 (84 GB), raw-bin-bundle 37 (56 GB), onnx-other 27 (2 GB), embedding 19 (3 GB), vae 19 (13 GB), diffusion 18 (79 GB), mmproj 18 (19 GB), drafter 17 (52 GB), unknown 17 (120 GB), text-encoder 17 (102 GB), face 14 (2 GB), audio-tts 12 (7 GB), diffusion-video 10 (144 GB), segmentation 9 (2 GB), vlm 6 (600 GB), audio-asr 5 (4 GB), vision-encoder 3 (3 GB), upscaler 3 (2 GB), controlnet 1 (21 GB), 3d 1 (1 GB), audio-voice 1 (0 GB)

FAIE status of text brains: no-engine 247, arch-known 16, built-ungated 2, engine-built 2, planned 2, served 1

## Loaded right now

GPUs: 0, NVIDIA GeForce RTX 5090, 32151 MiB, 32607 MiB, 19.59 W | 1, NVIDIA GeForce RTX 5090, 30990 MiB, 32607 MiB, 13.25 W

GPU memory by process (>0.3 GB):

- faie-ds4.exe pid 26020: 64.9 GB VRAM, ports - :: E:\ABU\FAIE2\engine\core\build-faie\faie-ds4.exe --serve --pack E:\ABU\MODELS\llm\deepseek-v4.1-flash-1017-gsq\maya-ds4 
- python.exe pid 35780: 1.4 GB VRAM, ports 8700 :: "E:\ABU\services\clm\venv\Scripts\python.exe" E:\ABU\services\clm\venv\Scripts\clm-serve.exe --host 127.0.0.1 --port 870
- chrome.exe pid 21216: 0.8 GB VRAM, ports - :: "C:\Program Files\Google\Chrome\Application\chrome.exe" --type=gpu-process --gpu-recent-crash-count=0 --no-pre-read-main
- dwm.exe pid 2900: 0.5 GB VRAM, ports - :: 
- explorer.exe pid 5184: 0.4 GB VRAM, ports - :: C:\WINDOWS\Explorer.EXE

No model file is named in any running process command line or config.

## Text brains (llm / vlm / drafter / embedding)

| id | role | arch | params B | GB | shards | runnable | FAIE | quant FAIE lacks | live | path |
|---|---|---|---|---|---|---|---|---|---|---|
| glm-5.3-flash-abliterated-5 | llm | glm5-next | 320.759 | 152.7 | 4/4 | FAIE native | served |  |  | E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\Q3_K_M_fixed |
| qwen3.8-flash-next-gsq-rco | llm | qwen4exp | 176.944 | 76.1 | 2/2 | FAIE native | engine-built |  |  | E:\ABU\MODELS\llm\qwen3.8-flash-next-abliterated\IQ3_XXS |
| qwen3.8-27b-abliterated-bf16-2 | llm | qwen35 | 27.321 | 22.4 |  | FAIE native | engine-built |  |  | E:\ABU\MODELS\llm\qwen3.8-27b-abliterated |
| deepseek-v4.1-flash-1017-2 | vlm | deepseek_v41 | 508.183 | 510.3 | 48/48 | convert to GGUF first | built-ungated |  |  | G:\Models\DeepSeek-V4.1-Flash-1017 |
| deepseek-v4.1-flash-1017-gsq-rco-iq2-xxs | llm | deepseek41 | 551.881 | 138.2 | 5/6 | incomplete download | built-ungated | IQ1_M |  | E:\ABU\MODELS\llm\deepseek-v4.1-flash-1017-gsq |
| glm-5.3-flash-maya-l | llm | glm5-next | 320.759 | 156.3 | 4/4 | nothing (llama.cpp lacks arch) | arch-known |  |  | G:\Models\GLM-5.3-Flash-Maya-L |
| glm-5.3-flash-abliterated-6 | llm | glm5next | 93.592 | 44.9 | 1/4 | incomplete download | arch-known |  |  | E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\Q3_K_M |
| qwen3.8-27b-abliterated-bf16 | llm | qwen35 | 27.321 | 22.4 |  | FAIE door (llama.cpp) | arch-known |  |  | C:\Users\wirec\Documents\Codex\2026-11-03\use-weight-space-programming-to-make\work\candidates |
| qwen3.6-27b-architect-polaris2-fable-b-f451-nm | drafter | qwen35 | 27.321 | 18.5 |  | FAIE door (llama.cpp) | arch-known |  |  | E:\ABU\MODELS\llm\qwen3.6-27b-fable-fusion |
| chaos-agent-bf16-merged | llm | qwen35 | 26.896 | 16.5 |  | FAIE door (llama.cpp) | arch-known |  |  | E:\ABU\MODELS\GGUF |
| qwen3.8-27b-uncensored | llm | qwen35 | 27.321 | 15.7 |  | FAIE door (llama.cpp) | arch-known |  |  | E:\ABU\MODELS\GGUF |
| qwen3.8-27b-2 | llm | qwen35 | 27.321 | 15.6 |  | FAIE door (llama.cpp) | arch-known |  |  | E:\ABU\MODELS\llm\qwen3.8-27b-abliterated |
| bonsai-27b-ternary-jang-crack-unpacked | llm | qwen35 | 26.896 | 8.2 |  | FAIE door (llama.cpp) | arch-known |  |  | E:\ABU\MODELS\llm\bonsai-27b-crack |
| bonsai-27b | llm | qwen35 | 26.896 | 7.2 |  | FAIE door (llama.cpp) | arch-known |  |  | E:\ABU\MODELS\llm\bonsai-27b |
| qwen3.8-flash-next | drafter | qwen4exp | 3.879 | 4.1 |  | FAIE door (llama.cpp) | arch-known |  |  | E:\ABU\MODELS\llm\qwen3.8-flash-next-abliterated\MTP |
| qwen3.5-4b | llm | qwen35 | 4.206 | 2.7 |  | FAIE door (llama.cpp) | arch-known |  |  | D:\HermesApplianceTest\models |
| qwen3.5-4b-3 | llm | qwen35 | 4.206 | 2.7 |  | FAIE door (llama.cpp) | arch-known |  |  | E:\ABU\MODELS\llm\Qwen3.5-4B |
| glm5-synth | llm | glm5-next | 0.003 | 0.0 |  | nothing (llama.cpp lacks arch) | arch-known |  |  | E:\ABU\FAIE2\reference\project-maya\data |
| glm5-synth-2 | llm | glm5-next | 0.003 | 0.0 |  | nothing (llama.cpp lacks arch) | arch-known |  |  | E:\ABU\FAIE2\reference\donors\project-maya\data |
| glm5-synth-3 | llm | glm5-next | 0.003 | 0.0 |  | nothing (llama.cpp lacks arch) | arch-known |  |  | E:\ABU\FAIE2\engine\core\data |
| glm-5.3-flash-abliterated-4 | llm | glm-dsa |  | 0.0 |  | FAIE door (llama.cpp) | arch-known |  |  | E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\vision |
| huihui-ornith-1.5-35b-a3b-abliterated | drafter | qwen35moe | 35.505 | 27.0 |  | FAIE door (llama.cpp) | planned |  |  | E:\ABU\MODELS\GGUF |
| ornith-1.5-35b-a3b-2 | llm | qwen35moe | 35.505 | 21.9 |  | FAIE door (llama.cpp) | planned | Q4_0 |  | E:\ABU\MODELS\llm\ornith-1.5-35b-a3b |
| model-27 | llm | ? | 29.777 | 59.6 | 2/2 | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\llm\muse-glimmer-30b-hf |
| muse-glimmer-30b-hf | vlm | muse_glimmer | 24.975 | 50.0 | 1/2 | convert to GGUF first | no-engine |  |  | G:\Models\muse-glimmer-30b-hf |
| nvidia-nemotron-3.5-lightning-30b-a3b | llm | nemotron_h_moe | 32.913 | 21.2 |  | FAIE door (llama.cpp) | no-engine | Q5_0 Q5_1 |  | E:\ABU\MODELS\llm\nemotron-3.5-lightning-30b |
| muse-glimmer-30b | llm | muse-glimmer | 27.855 | 19.8 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\llm\muse-glimmer-30b-Q5 |
| qcri-fanar-1-9b | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | C:\Users\wirec\.cache\huggingface\hub\models--QCRI--Fanar-1-9B\snapshots\d33480ed13158518a0902a1d4ac00d66cf4086a9 |
| merged-16bit | llm | gemma2 | 9.244 | 18.5 | 4/4 | convert to GGUF first | no-engine |  |  | D:\ABU\backups\AHMAD-1\run7_a10\merged_16bit |
| qcri-fanar-1-9b-instruct | llm | gemma2 | 8.784 | 17.6 | 4/4 | convert to GGUF first | no-engine |  |  | C:\Users\wirec\.cache\huggingface\hub\models--QCRI--Fanar-1-9B-Instruct\snapshots\d30938d0efb1fd251727ee96df6987802ff84662 |
| text-encoder | vlm | qwen3_vl | 8.767 | 17.5 | 4/4 | convert to GGUF first | no-engine |  |  | D:\ABU\media-gen\models\Qwen-Image-2.1\text_encoder |
| humain-ai-allam-7b-instruct-preview | llm | llama | 7.001 | 14.0 | 3/3 | convert to GGUF first | no-engine |  |  | C:\Users\wirec\.cache\huggingface\hub\models--humain-ai--ALLaM-7B-Instruct-preview\snapshots\a28dd1e67420cde72d3629c8633a974cf7d9c366 |
| gemma4-v2-merged-fp16 | llm | gemma4 | 11.907 | 13.1 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\GGUF |
| google-gemma-4-e2b-it | vlm | gemma4 | 5.123 | 10.2 |  | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\hf_cache\models--google--gemma-4-E2B-it\snapshots\3e22461f65e89153144f8adb70e3b8c2cc9845a7 |
| llava-llama-image | vlm | llava | 4.977 | 10.0 | 2/4 | convert to GGUF first | no-engine |  |  | D:\ABU_parked\E_MODELS_HunyuanVideo-Avatar\ckpts\llava_llama_image |
| qwen3-8b-instruct | llm | qwen3 | 8.191 | 8.7 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\GGUF |
| qwen-qwen3-4b-base | llm | qwen3 | 4.022 | 8.0 | 3/3 | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\hf_cache\models--Qwen--Qwen3-4B-Base\snapshots\906bfd4b4dc7f14ee4320094d8b41684abff8539 |
| unsloth-qwen3-4b-base | llm | qwen3 | 4.022 | 8.0 | 2/2 | convert to GGUF first | no-engine |  |  | C:\Users\wirec\.cache\huggingface\hub\models--unsloth--Qwen3-4B-Base\snapshots\0573b584bc6b32adc84bb9c91bf9b71bea71fc40 |
| yue2-3b | llm | yue2 | 3.631 | 7.3 |  | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\yue2-3b |
| model-29 | llm | ? | 3.42 | 6.8 | 2/4 | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\HunyuanVideo-Avatar\ckpts\llava_llama_image |
| merged-16bit-2 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\backups\AHMAD-1\run7_a10\gguf |
| merged-16bit-3 | llm | gemma2 | 8.784 | 6.3 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\02_PROJECTS\AHMAD-1\train\soup_90_10\gguf |
| liquidai-lfm2.5-2.6b | llm | lfm2 | 2.697 | 5.4 | 2/2 | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\hf_cache\models--LiquidAI--LFM2.5-2.6B\snapshots\654f9463ce32b05d0429d76fe1f580b27d4c1ac0 |
| gemma-4-e4b-it | llm | gemma4 | 7.518 | 5.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\llm\gemma-4-E4B |
| deephermes-3-llama-3-8b-preview | llm | llama | 8.03 | 4.9 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\AL_BURAQ\powerpacks |
| qwen3-1.7b-base | llm | qwen3 | 2.032 | 4.1 | 2/2 | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\llm\qwen3-1.7b-base |
| qwen3-tts-1.7b | llm | qwen3_tts | 1.929 | 3.9 |  | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\TTS\qwen3-tts-1.7b |
| gemma-4-e2b-it | llm | gemma4 | 4.647 | 3.1 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\llm\gemma-4-E2B |
| nvidia-nemotron-3-nano-4b | llm | nemotron_h | 3.974 | 2.9 |  | FAIE door (llama.cpp) | no-engine | Q5_0 |  | C:\Users\wirec\AppData\Local\ABUZ8 OS Portable\ABUZ8_OS_Data\models\huggingface\nvidia-nemotron-3-nano-4b |
| nvidia-nemotron-3-nano-4b-2 | llm | nemotron_h | 3.974 | 2.9 |  | FAIE door (llama.cpp) | no-engine | Q5_0 |  | E:\ABU\00_INBOX\2026-06-11_desktop\claude projects\ABUZ8_OS_Data\models\huggingface\nvidia-nemotron-3-nano-4b |
| qwen3-vl-4b-instruct | llm | qwen3vl | 4.022 | 2.5 |  | FAIE door (llama.cpp) | no-engine |  |  | C:\ABUZ8-Agents\brain\models |
| qwen3-vl-4b-instruct-4 | llm | qwen3vl | 4.022 | 2.5 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\qwen3-vl-4b |
| gemma-3-4b-it | llm | gemma3 | 3.88 | 2.5 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS |
| t3-mtl23ls-v3 | llm | ? | 0.536 | 2.1 |  | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\Chatterbox-v3 |
| qwen3-tts-12hz-1.7b-base | llm | qwen3-tts | 1.929 | 2.1 |  | nothing (llama.cpp lacks arch) | no-engine |  |  | E:\ABU\MODELS\Qwen3-TTS-GGUF |
| qwen3.8-27b | drafter | dflash | 1.924 | 2.1 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\llm\qwen3.8-27b-dflash |
| qwen3-14b | llm | qwen3 | 0.956 | 1.9 | 1/8 | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\qwen3-14b |
| openai-clip-vit-large-patch14-336 | vlm | clip |  | 1.7 |  | convert to GGUF first | no-engine |  |  | C:\Users\wirec\.cache\huggingface\hub\models--openai--clip-vit-large-patch14-336\snapshots\ce19dc912ca5cd21c8a653c79e251e808ccabcd1 |
| ab00687315bc1298e9d54e9c4b611dde9867ccc2 | llm | lfm2 | 2.697 | 1.7 |  | FAIE door (llama.cpp) | no-engine |  |  | C:\Users\wirec\.openclaw-OPC-1\brain\models |
| ab00687315bc1298e9d54e9c4b611dde9867ccc2-2 | llm | lfm2 | 2.697 | 1.7 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\llm\lfm2.5-2.6b |
| hf-stage | llm | lfm2 | 2.697 | 1.7 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\llm\minimax-prompt-26b |
| 050bde4404c96639b75d458c56dcc9d38134cb9e | llm | lfm2 | 2.703 | 1.6 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\output-products\JARVIS_USB_ALL_IN_ONE\ABUZ8_JARVIS\resources\brain |
| mask | llm | ? | 0.676 | 1.4 |  | convert to GGUF first | no-engine |  |  | E:\ABU\Wan2GP\ckpts\mask |
| qwen3-1.7b | llm | qwen3 | 2.032 | 1.4 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\QADIR_CORE\models\ollama |
| qwen3-tts-12hz-1.7b-customvoice | llm | qwen3-tts | 2.031 | 1.3 |  | nothing (llama.cpp lacks arch) | no-engine |  |  | E:\ABU\MODELS\TTS\qwen3-tts-gguf |
| run3-smoke | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\run3_smoke |
| run3-legal-best | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\run3_legal_best |
| muthallath0-step500 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\muthallath0_step500 |
| muthallath0-step1500 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\muthallath0_step1500 |
| muthallath0-step1000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\muthallath0_step1000 |
| muthallath0-final | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\muthallath0_final |
| jabarr-tri-on-step4000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_ON_step4000 |
| jabarr-tri-on-step3000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_ON_step3000 |
| jabarr-tri-on-step2000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_ON_step2000 |
| jabarr-tri-on-step1000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_ON_step1000 |
| jabarr-tri-on | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_ON |
| jabarr-tri-off-step4000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_OFF_step4000 |
| jabarr-tri-off-step3000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_OFF_step3000 |
| jabarr-tri-off-step2000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_OFF_step2000 |
| jabarr-tri-off-step1000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_OFF_step1000 |
| jabarr-tri-off | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_OFF |
| jabarr-trial3-step20000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial3_step20000 |
| jabarr-trial3-step10000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial3_step10000 |
| jabarr-trial2-step3000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial2_step3000 |
| jabarr-trial2-step2000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial2_step2000 |
| jabarr-trial2-step1000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial2_step1000 |
| jabarr-trial2 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial2 |
| jabarr-trial1 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial1 |
| jabarr-tri30k-on-step1000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri30k_ON_step1000 |
| jabarr-tri30k-off-step1000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri30k_OFF_step1000 |
| jabarr-step2000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_step2000 |
| jabarr-step1000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_step1000 |
| jabarr-finisher-step20000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_finisher_step20000 |
| jabarr-finisher-step10000 | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_finisher_step10000 |
| jabarr-finisher | llm | qwen3 | 0.596 | 1.2 |  | convert to GGUF first | no-engine |  |  | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_finisher |
| qwen2.5-coder-1.5b-instruct-gguf | llm | qwen2 | 1.777 | 1.1 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\qwen2.5-coder-1.5b |
| qwen3vl-2b-instruct-2 | llm | qwen3vl | 1.721 | 1.1 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\qwen3-vl-2b |
| qadir-v2-humble-hf | llm | qwen2 | 0.545 | 1.1 | 1/4 | convert to GGUF first | no-engine |  |  | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v2_humble_hf |
| qadir-v2-humble-hf-2 | llm | qwen2 | 0.545 | 1.1 | 1/4 | convert to GGUF first | no-engine |  |  | E:\ABU\QADIR_CORE\adapters\qadir_v2_humble_hf |
| model-22 | llm | ? | 0.421 | 0.8 |  | convert to GGUF first | no-engine |  |  | C:\Users\wirec\.cache\huggingface\hub\models--convaiinnovations--laya\snapshots\7b928d828b7b0e022f929d9bd2e44165aa270148 |
| 919fde3d022e3f90a4716006f993938ee8c2eb97 | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | C:\Users\wirec\AppData\Local\Al-Buraq\runtime\brain |
| e7ae5ebc4be00163b1d1bd366569776d85957f53 | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\hf-downloads |
| 4cd563d5a96af9e7c738b76cd89a0a200db7608f | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | C:\Users\wirec\AppData\Local\Qadir\native_brain\models\qadir_v1 |
| 4cd563d5a96af9e7c738b76cd89a0a200db7608f-2 | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | C:\Users\wirec\AppData\Local\Programs\Malki OS\resources\QadirBackend\_internal\native_brain\models\qadir_v1 |
| 4cd563d5a96af9e7c738b76cd89a0a200db7608f-3 | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\HermesApplianceTest\models |
| 4cd563d5a96af9e7c738b76cd89a0a200db7608f-4 | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\HermesApplianceTest\HermesSmokeUSB\Hermes Appliance\models |
| 4cd563d5a96af9e7c738b76cd89a0a200db7608f-5 | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\ollama-sources\lfm |
| 8a83baf2a0841743f64e1d3b855e93cce4b4e418 | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | C:\Users\wirec\AppData\Local\Al-Buraq\runtime\brain |
| 8a83baf2a0841743f64e1d3b855e93cce4b4e418-2 | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | C:\Users\wirec\.openclaw-OPC-1\brain\models |
| 8a83baf2a0841743f64e1d3b855e93cce4b4e418-3 | llm | lfm2 | 1.17 | 0.7 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\output-products\JARVIS_USB_ALL_IN_ONE\ABUZ8_JARVIS\resources\brain |
| tokenizer | llm | qwen3_tts_tokenizer_12hz | 0.171 | 0.7 |  | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\TTS\qwen3-tts\tokenizer |
| qwen2.5-0.5b-instruct | llm | qwen2 | 0.63 | 0.5 |  | FAIE door (llama.cpp) | no-engine | Q5_0 |  | E:\_ABUZ8_products\ABUZ8_OS_1.23.0_PORTABLE\ABUZ8_OS_Data\models\voice |
| hubert-base | llm | hubert |  | 0.4 |  | convert to GGUF first | no-engine |  |  | C:\Users\wirec\rvc-pipeline\assets\hubert_base |
| facebook-hubert-base-ls960 | llm | hubert |  | 0.4 |  | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\.hf_cache\hub\models--facebook--hubert-base-ls960\snapshots\dba3bb02fda4248b6e082697eee756de8fe8aa8a |
| model-31 | llm | ? | 0.094 | 0.4 |  | convert to GGUF first | no-engine |  |  | E:\ABU\MODELS\.hf_cache\hub\models--facebook--hubert-base-ls960\snapshots\af46f65f540dc3ca7aa59f46c6c3d5dbb4374fa8 |
| qwen3-tts-tokenizer-12hz | llm | qwen3-tts-tokenizer | 0.162 | 0.3 |  | nothing (llama.cpp lacks arch) | no-engine |  |  | E:\ABU\MODELS\Qwen3-TTS-GGUF |
| nomic-embed-text-v1.5-10 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\ollama-store |
| nomic-embed-text-v1.5 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\brain |
| nomic-embed-text-v1.5-2 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\brain |
| nomic-embed-text-v1.5-3 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\brain |
| nomic-embed-text-v1.5-5 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\brain |
| nomic-embed-text-v1.5-6 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_worktrees\rel-41b\build-assets\brain-core |
| nomic-embed-text-v1.5-7 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\brain |
| nomic-embed-text-v1.5-8 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_worktrees\rel-41\build-assets\brain-core |
| nomic-embed-text-v1.5-9 | embedding | nomic-bert | 0.137 | 0.3 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\llm\nomic-embed |
| model-21 | llm | ? | 0.11 | 0.2 |  | convert to GGUF first | no-engine |  |  | C:\Users\wirec\.cache\huggingface\hub\models--kyutai--pocket-tts-without-voice-cloning\snapshots\a7056f505a4a8ca72d8b5fb1440071d6f1a35739\languages\english |
| smollm2-135m-8k-lc100k-mix1-ep2 | llm | llama | 0.135 | 0.1 |  | FAIE door (llama.cpp) | no-engine | Q5_0 |  | E:\ABU\02_PACKAGING\OPC1_BUILD\sandbox-models\QuantFactory_SmolLM2-135M-Instruct-GGUF |
| nomic-embed-text-v1.5-4 | embedding | nomic-bert | 0.137 | 0.1 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\_ABUZ8_products\ABUZ8_OS_1.23.0_PORTABLE\ABUZ8_OS_Data\models\embed |
| 955717e8 | llm | ? | 0.042 | 0.1 |  | convert to GGUF first | no-engine |  |  | C:\Users\wirec\.cache\huggingface\hub\models--adefossez--HTDemucs\snapshots\cbc8a9b1a87023b7fd74e7b3412e6321c0eab003 |
| 5c90dfd2 | llm | ? | 0.027 | 0.1 |  | convert to GGUF first | no-engine |  |  | C:\Users\wirec\.cache\huggingface\hub\models--adefossez--HTDemucs-6s\snapshots\3c5ee475be622df764938de97e4281a7b07ffa58 |
| tiny-llama | llm | llama | 0.004 | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\modular\max\tests\integration\architectures\llama3\testdata |
| tiny-llama-bf16 | llm | llama | 0.004 | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\modular\max\tests\integration\architectures\llama3\testdata |
| 47b6801b24d15ff9bcd8c96dfaea0be9ed3a0301 | llm | gemma4 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| 47b6801b24d15ff9bcd8c96dfaea0be9ed3a0301-2 | llm | gemma4 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| 47b6801b24d15ff9bcd8c96dfaea0be9ed3a0301-3 | llm | gemma4 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| 47b6801b24d15ff9bcd8c96dfaea0be9ed3a0301-4 | llm | gemma4 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| 47b6801b24d15ff9bcd8c96dfaea0be9ed3a0301-5 | llm | gemma4 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| command-r | llm | command-r |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| command-r-2 | llm | command-r |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| command-r-3 | llm | command-r |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| command-r-4 | llm | command-r |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| command-r-5 | llm | command-r |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| llama-bpe | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| llama-bpe-2 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| llama-bpe-3 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| llama-bpe-4 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| llama-bpe-5 | drafter | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| llama-bpe-6 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| llama-bpe-7 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| llama-bpe-8 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| llama-bpe-9 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| nomic-xlm-2048 | embedding | nomic-bert-moe |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| nomic-xlm-2048-2 | embedding | nomic-bert-moe |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| nomic-xlm-2048-3 | embedding | nomic-bert-moe |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| nomic-xlm-2048-4 | embedding | nomic-bert-moe |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| nomic-xlm-2048-5 | embedding | nomic-bert-moe |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| nomic-xlm-2048-6 | embedding | nomic-bert-moe |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| nomic-xlm-2048-7 | embedding | nomic-bert-moe |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| nomic-xlm-2048-8 | embedding | nomic-bert-moe |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| nomic-xlm-2048-9 | embedding | nomic-bert-moe |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| culture-wisdom-v2 | llm | gemma4 | 0.003 | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\ABUZ8_OS_DIST\data\p2\adapters |
| culture-wisdom | llm | gemma4 | 0.003 | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\ABUZ8_OS_DIST\data\p2\adapters |
| qwen2-2 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| qwen2-4 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| qwen2-6 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| qwen2-8 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| qwen2-10 | drafter | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| qwen2-12 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| qwen2-14 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| qwen2-16 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| qwen2-18 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| qwen2 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| qwen2-3 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| qwen2-5 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| qwen2-7 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| qwen2-9 | drafter | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| qwen2-11 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| qwen2-13 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| qwen2-15 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| qwen2-17 | llm | qwen2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| d-diverses-models | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| d-diverses-models-2 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| d-diverses-models-3 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| d-diverses-models-4 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| d-diverses-models-5 | drafter | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| d-diverses-models-6 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| d-diverses-models-7 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| d-diverses-models-8 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| d-diverses-models-9 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| deepseek-llm | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| deepseek-llm-2 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| deepseek-llm-3 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| deepseek-llm-4 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| deepseek-llm-5 | drafter | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| deepseek-llm-6 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| deepseek-llm-7 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| deepseek-llm-8 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| deepseek-llm-9 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| falcon | llm | falcon |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| falcon-2 | llm | falcon |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| falcon-3 | llm | falcon |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| falcon-4 | llm | falcon |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| falcon-5 | drafter | falcon |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| falcon-6 | llm | falcon |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| falcon-7 | llm | falcon |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| falcon-8 | llm | falcon |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| falcon-9 | llm | falcon |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| gpt-neox-20b | llm | gptneox |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| gpt-neox-20b-2 | llm | gptneox |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| gpt-neox-20b-3 | llm | gptneox |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| gpt-neox-20b-4 | llm | gptneox |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| gpt-neox-20b-5 | drafter | gptneox |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| gpt-neox-20b-6 | llm | gptneox |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| gpt-neox-20b-7 | llm | gptneox |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| gpt-neox-20b-8 | llm | gptneox |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| gpt-neox-20b-9 | llm | gptneox |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| mpt | llm | mpt |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| mpt-2 | llm | mpt |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| mpt-3 | llm | mpt |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| mpt-4 | llm | mpt |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| mpt-5 | drafter | mpt |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| mpt-6 | llm | mpt |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| mpt-7 | llm | mpt |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| mpt-8 | llm | mpt |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| mpt-9 | llm | mpt |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| gpt-2 | llm | gpt2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| gpt-2-2 | llm | gpt2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| gpt-2-3 | llm | gpt2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| gpt-2-4 | llm | gpt2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| gpt-2-5 | drafter | gpt2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| gpt-2-6 | llm | gpt2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| gpt-2-7 | llm | gpt2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| gpt-2-8 | llm | gpt2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| gpt-2-9 | llm | gpt2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| refact | llm | refact |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| refact-2 | llm | refact |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| refact-3 | llm | refact |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| refact-4 | llm | refact |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| refact-5 | drafter | refact |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| refact-6 | llm | refact |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| refact-7 | llm | refact |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| refact-8 | llm | refact |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| refact-9 | llm | refact |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| starcoder | llm | starcoder2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| starcoder-2 | llm | starcoder2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| starcoder-3 | llm | starcoder2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| starcoder-4 | llm | starcoder2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| starcoder-5 | drafter | starcoder2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| starcoder-6 | llm | starcoder2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| starcoder-7 | llm | starcoder2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| starcoder-8 | llm | starcoder2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| starcoder-9 | llm | starcoder2 |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| baichuan-7b | llm | baichuan |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| baichuan-7b-2 | llm | baichuan |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| baichuan-7b-3 | llm | baichuan |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| baichuan-7b-4 | llm | baichuan |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| baichuan-7b-5 | drafter | baichuan |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| baichuan-7b-6 | llm | baichuan |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| baichuan-7b-7 | llm | baichuan |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| baichuan-7b-8 | llm | baichuan |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| baichuan-7b-9 | llm | baichuan |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |
| deepseek-coder | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | D:\ABU\NEOCORTEX\prismml-llama.cpp\models |
| deepseek-coder-2 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\_ARCHIVE_2026-08-09\NEOCORTEX\prismml-llama.cpp\models |
| deepseek-coder-3 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp-src-2610\models |
| deepseek-coder-4 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\TOOLS\llama.cpp\models |
| deepseek-coder-5 | drafter | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\models |
| deepseek-coder-6 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\MODELS\runtime\src\llama.cpp-b11960\models |
| deepseek-coder-7 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\project-maya\third_party\llama.cpp\models |
| deepseek-coder-8 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\reference\donors\llama.cpp\models |
| deepseek-coder-9 | llm | llama |  | 0.0 |  | FAIE door (llama.cpp) | no-engine |  |  | E:\ABU\FAIE2\engine\core\third_party\llama.cpp\models |

## Architectures: what FAIE has and what it still needs

Components = normalized tensor names (layer numbers as #) that appear in this architecture and in no architecture FAIE already serves in the same format. They are the kernels and wiring to add.

FAIE-proven GGUF quant types: BF16 F16 F32 IQ2_S IQ2_XS IQ2_XXS IQ3_S IQ3_XXS IQ4_NL IQ4_XS Q2_0 Q3_K Q4_K Q5_K Q6_K Q8_0

| arch | fmt | models | GB | FAIE | door | quant FAIE lacks | signature | components FAIE does not have yet |
|---|---|---|---|---|---|---|---|---|
| glm5-next | gguf | 5 | 309.1 | served | no |  | moe shared-expert mla ssm short-conv indexer mtp/nextn hyper-conn | - |
| qwen35 | gguf | 10 | 132.1 | engine-built | yes |  | ssm short-conv mtp/nextn | - |
| qwen4exp | gguf | 2 | 80.3 | engine-built | yes |  | moe shared-expert ssm short-conv indexer per-layer-emb mtp/nextn hyper-conn | - |
| deepseek_v41 | hf | 1 | 510.3 | built-ungated | needs GGUF |  | moe shared-expert indexer mtp/nextn hyper-conn vision-in-file | aligner.w1, aligner.w1.bias, aligner.w2, aligner.w2.bias, embed, head, image_end, image_newline, image_start, layers.#.attn.attn_sink, layers.#.attn.compressor.norm, layers.#.attn.compressor.wgate, layers.#.attn.compressor.wkv, layers.#.attn.indexer.k_norm ... +100 |
| deepseek41 | gguf | 1 | 138.2 | built-ungated | no | IQ1_M | moe shared-expert mla indexer hyper-conn sliding-window | blk.#.attn_compressor_gate, blk.#.attn_compressor_kv, blk.#.attn_compressor_norm, blk.#.attn_kv, blk.#.attn_output_a, blk.#.attn_output_b, blk.#.attn_sinks, blk.#.engram_gate, blk.#.engram_kv, blk.#.exp_probs_b_vl.bias |
| glm5next | gguf | 1 | 45.0 | arch-known | no |  | moe shared-expert mla ssm short-conv indexer hyper-conn | - |
| glm-dsa | gguf | 1 | 0.0 | arch-known | yes |  |  | - |
| qwen35moe | gguf | 2 | 48.9 | planned | yes | Q4_0 | moe shared-expert ssm short-conv mtp/nextn | - |
| qwen3 | hf | 34 | 57.8 | no-engine | needs GGUF |  |  | lm_head, model.embed_tokens, model.layers.#.input_layernorm, model.layers.#.mlp.down_proj, model.layers.#.mlp.gate_proj, model.layers.#.mlp.up_proj, model.layers.#.post_attention_layernorm, model.layers.#.self_attn.k_norm, model.layers.#.self_attn.k_proj, model.layers.#.self_attn.o_proj, model.layers.#.self_attn.q_norm, model.layers.#.self_attn.q_proj, model.layers.#.self_attn.v_proj, model.norm |
| gemma2 | hf | 3 | 54.5 | no-engine | needs GGUF |  |  | lm_head, model.embed_tokens, model.layers.#.input_layernorm, model.layers.#.mlp.down_proj, model.layers.#.mlp.gate_proj, model.layers.#.mlp.up_proj, model.layers.#.post_attention_layernorm, model.layers.#.post_feedforward_layernorm, model.layers.#.pre_feedforward_layernorm, model.layers.#.self_attn.k_proj, model.layers.#.self_attn.o_proj, model.layers.#.self_attn.q_proj, model.layers.#.self_attn.v_proj, model.norm |
| muse_glimmer | hf | 1 | 50.0 | no-engine | needs GGUF |  | vision-in-file | model.language_model.embed_tokens, model.language_model.layers.#.input_layernorm, model.language_model.layers.#.mlp.down_proj, model.language_model.layers.#.mlp.gate_proj, model.language_model.layers.#.mlp.up_proj, model.language_model.layers.#.post_attention_layernorm, model.language_model.layers.#.post_feedforward_layernorm, model.language_model.layers.#.pre_feedforward_layernorm, model.language_model.layers.#.self_attn.gate_proj, model.language_model.layers.#.self_attn.k_proj, model.language_model.layers.#.self_attn.o_proj, model.language_model.layers.#.self_attn.q_proj, model.language_model.layers.#.self_attn.v_proj, model.vision_tower.layers.#.attn.k_proj ... +21 |
| gemma4 | gguf | 10 | 21.3 | no-engine | yes |  | per-layer-emb sliding-window | blk.#.attn_k.weight.lora_a, blk.#.attn_k.weight.lora_b, blk.#.attn_q.weight.lora_a, blk.#.attn_q.weight.lora_b, blk.#.attn_v.weight.lora_a, blk.#.attn_v.weight.lora_b, blk.#.inp_gate, blk.#.layer_output_scale, blk.#.post_ffw_norm, blk.#.post_norm, blk.#.proj, per_layer_model_proj, per_layer_proj_norm, rope_freqs |
| nemotron_h_moe | gguf | 1 | 21.2 | no-engine | yes | Q5_0 Q5_1 | moe shared-expert ssm short-conv mtp/nextn | blk.#.ssm_conv1d.bias, blk.#.ssm_d, blk.#.ssm_in |
| muse-glimmer | gguf | 1 | 19.8 | no-engine | yes |  | sliding-window | blk.#.post_ffw_norm |
| qwen3_vl | hf | 1 | 17.5 | no-engine | needs GGUF |  |  | lm_head, model.language_model.embed_tokens, model.language_model.layers.#.input_layernorm, model.language_model.layers.#.mlp.down_proj, model.language_model.layers.#.mlp.gate_proj, model.language_model.layers.#.mlp.up_proj, model.language_model.layers.#.post_attention_layernorm, model.language_model.layers.#.self_attn.k_norm, model.language_model.layers.#.self_attn.k_proj, model.language_model.layers.#.self_attn.o_proj, model.language_model.layers.#.self_attn.q_norm, model.language_model.layers.#.self_attn.q_proj, model.language_model.layers.#.self_attn.v_proj, model.language_model.norm ... +27 |
| llama | hf | 1 | 14.0 | no-engine | needs GGUF |  |  | lm_head, model.embed_tokens, model.layers.#.input_layernorm, model.layers.#.mlp.down_proj, model.layers.#.mlp.gate_proj, model.layers.#.mlp.up_proj, model.layers.#.post_attention_layernorm, model.layers.#.self_attn.k_proj, model.layers.#.self_attn.o_proj, model.layers.#.self_attn.q_proj, model.layers.#.self_attn.v_proj, model.norm |
| lfm2 | gguf | 14 | 14.0 | no-engine | yes |  | short-conv | blk.#.shortconv.conv, blk.#.shortconv.in_proj, blk.#.shortconv.out_proj, token_embd_norm |
| gemma2 | gguf | 2 | 12.5 | no-engine | yes |  | sliding-window | blk.#.post_ffw_norm |
| gemma4 | hf | 1 | 10.2 | no-engine | needs GGUF |  | short-conv per-layer-emb vision-in-file | model.audio_tower.layers.#.feed_forward1.ffw_layer_1.input_max, model.audio_tower.layers.#.feed_forward1.ffw_layer_1.input_min, model.audio_tower.layers.#.feed_forward1.ffw_layer_1.linear, model.audio_tower.layers.#.feed_forward1.ffw_layer_1.output_max, model.audio_tower.layers.#.feed_forward1.ffw_layer_1.output_min, model.audio_tower.layers.#.feed_forward1.ffw_layer_2.input_max, model.audio_tower.layers.#.feed_forward1.ffw_layer_2.input_min, model.audio_tower.layers.#.feed_forward1.ffw_layer_2.linear, model.audio_tower.layers.#.feed_forward1.ffw_layer_2.output_max, model.audio_tower.layers.#.feed_forward1.ffw_layer_2.output_min, model.audio_tower.layers.#.feed_forward1.post_layer_norm, model.audio_tower.layers.#.feed_forward1.pre_layer_norm, model.audio_tower.layers.#.feed_forward2.ffw_layer_1.input_max, model.audio_tower.layers.#.feed_forward2.ffw_layer_1.input_min ... +122 |
| qwen3 | gguf | 2 | 10.1 | no-engine | yes |  |  | - |
| llava | hf | 1 | 10.0 | no-engine | needs GGUF |  | vision-in-file | language_model.model.embed_tokens, language_model.model.layers.#.input_layernorm, language_model.model.layers.#.mlp.down_proj, language_model.model.layers.#.mlp.gate_proj, language_model.model.layers.#.mlp.up_proj, language_model.model.layers.#.post_attention_layernorm, language_model.model.layers.#.self_attn.k_proj, language_model.model.layers.#.self_attn.o_proj, language_model.model.layers.#.self_attn.q_proj, language_model.model.layers.#.self_attn.v_proj, multi_modal_projector.linear_1, multi_modal_projector.linear_1.bias, multi_modal_projector.linear_2, multi_modal_projector.linear_2.bias ... +23 |
| yue2 | hf | 1 | 7.3 | no-engine | needs GGUF |  |  | latent_pos_embed.pe, llm2vae, llm2vae.bias, lm_head, model.embed_tokens, model.layers.#.input_layernorm, model.layers.#.mlp.down_proj, model.layers.#.mlp.gate_proj, model.layers.#.mlp.up_proj, model.layers.#.nar_input_layernorm, model.layers.#.nar_mlp.down_proj, model.layers.#.nar_mlp.gate_proj, model.layers.#.nar_mlp.up_proj, model.layers.#.nar_pre_mlp_layernorm ... +18 |
| qwen3vl | gguf | 3 | 6.1 | no-engine | yes |  |  | - |
| nemotron_h | gguf | 2 | 5.8 | no-engine | yes | Q5_0 | ssm short-conv | blk.#.ssm_conv1d.bias, blk.#.ssm_d, blk.#.ssm_in |
| lfm2 | hf | 1 | 5.4 | no-engine | needs GGUF |  | short-conv | model.embed_tokens, model.embedding_norm, model.layers.#.conv.conv, model.layers.#.conv.in_proj, model.layers.#.conv.out_proj, model.layers.#.feed_forward.w1, model.layers.#.feed_forward.w2, model.layers.#.feed_forward.w3, model.layers.#.ffn_norm, model.layers.#.operator_norm, model.layers.#.self_attn.k_layernorm, model.layers.#.self_attn.k_proj, model.layers.#.self_attn.out_proj, model.layers.#.self_attn.q_layernorm ... +2 |
| llama | gguf | 40 | 5.2 | no-engine | yes | Q5_0 |  | rope_freqs |
| qwen3_tts | hf | 1 | 3.9 | no-engine | needs GGUF |  | short-conv | speaker_encoder.asp.conv, speaker_encoder.asp.conv.bias, speaker_encoder.asp.tdnn.conv, speaker_encoder.asp.tdnn.conv.bias, speaker_encoder.blocks.#.conv, speaker_encoder.blocks.#.conv.bias, speaker_encoder.blocks.#.res2net_block.blocks.#.conv, speaker_encoder.blocks.#.res2net_block.blocks.#.conv.bias, speaker_encoder.blocks.#.se_block.conv1, speaker_encoder.blocks.#.se_block.conv1.bias, speaker_encoder.blocks.#.se_block.conv2, speaker_encoder.blocks.#.se_block.conv2.bias, speaker_encoder.blocks.#.tdnn1.conv, speaker_encoder.blocks.#.tdnn1.conv.bias ... +41 |
| qwen3-tts | gguf | 2 | 3.4 | no-engine | no |  | short-conv mtp/nextn sliding-window | code_pred.blk.#.attn_k, code_pred.blk.#.attn_k_norm, code_pred.blk.#.attn_norm, code_pred.blk.#.attn_output, code_pred.blk.#.attn_q, code_pred.blk.#.attn_q_norm, code_pred.blk.#.attn_v, code_pred.blk.#.ffn_down, code_pred.blk.#.ffn_gate, code_pred.blk.#.ffn_norm, code_pred.blk.#.ffn_up, code_pred.codec_embd.#, code_pred.lm_head.#, code_pred.mtp_proj ... +110 |
| nomic-bert | gguf | 10 | 2.5 | no-engine | yes |  |  | blk.#.attn_output_norm, blk.#.attn_output_norm.bias, blk.#.layer_output_norm, blk.#.layer_output_norm.bias, token_embd_norm, token_embd_norm.bias, token_types |
| gemma3 | gguf | 1 | 2.5 | no-engine | yes |  | sliding-window | blk.#.post_ffw_norm |
| qwen2 | hf | 2 | 2.2 | no-engine | needs GGUF |  |  | lm_head |
| dflash | gguf | 1 | 2.1 | no-engine | yes |  | short-conv sliding-window | blk.#.attn_conv_base, blk.#.attn_conv_proj, blk.#.ffn_conv_base, blk.#.ffn_conv_proj, enc.output_norm, fc, selector_hidden, selector_predecessor, selector_successor |
| qwen2 | gguf | 20 | 1.7 | no-engine | yes | Q5_0 |  | blk.#.attn_k.bias, blk.#.attn_q.bias, blk.#.attn_v.bias |
| clip | hf | 1 | 1.7 | no-engine | needs GGUF |  |  | - |
| hubert | hf | 2 | 0.8 | no-engine | needs GGUF |  |  | - |
| qwen3_tts_tokenizer_12hz | hf | 1 | 0.7 | no-engine | needs GGUF |  | short-conv | decoder.decoder.#.alpha, decoder.decoder.#.beta, decoder.decoder.#.block.#.act1.alpha, decoder.decoder.#.block.#.act1.beta, decoder.decoder.#.block.#.act2.alpha, decoder.decoder.#.block.#.act2.beta, decoder.decoder.#.block.#.alpha, decoder.decoder.#.block.#.beta, decoder.decoder.#.block.#.conv, decoder.decoder.#.block.#.conv.bias, decoder.decoder.#.block.#.conv1.conv, decoder.decoder.#.block.#.conv1.conv.bias, decoder.decoder.#.block.#.conv2.conv, decoder.decoder.#.block.#.conv2.conv.bias ... +66 |
| qwen3-tts-tokenizer | gguf | 1 | 0.3 | no-engine | no |  | short-conv sliding-window | tok_dec.dec.#.conv, tok_dec.dec.#.conv.bias, tok_dec.dec.#.conv_t, tok_dec.dec.#.conv_t.bias, tok_dec.dec.#.res.#.act1.alpha, tok_dec.dec.#.res.#.act1.beta, tok_dec.dec.#.res.#.act2.alpha, tok_dec.dec.#.res.#.act2.beta, tok_dec.dec.#.res.#.conv1, tok_dec.dec.#.res.#.conv1.bias, tok_dec.dec.#.res.#.conv2, tok_dec.dec.#.res.#.conv2.bias, tok_dec.dec.#.snake.alpha, tok_dec.dec.#.snake.beta ... +56 |
| nomic-bert-moe | gguf | 9 | 0.1 | no-engine | yes |  |  | - |
| command-r | gguf | 5 | 0.1 | no-engine | yes |  |  | - |
| falcon | gguf | 9 | 0.0 | no-engine | yes |  |  | - |
| gpt2 | gguf | 9 | 0.0 | no-engine | yes |  |  | - |
| gptneox | gguf | 9 | 0.0 | no-engine | yes |  |  | - |
| mpt | gguf | 9 | 0.0 | no-engine | yes |  |  | - |
| refact | gguf | 9 | 0.0 | no-engine | yes |  |  | - |
| starcoder2 | gguf | 9 | 0.0 | no-engine | yes |  |  | - |
| baichuan | gguf | 9 | 0.0 | no-engine | yes |  |  | - |

## Eyes and ears (mmproj, vision and audio encoders)

| name | role | arch / projector | GB | path |
|---|---|---|---|---|
| whisper-large-v3 | audio-asr | whisper  | 3.09 | E:\ABU\MODELS\longcat\LongCat-Video-Avatar-1.5\whisper-large-v3 |
| t3_mtl23ls_v2 | audio-tts |   | 2.14 | E:\ABU\MODELS\TTS\chatterbox |
| t3_23lang | audio-tts |   | 2.14 | E:\ABU\MODELS\TTS\chatterbox |
| mmproj-Muse-Glimmer-30B-Q8_0 | mmproj | clip muse-glimmer | 2.05 | E:\ABU\MODELS\llm\muse-glimmer-30b |
| model | audio |   | 1.87 | E:\ABU\AUDIO\xtts |
| mmproj-F32 | mmproj | clip qwen3vl_merger | 1.66 | E:\ABU\MODELS\qwen3-vl-4b |
| mmproj-kquant | mmproj | clip muse-glimmer | 1.40 | E:\ABU\MODELS\llm\muse-glimmer-30b-Q5 |
| clip_vision_h | vision-encoder |   | 1.26 | E:\ABU\MODELS\clip_vision |
| mmproj-GLM-5.3-Flash-Uncensored-F16-ready | mmproj | clip glm5v | 1.16 | E:\ABU\MODELS\llm\glm-5.3-flash-uncensored |
| mmproj-GLM-5.3-Flash-Uncensored-F16.fixed | mmproj | clip glm5v | 1.16 | E:\ABU\MODELS\llm\glm-5.3-flash-uncensored |
| mmproj-GLM-5.3-Flash-Uncensored-F16 | mmproj | clip glm5next | 1.16 | E:\ABU\MODELS\llm\glm-5.3-flash-uncensored |
| jina_clip_v2_bf16 | vision-encoder |   | 1.12 | E:\ABU\MODELS\clip_vision |
| s3gen | audio-tts |   | 1.06 | E:\ABU\MODELS\TTS\chatterbox |
| s3gen_v3 | audio |   | 1.06 | E:\ABU\MODELS\Chatterbox-v3 |
| mmproj-F16 | mmproj | clip  | 0.99 | E:\ABU\MODELS\llm\gemma-4-E4B |
| mmproj-F16 | mmproj | clip  | 0.99 | E:\ABU\MODELS\llm\gemma-4-E2B |
| mmproj-DeepSeek-V4.1-Flash-1017-BF16 | mmproj | clip deepseek41v | 0.97 | E:\ABU\MODELS\llm\deepseek-v4.1-flash-1017-gsq |
| mmproj-Qwen3.8-27B-ABLITERATED-F16 | mmproj | clip qwen3vl_merger | 0.93 | E:\ABU\MODELS\llm\qwen3.8-27b-abliterated |
| mmproj-F16 | mmproj | clip qwen3vl_merger | 0.93 | E:\ABU\MODELS\llm\qwen3.6-27b-fable-fusion |
| mmproj-Bonsai-27b-Ternary-CRACK-F16 | mmproj | clip qwen3vl_merger | 0.93 | E:\ABU\MODELS\llm\bonsai-27b-crack |
| mmproj-Ornith-1.5-35B-A3B-f16 | mmproj | clip qwen3vl_merger | 0.90 | E:\ABU\MODELS\llm\ornith-1.5-35b-a3b |
| sigclip_vision_patch14_384 | vision-encoder |   | 0.86 | E:\ABU\MODELS\clip_vision |
| mmproj-gemma3-4b-f16 | mmproj | clip gemma3 | 0.85 | E:\_ABUZ8_products\ABUZ8_OS_1.23.0_PORTABLE\ABUZ8_OS_Data\models\vision |
| mmproj-F16 | mmproj | clip qwen3vl_merger | 0.84 | E:\ABU\MODELS\qwen3-vl-4b |
| mmproj-F16 | mmproj | clip qwen3vl_merger | 0.67 | E:\ABU\MODELS\llm\Qwen3.5-4B |
| mmproj-LFM2.5-VL-1.6b-Q8_0 | mmproj | clip lfm2 | 0.58 | C:\Users\wirec\AppData\Local\Al-Buraq\runtime\brain |
| Systran/faster-whisper-small | audio |   | 0.48 | C:\Users\wirec\.cache\huggingface\hub\models--Systran--faster-whisper-small\snapshots\536b0662742c02347bc0e980a01041f333bce120 |
| mmproj-Qwen3VL-2B-Instruct-Q8_0 | mmproj | clip qwen3vl_merger | 0.45 | E:\ABU\MODELS\qwen3-vl-2b |
| kokoro-v1_0 | audio |   | 0.33 | E:\ABU\MODELS\Kokoro |
| kokoro-v1.0 | audio |   | 0.33 | E:\ABU\asred-voice\models |
| model | audio-tts |   | 0.33 | E:\ABU\MODELS\TTS\kokoro |
| model_q4 | audio-tts |   | 0.31 | E:\ABU\MODELS\TTS\kokoro |
| model_uint8 | audio-tts |   | 0.18 | E:\ABU\MODELS\TTS\kokoro |
| model_fp16 | audio-tts |   | 0.16 | E:\ABU\MODELS\TTS\kokoro |
| model_q4f16 | audio-tts |   | 0.15 | E:\ABU\MODELS\TTS\kokoro |
| whisper | audio-asr | whisper  | 0.15 | E:\ABU\MODELS\muse-talking\whisper |
| whisper-tiny | audio-asr | whisper  | 0.15 | E:\ABU\MODELS\HunyuanVideo-Avatar\ckpts\whisper-tiny |
| Systran/faster-whisper-base | audio |   | 0.15 | C:\Users\wirec\.cache\huggingface\hub\models--Systran--faster-whisper-base\snapshots\ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66 |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\abuz8-os-mission-installed-e2e\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\abuz8-os-livinginstalledqa\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\abuz8-os-deterministic-video-installed-1786403096\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\abuz8-os-api-confirm-installed\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\abuz8-os\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\abuz8-os\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | E:\ABU\wt-dist\build-assets\voice\piper\voices |
| en_US-ryan-high | audio |   | 0.12 | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices |
| model_uint8f16 | audio-tts |   | 0.11 | E:\ABU\MODELS\TTS\kokoro |
| en_US-lessac-high | audio |   | 0.11 | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\tools\sherpa-onnx-tts\models\vits-piper-en_US-lessac-high |
| en_US-lessac-high | audio |   | 0.11 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\tools\sherpa-onnx-tts\models\vits-piper-en_US-lessac-high |
| model_quantized | audio-tts |   | 0.09 | E:\ABU\MODELS\TTS\kokoro |
| model_q8f16 | audio-tts |   | 0.09 | E:\ABU\MODELS\TTS\kokoro |
| tiny | audio-asr |   | 0.08 | C:\Users\wirec\Documents\Default Project\_engines\LatentSync\checkpoints\whisper |
| tiny | audio-asr |   | 0.08 | E:\ABU\MODELS\LatentSync\whisper |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-mission-installed-e2e\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-mission-installed-e2e\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-mission-installed-e2e\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-livinginstalledqa\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-livinginstalledqa\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-livinginstalledqa\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-deterministic-video-installed-1786403096\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-deterministic-video-installed-1786403096\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-deterministic-video-installed-1786403096\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-api-confirm-installed\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-api-confirm-installed\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os-api-confirm-installed\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\abuz8-os\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\abuz8-os\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\abuz8-os\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\abuz8-os\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | E:\_ABUZ8_products\ABUZ8_OS_1.23.0_PORTABLE\ABUZ8_OS_Data\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | E:\_ABUZ8_products\ABUZ8_OS_1.23.0_PORTABLE\ABUZ8_OS_Data\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | E:\_ABUZ8_products\ABUZ8_OS_1.23.0_PORTABLE\ABUZ8_OS_Data\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | E:\ABU\wt-dist\build-assets\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | E:\ABU\wt-dist\build-assets\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | E:\ABU\wt-dist\build-assets\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | E:\ABU\wt-dist\build-assets\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | E:\ABU\wt-dist\build-assets\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | E:\ABU\wt-dist\build-assets\voice\piper\voices |
| ar_JO-kareem-medium | audio |   | 0.06 | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices |
| de_DE-thorsten-medium | audio |   | 0.06 | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices |
| en_GB-alan-medium | audio |   | 0.06 | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices |
| en_US-hfc_female-medium | audio |   | 0.06 | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices |
| es_ES-davefx-medium | audio |   | 0.06 | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices |
| fr_FR-siwis-medium | audio |   | 0.06 | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices |
| RobinWilliams_e600_s37800 | audio-tts |   | 0.06 | E:\ABU\MODELS\TTS\reference-voices\genie\extracted |
| DavidAttenborough | audio-voice |   | 0.06 | E:\ABU\VoiceBank\voices\DavidAttenborough\weights |
| DavidAttenborough | audio |   | 0.06 | E:\ABU\factory\staging\127_Voicebank\voices\DavidAttenborough\weights |
| silero_vad_v6 | audio |   | 0.00 | D:\ABU\HERMES\home\cache\uv\archive-v0\5xHynfmHYWvvRP68\faster_whisper\assets |
| silero_vad_v6 | audio |   | 0.00 | E:\ABU\HERMES\home\cache\uv.stale-20261010_0748\archive-v0\5xHynfmHYWvvRP68\faster_whisper\assets |
| silero_vad_v6 | audio |   | 0.00 | E:\ABU\HERMES\home\cache\uv\archive-v0\moQcWTIeJv82DHjM\faster_whisper\assets |
| nemo128_conv | audio |   | 0.00 | C:\Users\wirec\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\hermes.pre-E-20261002\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo128_conv | audio |   | 0.00 | D:\HermesApplianceTest\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo128_conv | audio |   | 0.00 | D:\ABU\HERMES\appliance\public-stage\Hermes Appliance\senses\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo128_conv | audio |   | 0.00 | D:\ABU\HERMES\appliance\HermesAppliance\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo128_conv | audio |   | 0.00 | E:\ABU\HERMES\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo128_conv | audio |   | 0.00 | E:\ABU\HERMES\appliance\public-stage\Hermes Appliance\senses\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo128_conv | audio |   | 0.00 | E:\ABU\HERMES\appliance\HermesAppliance\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo128_conv | audio |   | 0.00 | E:\ABU\02_PACKAGING\OPC1_BUILD\voice-lane-test-home\runtime\voice\dist\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo128_conv | audio |   | 0.00 | E:\ABU\02_PACKAGING\OPC1_BUILD\voice-build\dist\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo128_conv | audio |   | 0.00 | E:\ABU\02_PACKAGING\OPC1_BUILD\verify-portable-home-1.2.0\runtime\voice\dist\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| kaldi_conv | audio |   | 0.00 | C:\Users\wirec\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\hermes.pre-E-20261002\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| kaldi_conv | audio |   | 0.00 | D:\HermesApplianceTest\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| kaldi_conv | audio |   | 0.00 | D:\ABU\HERMES\appliance\public-stage\Hermes Appliance\senses\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| kaldi_conv | audio |   | 0.00 | D:\ABU\HERMES\appliance\HermesAppliance\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| kaldi_conv | audio |   | 0.00 | E:\ABU\HERMES\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| kaldi_conv | audio |   | 0.00 | E:\ABU\HERMES\appliance\public-stage\Hermes Appliance\senses\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| kaldi_conv | audio |   | 0.00 | E:\ABU\HERMES\appliance\HermesAppliance\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| kaldi_conv | audio |   | 0.00 | E:\ABU\02_PACKAGING\OPC1_BUILD\voice-lane-test-home\runtime\voice\dist\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| kaldi_conv | audio |   | 0.00 | E:\ABU\02_PACKAGING\OPC1_BUILD\voice-build\dist\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| kaldi_conv | audio |   | 0.00 | E:\ABU\02_PACKAGING\OPC1_BUILD\verify-portable-home-1.2.0\runtime\voice\dist\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo80_conv | audio |   | 0.00 | C:\Users\wirec\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\hermes.pre-E-20261002\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo80_conv | audio |   | 0.00 | D:\HermesApplianceTest\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo80_conv | audio |   | 0.00 | D:\ABU\HERMES\appliance\public-stage\Hermes Appliance\senses\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo80_conv | audio |   | 0.00 | D:\ABU\HERMES\appliance\HermesAppliance\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo80_conv | audio |   | 0.00 | E:\ABU\HERMES\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo80_conv | audio |   | 0.00 | E:\ABU\HERMES\appliance\public-stage\Hermes Appliance\senses\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo80_conv | audio |   | 0.00 | E:\ABU\HERMES\appliance\HermesAppliance\home\voice\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo80_conv | audio |   | 0.00 | E:\ABU\02_PACKAGING\OPC1_BUILD\voice-lane-test-home\runtime\voice\dist\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo80_conv | audio |   | 0.00 | E:\ABU\02_PACKAGING\OPC1_BUILD\voice-build\dist\abuz8-voice\_internal\onnx_asr\preprocessors\data |
| nemo80_conv | audio |   | 0.00 | E:\ABU\02_PACKAGING\OPC1_BUILD\verify-portable-home-1.2.0\runtime\voice\dist\abuz8-voice\_internal\onnx_asr\preprocessors\data |

## Image, video, 3D and other models

| role | count | GB |
|---|---|---|
| training-checkpoint | 110 | 29.4 |
| lora | 75 | 48.4 |
| torch-other | 58 | 40.8 |
| other | 57 | 29.6 |
| diffusion-checkpoint | 49 | 84.1 |
| raw-bin-bundle | 37 | 55.9 |
| onnx-other | 27 | 1.8 |
| vae | 19 | 12.6 |
| diffusion | 18 | 78.7 |
| unknown | 17 | 119.9 |
| text-encoder | 17 | 102.5 |
| face | 14 | 2.2 |
| diffusion-video | 10 | 144.2 |
| segmentation | 9 | 1.8 |
| upscaler | 3 | 2.3 |
| controlnet | 1 | 20.8 |
| 3d | 1 | 1.2 |

Largest 30:

| name | role | GB | path |
|---|---|---|---|
| DeepSeek-V4.1-Flash-Engram-IQ4_NL | unknown | 110.6 | D:\ABU\MODELS\deepseek-v4.1-engram |
| Wan2.1-T2V-14B | diffusion-video | 72.0 | E:\ABU\MODELS\diffusion_models\Wan2.1-T2V-14B |
| ltx-2.3-22b-distilled-fp8 | diffusion-checkpoint | 29.5 | E:\ABU\MODELS\checkpoints |
| ltx-2.3-22b-dev-fp8 | diffusion-checkpoint | 29.1 | E:\ABU\MODELS\checkpoints |
| mp_rank_00_model_states_fp8 | diffusion-video | 24.9 | D:\ABU_parked\E_MODELS_HunyuanVideo-Avatar\ckpts\hunyuan-video-t2v-720p\transformers |
| text_encoder | text-encoder | 22.7 | E:\ABU\MODELS\longcat\LongCat-Video\text_encoder |
| OpenPoseXL2 | controlnet | 20.8 | E:\ABU\MODELS\controlnet |
| LongCat-Video-Avatar-1.5-e4m3 | diffusion-video | 15.9 | E:\ABU\MODELS\longcat\LongCat-Video-Avatar-1.5-e4m3 |
| base_model_int8 | diffusion-video | 15.9 | E:\ABU\MODELS\longcat\LongCat-Video-Avatar-1.5\base_model_int8 |
| wan2.2_i2v_high_noise_14B_fp8_scaled | diffusion | 14.3 | E:\ABU\MODELS\diffusion_models |
| wan2.2_i2v_low_noise_14B_fp8_scaled | diffusion | 14.3 | E:\ABU\MODELS\diffusion_models |
| transformer | diffusion | 14.2 | D:\ABU\media-gen\models\Qwen-Image-2.1\transformer |
| ltx2_19b_q5km | diffusion-video | 13.5 | E:\ABU\MODELS\diffusion_models |
| wan_t5_umt5_xxl_enc_bf16 | text-encoder | 11.4 | E:\ABU\MODELS\text_encoders |
| gemma_3_12B_it_fp4_mixed | text-encoder | 9.4 | E:\ABU\MODELS\text_encoders |
| qwen_2.5_vl_7b_fp8_scaled | text-encoder | 9.4 | E:\ABU\MODELS\text_encoders |
| llava_llama3_fp8_scaled | text-encoder | 9.1 | E:\ABU\MODELS\text_encoders |
| qwen_3_4b | text-encoder | 8.0 | E:\ABU\MODELS\text_encoders |
| musicgen-medium_pytorch_model | other | 8.0 | E:\ABU\ComfyUI\models\audio_checkpoints |
| gemma_3_4b_it_bf16 | text-encoder | 7.8 | E:\ABU\MODELS\text_encoders |
| ace_step_v1_3.5b | diffusion-checkpoint | 7.7 | E:\ABU\MODELS\checkpoints |
| ltx-2-19b-distilled-lora-384 | lora | 7.7 | E:\ABU\MODELS\loras |
| ltx-2.3-22b-distilled-lora-384 | lora | 7.6 | E:\ABU\MODELS\loras |
| sd_xl_base_1.0 | diffusion-checkpoint | 6.9 | E:\ABU\MODELS\checkpoints |
| umt5_xxl_fp8_e4m3fn_scaled | text-encoder | 6.7 | E:\ABU\MODELS\text_encoders |
| ace_step_transformer | diffusion | 6.6 | E:\ABU\MODELS\acestep-full\ace_step_transformer |
| unet | torch-other | 6.3 | E:\ABU\MODELS\Sonic\Sonic |
| t5xxl_fp8_e4m3fn_scaled | text-encoder | 5.2 | E:\ABU\MODELS\text_encoders |
| latentsync_unet | torch-other | 5.1 | D:\ABU\AvatarStack\LatentSync\models |
| hunyuan3d-dit-v2-mv-turbo_fp16 | diffusion-checkpoint | 4.9 | E:\ABU\MODELS\checkpoints |

## Duplicates (same file names and bytes in more than one place)

91 groups, 158.4 GB in extra copies. Report only; deleting is Ahmad's call.

- **run3_smoke** 1.2 GB x30: D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\run3_smoke | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\run3_legal_best | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\muthallath0_step500 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\muthallath0_step1500 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\muthallath0_step1000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\muthallath0_final | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_ON_step4000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_ON_step3000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_ON_step2000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_ON_step1000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_ON | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_OFF_step4000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_OFF_step3000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_OFF_step2000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_OFF_step1000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri_OFF | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial3_step20000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial3_step10000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial2_step3000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial2_step2000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial2_step1000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial2 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_trial1 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri30k_ON_step1000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_tri30k_OFF_step1000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_step2000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_step1000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_finisher_step20000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_finisher_step10000 | D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\checkpoints\jabarr_finisher
- **QCRI/Fanar-1-9B** 18.5 GB x2: C:\Users\wirec\.cache\huggingface\hub\models--QCRI--Fanar-1-9B\snapshots\d33480ed13158518a0902a1d4ac00d66cf4086a9 | D:\ABU\backups\AHMAD-1\run7_a10\merged_16bit
- **LongCat-Video-Avatar-1.5-e4m3** 15.9 GB x2: E:\ABU\MODELS\longcat\LongCat-Video-Avatar-1.5-e4m3 | E:\ABU\MODELS\longcat\LongCat-Video-Avatar-1.5\base_model_int8
- **adapter_model** 0.4 GB x23: E:\ABU\02_PROJECTS\AHMAD-1\train\run9_tristage\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\run9_tristage\checkpoint-200 | E:\ABU\02_PROJECTS\AHMAD-1\train\run9_tristage\checkpoint-100 | E:\ABU\02_PROJECTS\AHMAD-1\train\run8_weakroots\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\run8_weakroots\checkpoint-200 | E:\ABU\02_PROJECTS\AHMAD-1\train\run8_weakroots\checkpoint-100 | E:\ABU\02_PROJECTS\AHMAD-1\train\run6_math_grpo\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\run4_a8_quran\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\run12_math\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\run12_math\checkpoint-50 | E:\ABU\02_PROJECTS\AHMAD-1\train\run12_math\checkpoint-200 | E:\ABU\02_PROJECTS\AHMAD-1\train\run12_math\checkpoint-150 | E:\ABU\02_PROJECTS\AHMAD-1\train\run12_math\checkpoint-100 | E:\ABU\02_PROJECTS\AHMAD-1\train\run11_tristage\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\run11_tristage\checkpoint-200 | E:\ABU\02_PROJECTS\AHMAD-1\train\run11_tristage\checkpoint-100 | E:\ABU\02_PROJECTS\AHMAD-1\train\rl2\grpo\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\rl2\grpo\checkpoint-300 | E:\ABU\02_PROJECTS\AHMAD-1\train\rl2\grpo\checkpoint-200 | E:\ABU\02_PROJECTS\AHMAD-1\train\rl2\grpo\checkpoint-100 | E:\ABU\02_PROJECTS\AHMAD-1\train\g2f_rl\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\g2f_math\lora | E:\ABU\02_PROJECTS\AHMAD-1\archive_small\run3_weak\lora
- **adapter_model** 0.9 GB x9: E:\ABU\02_PROJECTS\AHMAD-1\train\run10_sft_think\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\run10c_sft\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\run10c_sft\checkpoint-78 | E:\ABU\02_PROJECTS\AHMAD-1\train\run10c_sft\checkpoint-52 | E:\ABU\02_PROJECTS\AHMAD-1\train\run10c_sft\checkpoint-26 | E:\ABU\02_PROJECTS\AHMAD-1\train\run10b_sft_think\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\g2f_sft\lora | E:\ABU\02_PROJECTS\AHMAD-1\archive_small\run7_a10\lora | E:\ABU\02_PROJECTS\AHMAD-1\archive_small\run5_a9_sft\lora
- **superbrain1-q5_k_m** 6.3 GB x2: D:\ABU\backups\AHMAD-1\run7_a10\gguf | E:\ABU\02_PROJECTS\AHMAD-1\train\soup_90_10\gguf
- **adapter_model** 0.3 GB x18: C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools_f\final | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\iter_3\checkpoint-402 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\iter_2\checkpoint-297 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\iter_1\checkpoint-192 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\final.bak.iter1 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\final.bak.bad_iter3 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\final.bak.bad_iter1 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\checkpoint-264 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\checkpoint-176 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools_f\final | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\iter_3\checkpoint-402 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\iter_2\checkpoint-297 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\iter_1\checkpoint-192 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\final.bak.iter1 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\final.bak.bad_iter3 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\final.bak.bad_iter1 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\checkpoint-264 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\checkpoint-176
- **en_US-ryan-high** 0.1 GB x39: C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-mission-installed-e2e\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-livinginstalledqa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-deterministic-video-installed-1786403096\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-api-confirm-installed\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\abuz8-os\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\wt-dist\build-assets\voice\piper\voices | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices
- **optimizer** 0.3 GB x12: C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\iter_4\checkpoint-556 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\iter_3\checkpoint-402 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\iter_2\checkpoint-594 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\iter_2\checkpoint-297 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\iter_1\checkpoint-384 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\checkpoint-264 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\iter_4\checkpoint-556 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\iter_3\checkpoint-402 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\iter_2\checkpoint-594 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\iter_2\checkpoint-297 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\iter_1\checkpoint-384 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\checkpoint-264
- **LFM2.5-1.2B-Instruct-Q4_K_M** 0.7 GB x5: C:\Users\wirec\AppData\Local\Qadir\native_brain\models\qadir_v1 | C:\Users\wirec\AppData\Local\Programs\Malki OS\resources\QadirBackend\_internal\native_brain\models\qadir_v1 | D:\HermesApplianceTest\models | D:\HermesApplianceTest\HermesSmokeUSB\Hermes Appliance\models | E:\ABU\MODELS\ollama-sources\lfm
- **NVIDIA-Nemotron-3-Nano-4B-Q4_K_M** 2.9 GB x2: C:\Users\wirec\AppData\Local\ABUZ8 OS Portable\ABUZ8_OS_Data\models\huggingface\nvidia-nemotron-3-nano-4b | E:\ABU\00_INBOX\2026-06-11_desktop\claude projects\ABUZ8_OS_Data\models\huggingface\nvidia-nemotron-3-nano-4b
- **Qwen3.5-4B-Q4_K_M** 2.7 GB x2: D:\HermesApplianceTest\models | E:\ABU\MODELS\llm\Qwen3.5-4B
- **optimizer** 0.2 GB x13: E:\ABU\02_PROJECTS\AHMAD-1\train\run9_tristage\checkpoint-200 | E:\ABU\02_PROJECTS\AHMAD-1\train\run9_tristage\checkpoint-100 | E:\ABU\02_PROJECTS\AHMAD-1\train\run8_weakroots\checkpoint-200 | E:\ABU\02_PROJECTS\AHMAD-1\train\run8_weakroots\checkpoint-100 | E:\ABU\02_PROJECTS\AHMAD-1\train\run12_math\checkpoint-50 | E:\ABU\02_PROJECTS\AHMAD-1\train\run12_math\checkpoint-250 | E:\ABU\02_PROJECTS\AHMAD-1\train\run12_math\checkpoint-200 | E:\ABU\02_PROJECTS\AHMAD-1\train\run12_math\checkpoint-150 | E:\ABU\02_PROJECTS\AHMAD-1\train\run12_math\checkpoint-100 | E:\ABU\02_PROJECTS\AHMAD-1\train\run11_tristage\checkpoint-200 | E:\ABU\02_PROJECTS\AHMAD-1\train\run11_tristage\checkpoint-100 | E:\ABU\02_PROJECTS\AHMAD-1\train\rl2\grpo\checkpoint-200 | E:\ABU\02_PROJECTS\AHMAD-1\train\rl2\grpo\checkpoint-100
- **Qwen3-VL-4B-Instruct-Q4_K_M** 2.5 GB x2: C:\ABUZ8-Agents\brain\models | E:\ABU\MODELS\qwen3-vl-4b
- **ar_JO-kareem-medium** 0.1 GB x40: C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-mission-installed-e2e\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-livinginstalledqa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-deterministic-video-installed-1786403096\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-api-confirm-installed\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\abuz8-os\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices | E:\_ABUZ8_products\ABUZ8_OS_1.23.0_PORTABLE\ABUZ8_OS_Data\attachments\piper\voices | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\wt-dist\build-assets\voice\piper\voices | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices
- **en_GB-alan-medium** 0.1 GB x40: C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-mission-installed-e2e\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-livinginstalledqa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-deterministic-video-installed-1786403096\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-api-confirm-installed\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\abuz8-os\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices | E:\_ABUZ8_products\ABUZ8_OS_1.23.0_PORTABLE\ABUZ8_OS_Data\attachments\piper\voices | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\wt-dist\build-assets\voice\piper\voices | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices
- **en_US-hfc_female-medium** 0.1 GB x40: C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-mission-installed-e2e\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-livinginstalledqa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-deterministic-video-installed-1786403096\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-api-confirm-installed\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\abuz8-os\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices | E:\_ABUZ8_products\ABUZ8_OS_1.23.0_PORTABLE\ABUZ8_OS_Data\attachments\piper\voices | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\wt-dist\build-assets\voice\piper\voices | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices
- **de_DE-thorsten-medium** 0.1 GB x33: C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\wt-dist\build-assets\voice\piper\voices | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices
- **es_ES-davefx-medium** 0.1 GB x33: C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\wt-dist\build-assets\voice\piper\voices | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices
- **fr_FR-siwis-medium** 0.1 GB x33: C:\Users\wirec\Documents\Codex\2026-09-07\co\work\installed-data\attachments\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\voice\piper\voices | C:\Users\wirec\Documents\Codex\2026-09-03\b\work\abuz8_packaged_profile\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-winops\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-rivertest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwtest\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-pwnode2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\abuz8-os-codex-package-qa\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Roaming\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\AppData\Local\Temp\claude\E--\5040bee8-5b08-4d29-ab58-8c51a1f6865f\scratchpad\uiprofile\data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\voice\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa3-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa2-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-setup-qa-20260906\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905-r2\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-release-proof-20260905\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-honestfinish0903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-portable-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-v2-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\AppData\Local\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Roaming\abuz8-os-codex-final-20260903\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\agent-tools\wp15-stage-20261022-1425\ABUZ8 OS\attachments\piper\voices | C:\Users\wirec\agent-tools\testcopy-pms166-20261027\profile\ABUZ8_OS_Data\attachments\piper\voices | C:\Users\wirec\.work\abuz8-os-trust-fix\dist-staged\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41b\build-assets\voice\piper\voices | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\_worktrees\rel-41\build-assets\voice\piper\voices | E:\ABU\_cowork_tmp\mesh-node2-m42b\attachments\piper\voices | E:\ABU\wt-dist\dist\win-unpacked\resources\voice\piper\voices | E:\ABU\wt-dist\build-assets\voice\piper\voices | E:\ABU\ABUZ8_OS_DIST\build-assets\voice\piper\voices
- **nomic-embed-text-v1.5.f16** 0.3 GB x8: C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate-r2\win-unpacked\resources\brain | C:\Users\wirec\Documents\Codex\2026-09-05\so\outputs\ABUZ8-2.68.0-candidate\win-unpacked\resources\brain | C:\Users\wirec\AppData\Local\Programs\abuz8-os\resources\brain | E:\ABU\_worktrees\rel-41b\dist\win-unpacked\resources\brain | E:\ABU\_worktrees\rel-41b\build-assets\brain-core | E:\ABU\_worktrees\rel-41\dist\win-unpacked\resources\brain | E:\ABU\_worktrees\rel-41\build-assets\brain-core | E:\ABU\MODELS\llm\nomic-embed
- **adapter_model** 0.2 GB x9: E:\ABU\02_PROJECTS\AHMAD-1\train\e7\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\e7\checkpoint-2250 | E:\ABU\02_PROJECTS\AHMAD-1\train\e7\checkpoint-2000 | E:\ABU\02_PROJECTS\AHMAD-1\train\e6\checkpoint-1500 | E:\ABU\02_PROJECTS\AHMAD-1\train\e6\checkpoint-1250 | E:\ABU\02_PROJECTS\AHMAD-1\train\e6\checkpoint-1000 | E:\ABU\02_PROJECTS\AHMAD-1\train\e3\checkpoint-750 | E:\ABU\02_PROJECTS\AHMAD-1\train\e3\checkpoint-500 | E:\ABU\02_PROJECTS\AHMAD-1\train\e3\checkpoint-1000
- **model** 1.7 GB x2: C:\Users\wirec\.cache\huggingface\hub\models--openai--clip-vit-large-patch14-336\snapshots\55ac000197133e202aa4e8bafcd01bf5a7da6e49 | E:\ABU\MODELS\.hf_cache\hub\models--openai--clip-vit-large-patch14-336\snapshots\55ac000197133e202aa4e8bafcd01bf5a7da6e49
- **LFM2.5-2.6B-Q4_K_M** 1.7 GB x2: C:\Users\wirec\.openclaw-OPC-1\brain\models | E:\ABU\MODELS\llm\lfm2.5-2.6b
- **LFM2-1.2B-Tool-Q4_K_M** 0.7 GB x3: C:\Users\wirec\AppData\Local\Al-Buraq\runtime\brain | C:\Users\wirec\.openclaw-OPC-1\brain\models | E:\output-products\JARVIS_USB_ALL_IN_ONE\ABUZ8_JARVIS\resources\brain
- **optimizer** 0.4 GB x4: D:\ABU\backups\AHMAD-1\run7_a10\checkpoint-252 | E:\ABU\02_PROJECTS\AHMAD-1\train\run10_sft_think\checkpoint-237 | E:\ABU\02_PROJECTS\AHMAD-1\train\run10c_sft\checkpoint-26 | E:\ABU\02_PROJECTS\AHMAD-1\train\run10b_sft_think\checkpoint-237
- **slat_flow_img_dit_L_64l8p2_fp16** 1.2 GB x2: C:\Users\wirec\.cache\huggingface\hub\models--microsoft--TRELLIS-image-large\snapshots\25e0d31ffbebe4b5a97464dd851910efc3002d96\ckpts | E:\ABU\.tmp\TRELLIS-ckpts\ckpts
- **optimizer** 0.2 GB x8: C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v2_humility\checkpoint-51 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v2_humility\checkpoint-34 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_personality\checkpoint-60 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_personality\checkpoint-48 | E:\ABU\QADIR_CORE\adapters\qadir_v2_humility\checkpoint-51 | E:\ABU\QADIR_CORE\adapters\qadir_v2_humility\checkpoint-34 | E:\ABU\QADIR_CORE\adapters\qadir_v1_personality\checkpoint-60 | E:\ABU\QADIR_CORE\adapters\qadir_v1_personality\checkpoint-48
- **ss_flow_img_dit_L_16l8_fp16** 1.1 GB x2: C:\Users\wirec\.cache\huggingface\hub\models--microsoft--TRELLIS-image-large\snapshots\25e0d31ffbebe4b5a97464dd851910efc3002d96\ckpts | E:\ABU\.tmp\TRELLIS-ckpts\ckpts
- **adapter_model** 0.2 GB x8: C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v2_humility\checkpoint-51 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v2_humility\checkpoint-34 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_personality\checkpoint-60 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_personality\checkpoint-48 | E:\ABU\QADIR_CORE\adapters\qadir_v2_humility\checkpoint-51 | E:\ABU\QADIR_CORE\adapters\qadir_v2_humility\checkpoint-34 | E:\ABU\QADIR_CORE\adapters\qadir_v1_personality\checkpoint-60 | E:\ABU\QADIR_CORE\adapters\qadir_v1_personality\checkpoint-48
- **qadir_v2_humble_hf** 1.1 GB x2: C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v2_humble_hf | E:\ABU\QADIR_CORE\adapters\qadir_v2_humble_hf
- **optimizer** 0.3 GB x4: C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\iter_1\checkpoint-192 | C:\Users\wirec\GH_OPS\release\_quarantine_distilled_2026-10-13\adapters\qadir_v1_tools\checkpoint-176 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\iter_1\checkpoint-192 | E:\ABU\QADIR_CORE\adapters\qadir_v1_tools\checkpoint-176
- **optimizer** 0.1 GB x9: E:\ABU\02_PROJECTS\AHMAD-1\train\e7\checkpoint-2250 | E:\ABU\02_PROJECTS\AHMAD-1\train\e7\checkpoint-2000 | E:\ABU\02_PROJECTS\AHMAD-1\train\e7\checkpoint-1500 | E:\ABU\02_PROJECTS\AHMAD-1\train\e6\checkpoint-1500 | E:\ABU\02_PROJECTS\AHMAD-1\train\e6\checkpoint-1250 | E:\ABU\02_PROJECTS\AHMAD-1\train\e6\checkpoint-1000 | E:\ABU\02_PROJECTS\AHMAD-1\train\e3\checkpoint-750 | E:\ABU\02_PROJECTS\AHMAD-1\train\e3\checkpoint-500 | E:\ABU\02_PROJECTS\AHMAD-1\train\e3\checkpoint-1000
- **optimizer** 0.4 GB x3: E:\ABU\02_PROJECTS\AHMAD-1\train\run10c_sft\checkpoint-79 | E:\ABU\02_PROJECTS\AHMAD-1\train\run10c_sft\checkpoint-78 | E:\ABU\02_PROJECTS\AHMAD-1\train\run10c_sft\checkpoint-52
- **optimizer** 0.2 GB x5: E:\ABU\02_PROJECTS\AHMAD-1\train\run9_tristage\checkpoint-300 | E:\ABU\02_PROJECTS\AHMAD-1\train\run8_weakroots\checkpoint-300 | E:\ABU\02_PROJECTS\AHMAD-1\train\run11_tristage\checkpoint-300 | E:\ABU\02_PROJECTS\AHMAD-1\train\rl2\grpo\checkpoint-400 | E:\ABU\02_PROJECTS\AHMAD-1\train\rl2\grpo\checkpoint-300
- **model** 0.0 GB x21: C:\ZaitChrome\optimization_guide_model_store\43\E6DC4029A1E4B4C1\D6676D0667DB3EA4 | C:\Users\wirec\x-automation-tools\xprof\optimization_guide_model_store\43\E6DC4029A1E4B4C1\128BA584F0103413 | C:\Users\wirec\AppData\Local\QadirChrome\optimization_guide_model_store\43\E6DC4029A1E4B4C1\F60CBFEC55D61F82 | C:\Users\wirec\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\hermes.pre-E-20261002\browser_profiles\x_default_copy\Default\optimization_guide_model_store\43\E6DC4029A1E4B4C1\128BA584F0103413 | C:\Users\wirec\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\hermes.pre-E-20261002\browser_profiles\x_authed_copy\CDP_Profile_X\optimization_guide_model_store\43\E6DC4029A1E4B4C1\128BA584F0103413 | C:\Users\wirec\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\hermes.pre-E-20261002\browser_profiles\x_authed\Default\optimization_guide_model_store\43\E6DC4029A1E4B4C1\128BA584F0103413 | C:\Users\wirec\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Local\ChromeDev\optimization_guide_model_store\43\E6DC4029A1E4B4C1\EFC8E372B68DD9E3 | C:\Users\wirec\AppData\Local\Google\Chrome\User Data\ZaitDebug\optimization_guide_model_store\43\E6DC4029A1E4B4C1\8E790D21F4A899C3 | C:\Users\wirec\AppData\Local\Google\Chrome\User Data\optimization_guide_model_store\43\E6DC4029A1E4B4C1\C32F561EBB8C88BC | C:\Users\wirec\AppData\Local\Google\Chrome\User Data\CDP_Separate\optimization_guide_model_store\43\E6DC4029A1E4B4C1\6E96FDE7F83B91A6 | C:\Users\wirec\AppData\Local\Google\Chrome\User Data\CDP_Profile_X\optimization_guide_model_store\43\E6DC4029A1E4B4C1\128BA584F0103413 | C:\Users\wirec\AppData\Local\Google\Chrome\User Data\CDP_Final\optimization_guide_model_store\43\E6DC4029A1E4B4C1\6E96FDE7F83B91A6 | C:\Users\wirec\AppData\Local\Google\Chrome\User\optimization_guide_model_store\43\E6DC4029A1E4B4C1\4CFF31FCFDE0E90A | C:\Users\wirec\AppData\Local\ChromeDev\optimization_guide_model_store\43\E6DC4029A1E4B4C1\EED8B4997A4AED75 | C:\Users\wirec\AppData\Local\ABUZ8-SecurityDashboard-Profile\optimization_guide_model_store\43\E6DC4029A1E4B4C1\70562DBA49727789 | C:\Users\wirec\.openclaw-OPC-1\home\browser\openclaw\user-data\optimization_guide_model_store\43\E6DC4029A1E4B4C1\CA5E5C452E61200F | C:\Users\wirec\.openclaw-OPC-1\home\browser\automation\user-data\optimization_guide_model_store\43\E6DC4029A1E4B4C1\19A5BA1014A18EC7 | C:\mnt\c\Users\wirec\AppData\Local\Google\Chrome\User Data\optimization_guide_model_store\43\E6DC4029A1E4B4C1\D4EA6A6A575E3397 | C:\c\Users\wirec\AppData\Local\hermes\browser_profiles\x_profile\optimization_guide_model_store\43\E6DC4029A1E4B4C1\331F1D5F519BD40E | C:\ABUZ8-Agents\ABUZ8-OPC-1\resources\chrome-profile\optimization_guide_model_store\43\E6DC4029A1E4B4C1\FC3FB35DE1D34AEF | E:\ABU\CHROME_DEBUG_PROFILE\optimization_guide_model_store\43\E6DC4029A1E4B4C1\303D4D05908122CF
- **adapter_model** 0.3 GB x3: E:\ABU\02_PROJECTS\AHMAD-1\train\g4_rl\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\g4_morph\lora | E:\ABU\02_PROJECTS\AHMAD-1\train\g4_math\lora
- **hubert_base** 0.4 GB x2: C:\Users\wirec\rvc-pipeline\assets\hubert_base | E:\ABU\MODELS\.hf_cache\hub\models--facebook--hubert-base-ls960\snapshots\dba3bb02fda4248b6e082697eee756de8fe8aa8a
- **sam_vit_b_01ec64** 0.4 GB x2: C:\Users\wirec\AppData\Local\Programs\ComfyUI\resources\ComfyUI\models\sams | E:\ABU\ComfyUI\models\sams
- **isnet-general-use** 0.2 GB x3: C:\Users\wirec\AppData\Local\Programs\LotVue360\app\models\rembg | C:\Users\wirec\AppData\Local\LotVue360\app\models\rembg | C:\Users\wirec\.u2net

## Headers not read

- E:\ABU\MODELS\controlnet\OpenPoseXL2.safetensors: ValueError: safetensors header too big
- E:\ABU\MODELS\HunyuanVideo-Avatar\ckpts\text_encoder_2\model.safetensors: ValueError: safetensors header too big
