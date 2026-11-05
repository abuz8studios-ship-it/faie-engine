# BATON — FAIE universal, Frankenstein direction
Date: 2026-11-04 (time in filename approximate)
Status: PARTIAL — direction corrected by Ahmad; nothing built since BATON_2026-11-04_1358.
Working dir: E:\ABU\FAIE2\serve
Subject folder: E:\ABU\FAIE2

## Snapshot
- Read in order: this file; E:\ABU\FAIE2\BATON_2026-11-04_1358.md (live state, measured numbers, traps); E:\ABU\FAIE2\product\18_FULL_REPORT_2026-11-04.md.
- Files touched since 1358: none except this baton and the memory pointer.
- Repo: not a repo. Running at 13:58: :8310 front, :8311 Flash-Next both GPUs ctx 262144, :8320 evolve; :8300 27B and :8312 GLM down. Re-check before quoting.

## What Ahmad said
Universal does NOT mean building every piece for every model. Merge, port and Frankenstein what already works: mStrata, Strata, Frida, FreeToken, Pinocchio, ThunderKitten, Ollama, SGLang, vLLM, Mojo/Modular/Max, others. He wants all four brains (27B, Flash-Next, DeepSeek Flash, GLM Flash) runnable. He cites 400-500 tok/s and 16 concurrent 1M-context sessions elsewhere [not verified]. He is angry that only one brain runs.

## Direction
FAIE is the one front door with one load/unload control. Behind it each model runs on the fastest proven engine. Keep ours: speculation, parking, journal, watchdog, AIME gate. A piece enters only after beating the current one here, measured twice, with a licence check.

## On disk (quick check, not a sweep)
Found: E:\ABU\MODELS\vllm-env (untested), E:\ABU\llama.cpp, E:\ABU\MODELS\ollama-store, torch, transformers, WSL, Docker, E:\ABU\FAIE2\engine\glm, engine\ds41, E:\ABU\FAIE2\reference. Not found in folders checked: SGLang, Mojo/Max, mStrata, Strata, Frida, FreeToken, Pinocchio, ThunderKitten; ask Ahmad where they live.

## End goal — result expected
One command loads any of the four brains and front :8310 serves it; 27B reaches 262K; concurrency measured; sheet beaten twice by measurement.

## Next step — do this first
Ask Ahmad: start with the one control plus a vLLM 4-bit 27B test? His reply was not received. Do not swap the live brain before he answers.

## Then
1. Extend E:\ABU\FAIE2\serve\switch_brain.ps1 to four brains.
2. Test 27B 4-bit on vLLM with the same prompts: speed, 262K, 16 concurrent, quality.
3. Move GLM and DeepSeek to the fastest existing engine.

## Traps
- 71.7 KB per position: 1M is about 72 GB, 16 sessions about 1.1 TB, on 64 GB of VRAM; ask for the setup behind the claim.
- Flash-Next fills both cards; testing anything else takes the agents' brain down.
- Other traps in the 1358 baton.

## NONOs (read before acting)
All NONOs in the 1358 baton apply. Ask Ahmad first before deleting, re-downloading, posting, committing, printing secrets, or stopping the live brain. Answer his question before building. Measure twice. Check disk first. Never post FAIE2 publicly. Three strikes. Claim done only with proof.

## Pickup prompt
> You are picking up FAIE universal. Last state: Flash-Next live, Ahmad ordered merging existing engines instead of hand-building. Next step: ask whether to start with the one control plus a vLLM 4-bit 27B test. End goal: all four brains behind one front door, measured. Ask Ahmad first before stopping the live brain. Full brief: E:\ABU\FAIE2\BATON_2026-11-04_1430_UNIVERSAL.md. Read it, confirm against disk, then run the next step.
