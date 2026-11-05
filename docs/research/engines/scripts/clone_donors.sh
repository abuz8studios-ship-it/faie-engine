#!/usr/bin/env bash
# Shallow source clones of donor engines. Nothing is built or executed. Skips any folder that already exists.
D=/e/ABU/FAIE2/reference/donors; mkdir -p "$D"; L="$D/CLONE_LOG.tsv"
export GIT_LFS_SKIP_SMUDGE=1 GIT_TERMINAL_PROMPT=0
for r in Niko1221/Strata simplexai-labs/PolyStrata FlashML-org/FreeToken mw00/project-maya perkel666/MegaCapybara kvcache-ai/ktransformers ggml-org/llama.cpp vllm-project/vllm vllm-project/vllm-omni sgl-project/sglang NVIDIA/TensorRT-LLM ai-dynamo/dynamo modular/modular flashinfer-ai/flashinfer HazyResearch/ThunderKittens turboderp-org/exllamav3 LMCache/LMCache ollama/ollama ml-explore/mlx-lm; do
  n=${r#*/}; t="$D/$n"
  if [ -e "$t" ]; then printf '%s\tskipped-exists\n' "$r" >> "$L"; continue; fi
  if git clone --quiet --depth 1 --no-recurse-submodules "https://github.com/$r.git" "$t" 2>>"$D/clone_errors.log"; then
    printf '%s\t%s\t%s\t%s\n' "$r" "$(git -C "$t" rev-parse --short HEAD)" "$(git -C "$t" log -1 --format=%cs)" "$(du -sh "$t" | cut -f1)" >> "$L"
  else printf '%s\tFAILED\n' "$r" >> "$L"; fi
done
echo done; cat "$L"; du -sh "$D"
