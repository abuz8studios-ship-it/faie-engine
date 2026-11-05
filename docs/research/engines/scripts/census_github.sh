#!/usr/bin/env bash
# Census of inference engines on GitHub, by stars. Public data only.
OUT="$(dirname "$0")/../census_github_raw.tsv"; : > "$OUT"
for q in "llm inference engine" "llm serving" "inference server gpu" "local llm runtime" "gguf inference" "mixture of experts inference" "speculative decoding llm" "llm inference windows" "diffusion model serving" "video generation inference server" "inference compiler gpu" "cuda inference kernels" "topic:llm-inference" "topic:llm-serving" "topic:inference-engine" "topic:model-serving" "topic:llamacpp" "topic:vllm"; do
  gh search repos "$q" --sort stars --limit 60 --json fullName,stargazersCount,license,pushedAt,language,description \
    --jq '.[] | [.fullName,.stargazersCount,(.license.key // "none"),(.pushedAt|.[0:10]),(.language // "none"),((.description // "")|gsub("[\t\n]";" ")|.[0:120])] | @tsv' >> "$OUT" 2>/dev/null
  sleep 2.5
done
sort -t$'\t' -k1,1 -u "$OUT" | sort -t$'\t' -k2,2 -n -r > "${OUT%.tsv}_unique.tsv"
wc -l "${OUT%.tsv}_unique.tsv"
