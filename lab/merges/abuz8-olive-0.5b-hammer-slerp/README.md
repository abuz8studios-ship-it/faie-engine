---
base_model: []
library_name: transformers
tags:
- mergekit
- merge

---
# abuz8-olive-0.5b-hammer-slerp

This is a merge of pre-trained language models created using [mergekit](https://github.com/cg123/mergekit).

## Merge Details
### Merge Method

This model was merged using the [SLERP](https://en.wikipedia.org/wiki/Slerp) merge method.

### Models Merged

The following models were included in the merge:
* models/MadeAgents__Hammer2.0-0.5b
* models/Qwen__Qwen2.5-0.5B-Instruct

### Configuration

The following YAML configuration was used to produce this model:

```yaml
# SLERP (proof merge): Qwen2.5-0.5B-Instruct x Hammer2.0-0.5b (MadeAgents function-calling fine-tune of the same
# Instruct model; license cc-by-nc-4.0, local lab use). Same lineage, so the blend stays coherent. t=0.5 everywhere.
# Hammer's vocab is 151665 vs 151936: the merged model takes the base (Instruct) tokenizer and embedding size.
merge_method: slerp
base_model: models/Qwen__Qwen2.5-0.5B-Instruct
slices:
  - sources:
      - model: models/Qwen__Qwen2.5-0.5B-Instruct
        layer_range: [0, 24]
      - model: models/MadeAgents__Hammer2.0-0.5b
        layer_range: [0, 24]
parameters:
  t: 0.5
tokenizer_source: base
dtype: bfloat16

```
