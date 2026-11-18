---
base_model: []
library_name: transformers
tags:
- mergekit
- merge

---
# abuz8-olive-0.5b-slerp

This is a merge of pre-trained language models created using [mergekit](https://github.com/cg123/mergekit).

## Merge Details
### Merge Method

This model was merged using the [SLERP](https://en.wikipedia.org/wiki/Slerp) merge method.

### Models Merged

The following models were included in the merge:
* models/Qwen__Qwen2.5-Coder-0.5B-Instruct
* models/Qwen__Qwen2.5-0.5B-Instruct

### Configuration

The following YAML configuration was used to produce this model:

```yaml
# SLERP: spherical blend of two same-architecture models. t=0 -> first model, t=1 -> second.
# General chat (Qwen2.5-0.5B-Instruct) x coder (Qwen2.5-Coder-0.5B-Instruct); attention leans general early, coder late.
merge_method: slerp
base_model: models/Qwen__Qwen2.5-0.5B-Instruct
slices:
  - sources:
      - model: models/Qwen__Qwen2.5-0.5B-Instruct
        layer_range: [0, 24]
      - model: models/Qwen__Qwen2.5-Coder-0.5B-Instruct
        layer_range: [0, 24]
parameters:
  t:
    - filter: self_attn
      value: [0, 0.5, 0.3, 0.7, 1]
    - filter: mlp
      value: [1, 0.5, 0.7, 0.3, 0]
    - value: 0.5
dtype: bfloat16

```
