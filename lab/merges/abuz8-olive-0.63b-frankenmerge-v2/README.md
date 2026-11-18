---
base_model: []
library_name: transformers
tags:
- mergekit
- merge

---
# abuz8-olive-0.63b-frankenmerge-v2

This is a merge of pre-trained language models created using [mergekit](https://github.com/cg123/mergekit).

## Merge Details
### Merge Method

This model was merged using the Passthrough merge method.

### Models Merged

The following models were included in the merge:
* models/Qwen__Qwen2.5-0.5B-Instruct
* models/MadeAgents__Hammer2.0-0.5b

### Configuration

The following YAML configuration was used to produce this model:

```yaml
# Passthrough Frankenmerge (same lineage): layers 0-15 of Qwen2.5-0.5B-Instruct, then layers 8-23 of Hammer2.0-0.5b
# (a fine-tune of that Instruct model) -> one 32-layer, ~0.63B model. No weights are blended; layers 8-15 appear twice.
merge_method: passthrough
slices:
  - sources:
      - model: models/Qwen__Qwen2.5-0.5B-Instruct
        layer_range: [0, 16]
  - sources:
      - model: models/MadeAgents__Hammer2.0-0.5b
        layer_range: [8, 24]
tokenizer_source: base
dtype: bfloat16

```
