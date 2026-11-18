# FAIE runtime foundation — 2026-11-16

The immediate road is a strong local text/vision reasoning model for Hermes and
OpenClaw. Speech, image and video generation remain in scope; their assets are
inventoried and retained. They need modality-specific adapters and end-to-end
gates. A vision-language model that writes text is not an image/video generator.

## What exists and was changed

- Native CUDA model execution, weight loaders, tokenizers/templates, local HTTP
  serving, explicit model routing and GPU ownership checks already exist.
- The imported Maya/Strata core supplies the current GLM and DeepSeek native
  paths. Its MIT provenance is retained; compiling it under a FAIE binary name
  is not a claim of independently inventing that core.
- The new agent runtime executes structured tools and external verifiers. Its
  coordinator dispatches independent tasks into separate workspaces.
- The DeepSeek high-level switch now uses `serve_ds4.ps1` and
  `engine/core/build-faie/faie-ds4.exe` on :8315. It previously selected the
  external generic server path. `faie.ps1 run deepseek` now accepts this option.
- The watchdog includes DeepSeek and recognizes :8315 when checking for a live
  brain. The installed watchdog task was found stopped and was started.
- Agent configuration changes are scoped to the local provider and selected
  defaults, preserve unrelated settings, back up originals, reject concurrent
  changes and roll back owned writes if the second file fails. `--make-default`
  changes Hermes' formerly cloud default and disables its fallback chain.
- OpenClaw's stale model label is corrected. Its former 48,000-token output cap
  is replaced with an 8192-token operational cap. That cap is a client setting,
  not proof of sustained output capacity or the model's trained output limit.

## Registry and reproducibility

`registry/runtime_profiles.json` registers the two currently measured runtime
profiles: model ID, binary, configuration, source directories, direct health
URL, context fields, provenance and evidence paths. It supplements the existing
front-door registry. It does not replace the server's loader or add new model
architectures by listing their names.

`tools/faie_catalog.py` validates model/binary identity against native config,
context against that config and the declared profile limit, and local-only
health endpoints. It records binary/config/registry/inventory hashes and can
probe each backend directly, avoiding the front door's cached availability.
Direct health must report a matching integer context; missing or mismatched context is rejected.
Its complete model inventory keeps unprofiled artifacts visible without falsely
claiming support. Output capacity, context admission, long-context quality,
generation quality, speed and memory require separate measurements.

```powershell
python .\tools\faie_catalog.py --manifest .\registry\runtime_profiles.json `
  --inventory C:\path\to\model_inventory_all_drives\models.json `
  --out C:\path\to\new-catalog.json --probe
```

Runtime profiles currently register GLM and DeepSeek. This is not universal
architecture support. The dedicated 27B and Flash-Next paths still exist; their
broader context/agent gates remain separate. The registry is a CLI validation and
audit layer; the existing front-door backend registry remains the serving router.

## Scientific gate for any proposed optimization

1. State the change and prediction before measuring; preserve the champion.
2. Record exact weights/quantization, engine build, hardware, context, prompts,
   decoding settings, budgets and ordering. Record what was actually counted.
3. Check correctness and task completion with external evaluators the candidate
   cannot modify. A model's explanation or confidence is not verification.
4. Repeat matched workloads, including negative results and failures. Separate
   inference speed, end-to-end task time and aggregate concurrency.
5. Promote only after the declared gate; retain a working rollback. Report
   limits and provenance. Weight training and harness changes are different.

The Arabic root/pattern and station ideas can motivate modular design and
testable hypotheses about residency, speculation, representation or scheduling.
They do not establish a universal speed or intelligence gain. The earlier
ratio/π experiment did not establish a useful gain. No unsupported mathematical
or religious derivation is used as an optimization result.

## Remaining work

DeepSeek declares a 1,048,576-token model context; its current service is
configured for 65,536. The current recall check reaches approximately 36,833
prompt tokens. GLM declares 1,048,576, is configured for 262,144, and passed the
128,000-token input/tool check. These limits are deliberately separate. No 128K
generated-output result is established.

The separate full-attention host-cache candidate compiled, but has not run a
GPU gate or been promoted. It changes cache placement without evicting target
history. Host-mapped CUDA memory can support a capacity experiment but may be
much slower over PCIe; this is not a demonstrated speed gain. See NVIDIA's
[memory guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/understanding-memory.html).

Broad held-out software tasks, full trained-context quality/stability, sustained
output limits, multimodal generation adapters, autonomous checkpoint recovery,
and verified GRPO/weight improvement remain unfinished. No Opus/Fable/Astra
parity or globally smartest-model claim is established by the small local gates.
