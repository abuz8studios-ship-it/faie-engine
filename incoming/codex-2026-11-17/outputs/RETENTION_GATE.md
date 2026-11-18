# DeepSeek selected-model retention gate

4 of 4 completed requests passed. Four cases were frozen before the first request.

| Seed | Input tokens | Cached tokens | Output tokens | Wall seconds | Exact fields | Available RAM range (GiB) | GPU 0 / 1 peak (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8193 | 7,576 | 0 | 17 | 50.30 | 4/4 | 59.65–60.37 | 24,373 / 22,936 |
| 8194 | 7,536 | 0 | 17 | 48.72 | 4/4 | 58.30–59.77 | 24,373 / 22,936 |
| 32769 | 30,356 | 0 | 17 | 191.16 | 4/4 | 57.61–58.76 | 24,373 / 22,936 |
| 32770 | 30,276 | 0 | 17 | 174.27 | 4/4 | 58.23–60.91 | 24,373 / 22,936 |

## Method

Each synthetic registry used a distinct seed. Three requested codes occurred near 3%, 50% and 97% of the rows. A fourth ID was absent. The query shuffled their order. The grader required a JSON array of four exact strings in order, with leading zeros preserved, and a normal stop. An independent verifier rebuilds the answer key from the prompt rows and checks the recorded grades and response model.

The client sent non-streaming requests through the local front on port 8310 to the resident DeepSeek model. Temperature was zero, thinking was disabled and the output limit was 96 tokens. Wall time spans the HTTP request and response. The input column uses server usage. The fixture’s approximate sizing used the pack vocabulary and merges.

The runner sampled machine-wide available RAM and GPU memory at request boundaries and approximately every two seconds. Peaks between samples can be missed. These measurements include other processes. This gate tests short structured retrieval in English. Full-window recall, long generated output, sustained memory behavior and cancellation require separate tests.

## Client configuration

The Hermes configuration at E:/ABU/HERMES/home/config.yaml points to port 8310, selects deepseek-v4.1-flash and sets DeepSeek context_length to 65,536. Its model section sets max_tokens to 48,000. The OpenClaw OPC-1 configuration also points to port 8310 and selects the same model, with contextWindow 65,536 and maxTokens 8,192. This check inspected configuration on disk. Live client tool workflows and effective output capacity were outside this run.
