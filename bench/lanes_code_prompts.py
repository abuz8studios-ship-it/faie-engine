"""Eight different coding tasks, tokenized with the 27B's chat template (thinking off), for the lanes speed run.
Writes bench/lanes_code_prompts.json: [[name, token ids], ...]. Our own prompts; rivals' numbers stay "published".
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "serve"))
from faie2_tok import QwenTokenizer  # noqa: E402

MODEL = r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf"
SYS = "You are a senior engineer. Reply with code only, in one fenced block, no commentary."
TASKS = {
    "js_terrain": "Write a JavaScript module for a Three.js scene that builds a 200x200 heightmap terrain from layered sine noise, with vertex colors by height and a function to sample the height at (x, z).",
    "js_daycycle": "Write a JavaScript module for a Three.js scene that runs a 60 second day and night cycle: sun and moon directional lights on a circular path, sky color interpolation, and a HUD clock element updated each frame.",
    "js_player": "Write a JavaScript module for a Three.js scene with a WASD player controller: capsule mesh, acceleration and friction, jump with gravity, ground clamping against a getHeight(x, z) function, and a third-person follow camera.",
    "js_trees": "Write a JavaScript module for a Three.js scene that scatters 400 instanced trees (trunk and cone canopy) with InstancedMesh, random scale and rotation, skipping positions where getHeight(x, z) is below the water level.",
    "py_lru": "Write a Python module implementing a thread-safe LRU cache class with get, put, delete, a max size, per-entry TTL, hit and miss counters, and a decorator that memoizes a function with it. Include type hints and docstrings.",
    "py_csv": "Write a Python script that reads a large CSV of orders in chunks, validates each row (types, required fields, date format), aggregates revenue by month and by customer, and writes two summary CSV files. Use only the standard library and argparse.",
    "ts_queue": "Write a TypeScript class for an async job queue with a concurrency limit, per-job retries with exponential backoff, cancellation by id, and typed events for started, succeeded, failed and drained.",
    "c_ring": "Write a C implementation of a lock-free single-producer single-consumer ring buffer with init, push, pop, size and free functions, using C11 atomics, plus a small main that tests it with two threads.",
}

tok = QwenTokenizer(MODEL)
out = []
for name, task in TASKS.items():
    text = tok.render([{"role": "system", "content": SYS}, {"role": "user", "content": task}], enable_thinking=False)
    ids = tok.encode(text)
    out.append([name, ids])
    print(name, len(ids), repr(text[-60:]))
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lanes_code_prompts.json")
json.dump(out, open(path, "w"))
print("saved", path)
