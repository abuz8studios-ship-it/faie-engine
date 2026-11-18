import hashlib
import json
import random
from pathlib import Path
from tokenizers import ByteLevelBPETokenizer

out = Path("outputs")
config = json.loads(Path("E:/ABU/FAIE2/registry/exclusive_models/deepseek.json").read_text())
directory = Path(config["tokenizer"])
tokenizer = ByteLevelBPETokenizer(str(directory / "vocab.json"), str(directory / "merges.txt"))
cases = []
for target in (8192, 32768):
    for trial in (1, 2):
        seed = target + trial
        rng = random.Random(seed)
        rows, seen = [], set()
        size = 0
        while size < target - 90:
            key = f"R{rng.randrange(10**8):08d}"
            if key in seen:
                continue
            seen.add(key)
            value = f"{rng.randrange(10**8):08d}"
            line = f"{key} = {value}\n"
            rows.append((key, value, line))
            size += len(tokenizer.encode(line, add_special_tokens=False).ids)
        picks = [rows[int((len(rows)-1)*fraction)] for fraction in (.03,.50,.97)]
        missing = "R00000000"
        assert missing not in seen
        queries = [(k,v) for k,v,_ in picks] + [(missing,"ABSENT")]
        rng.shuffle(queries)
        prompt = ("Registry follows. Each row maps one ID to its code.\n"
                  + "".join(line for _,_,line in rows)
                  + "Look up these IDs in order: " + ", ".join(k for k,_ in queries)
                  + ". Return one JSON array of four strings. Preserve leading zeros. Use ABSENT for missing IDs. No explanation.")
        cases.append(dict(seed=seed, target=target, prompt=prompt,
                          expected=[v for _,v in queries], ids=[k for k,_ in queries],
                          approx_content_tokens=len(tokenizer.encode(prompt,add_special_tokens=False).ids)))
data = json.dumps(cases,indent=2).encode()
(out/"frozen-cases.json").write_bytes(data)
print(hashlib.sha256(data).hexdigest(), [case["approx_content_tokens"] for case in cases])


