"""Fetch the Bench Lab suites once into lab/data/*.jsonl (free HF datasets, no token needed).
  python lab/fetch_data.py            # every suite
Each line is one item with the fields bench_lab.py reads. GSM8K reuses engine/q4mix/gsm8k_test.json (same items as the
q4mix GSM runs) so Lab numbers line up with earlier runs."""
import json, pathlib, sys
from datasets import load_dataset
HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "data"; OUT.mkdir(exist_ok=True)

def dump(name, rows):
    p = OUT / f"{name}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows), "->", p)

def gsm8k():
    src = HERE.parent / "engine" / "q4mix" / "gsm8k_test.json"
    rows = json.loads(src.read_text(encoding="utf-8"))
    dump("gsm8k", [{"id": r["i"], "question": r["question"], "answer": r["answer"]} for r in rows])

def mmlu_pro():
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    # fixed subset: first 20 questions of each of the 14 categories (280), stable order
    by = {}
    for r in ds:
        by.setdefault(r["category"], [])
        if len(by[r["category"]]) < 20:
            by[r["category"]].append({"id": r["question_id"], "category": r["category"], "question": r["question"],
                                      "options": r["options"], "answer": r["answer"]})
    rows = [x for c in sorted(by) for x in by[c]]
    dump("mmlu_pro", rows)

def humaneval():
    ds = load_dataset("openai/openai_humaneval", split="test")
    dump("humaneval", [{"id": r["task_id"], "prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"]} for r in ds])

def mbpp():
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
    dump("mbpp", [{"id": r["task_id"], "prompt": r["prompt"], "tests": r["test_list"], "imports": r["test_imports"]} for r in ds])

def ifeval():
    ds = load_dataset("google/IFEval", split="train")
    dump("ifeval", [{"id": r["key"], "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]} for r in ds])

def aime():
    rows = []
    for name, split in (("HuggingFaceH4/aime_2024", "train"), ("MathArena/aime_2025", "train")):
        try:
            ds = load_dataset(name, split=split)
        except Exception as e:
            print("skip", name, type(e).__name__); continue
        for i, r in enumerate(ds):
            q = r.get("problem") or r.get("question"); a = str(r.get("answer")).strip()
            rows.append({"id": f"{name.split('/')[-1]}-{r.get('id', i)}", "question": q, "answer": a})
    dump("aime", rows)

if __name__ == "__main__":
    want = sys.argv[1:] or ["gsm8k", "mmlu_pro", "humaneval", "mbpp", "ifeval", "aime"]
    for w in want:
        try: globals()[w]()
        except Exception as e: print("FAILED", w, type(e).__name__, str(e)[:300])
