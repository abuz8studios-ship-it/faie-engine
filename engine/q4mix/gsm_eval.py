"""Short GSM8K quality check (openai/gsm8k test split, first N problems), greedy, drafter on, one engine build.
  python gsm_eval.py <out.json> [N]    env FAIE2_DLL picks the engine, GSM_MODEL the target GGUF.
Prompt: chat template (thinking off if the template supports it), question + 'Reason briefly, then end with
"#### <number>".'  Score: the number after the last '####' (else the last number) == the reference answer."""
import json, os, re, sys, time
sys.path.insert(0, r"E:\ABU\FAIE2\tests"); sys.path.insert(0, r"E:\ABU\FAIE2\serve")
from faie2 import Faie2
from faie2_tok import QwenTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ["GSM_MODEL"]
DRAFT = r"E:\ABU\MODELS\llm\qwen3.8-27b-dflash\dflash-Qwen3.8-27B-Q8_0.gguf"
TOKQ6 = r"E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Qwen3.8-27B-ABLITERATED-Q6_K.gguf"   # cached tokenizer (same vocab, checked)
EOS = set(json.load(open(r"E:\ABU\FAIE2\oracle\bench_prompts_q6k.json", encoding="utf-8"))["eos"])
NMAX = int(os.environ.get("GSM_NMAX", "768"))
out_path = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
data = json.load(open(os.path.join(HERE, "gsm8k_test.json"), encoding="utf-8"))[:N]
tok = QwenTokenizer(TOKQ6)
src = getattr(tok, "template_src", "") or ""
kw = {"enable_thinking": False}
def num(s):
    s = s.replace(",", "").replace("$", "")
    m = re.findall(r"####\s*(-?\d+(?:\.\d+)?)", s)
    if not m: m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if not m: return None
    v = m[-1]; return v[:-2] if v.endswith(".0") else v.rstrip("0").rstrip(".") if "." in v else v
eng = Faie2(); eng.load(MODEL, max_ctx=4096); eng.load_drafter(DRAFT); eng.use_graphs(True)
res = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "dll": eng.lib._name, "model": MODEL, "draft": DRAFT, "n": N,
       "nmax": NMAX, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "items": []}
correct = 0; t_all = time.perf_counter(); gen_tok = 0
for k, ex in enumerate(data):
    msgs = [{"role": "user", "content": ex["question"] + '\nReason briefly, then end with "#### <number>".'}]
    ids = tok.encode(tok.render(msgs, add_generation_prompt=True, **kw))
    eng.reset(); pre = ids[:-1]
    for i in range(0, len(pre), 64): eng.forward(pre[i:i + 64], want_logits=False)
    eng.spec_begin(ids[-1]); out = []
    while len(out) < NMAX and not any(t in EOS for t in out):
        emit, _ = eng.spec_step(); out += emit
    stop = next((i for i, t in enumerate(out) if t in EOS), None)
    out = out[:NMAX] if stop is None else out[:stop]
    text = tok.decode(out); pred = num(text); ok = pred is not None and pred == ex["answer"]
    correct += ok; gen_tok += len(out)
    res["items"].append({"i": ex["i"], "ref": ex["answer"], "pred": pred, "ok": ok, "tokens": len(out), "tail": text[-160:]})
    print(f"{k + 1:3d}/{N} ok={ok} pred={pred} ref={ex['answer']} tok={len(out)}  running {correct}/{k + 1}", flush=True)
res["correct"] = correct; res["accuracy"] = round(correct / N, 4); res["gen_tokens"] = gen_tok
res["wall_s"] = round(time.perf_counter() - t_all, 1)
res["rendered_example"] = tok.render([{"role": "user", "content": "Q"}], add_generation_prompt=True, **kw)[-120:]
json.dump(res, open(out_path, "w", encoding="utf-8"), indent=1)
print(f"GSM8K first {N}: {correct}/{N} = {res['accuracy']}  ({gen_tok} tokens, {res['wall_s']} s)")
