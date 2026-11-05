"""GLM-5.3-Flash route profile: how skewed is expert routing, and what VRAM hit rate does a
frequency-ranked resident set buy on HELD-OUT prompts?

  py -3.11 route_profile.py run      # generate with faie_glm.exe, FG_ROUTE_LOG per prompt
  py -3.11 route_profile.py analyze  # rank on set A, score on set B, write route_profile.json

Logs: routes/<name>.log lines "phase pos layer e0..e7" (phase p=prefill, d=decode).
"""
import json, os, subprocess, sys, time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
UP = r'E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\upstream'
EXE = os.path.join(HERE, 'faie_glm.exe')
OUT = os.path.join(HERE, 'routes')
N_EXP, TOPK, CAP = 288, 8, 160

A = {  # ranking set
    'code_prime': 'Write a Python function that checks whether a number is prime.',
    'explain_tf': 'Explain how a transformer neural network works in simple terms.',
    'ar_capital': 'ما هي عاصمة فلسطين؟ أجب بالتفصيل.',
    'math_lin': 'Solve: if 3x + 7 = 22, what is x? Show your steps.',
    'json_car': 'Return a JSON object describing a car with make, model, year and color.',
    'poem_ocean': 'Write a short poem about the ocean at night.',
    'econ_infl': 'What are the main causes of inflation?',
    'tr_ar': 'Translate to Arabic: The engine runs faster when the experts stay in memory.',
}
B = {  # held-out scoring set, never used for ranking
    'bash_backup': 'Write a bash script that backs up a folder every night.',
    'ar_root': 'اشرح لي معنى الجذر الثلاثي في اللغة العربية.',
    'tri_area': 'A triangle has sides 3, 4 and 5. What is its area?',
    'heist': 'Summarize the plot of a heist movie in three sentences.',
}


def ids_for(text):
    import jinja2
    from tokenizers import Tokenizer
    tpl = jinja2.Environment(extensions=['jinja2.ext.loopcontrols']).from_string(open(os.path.join(UP, 'chat_template.jinja'), encoding='utf-8').read())
    s = tpl.render(messages=[{'role': 'user', 'content': text}], add_generation_prompt=True)
    tok = Tokenizer.from_file(os.path.join(UP, 'tokenizer.json'))
    return tok.encode(s, add_special_tokens=False).ids


def run():
    os.makedirs(OUT, exist_ok=True)
    for name, text in {**A, **B}.items():
        log = os.path.join(OUT, name + '.log')
        if os.path.exists(log) and os.path.getsize(log) > 0:
            print('skip', name); continue
        ids = ids_for(text)
        n_new = CAP - len(ids)
        env = dict(os.environ, FG_ROUTE_LOG=log)
        t0 = time.time()
        r = subprocess.run([EXE, ','.join(map(str, ids)), str(n_new), '0.6', '0.95'],
                           env=env, capture_output=True, text=True, errors='replace')
        tail = [l for l in r.stdout.splitlines() if 'tok/s' in l]
        print(f'{name}: prompt {len(ids)} new {n_new} rc={r.returncode} {time.time()-t0:.0f}s {tail[-1] if tail else r.stdout[-300:]}',
              flush=True)


def load(names, phase='d'):
    picks = []  # (name, pos, layer, [experts])
    for n in names:
        for line in open(os.path.join(OUT, n + '.log')):
            f = line.split()
            if len(f) == 11 and f[0] in phase:
                picks.append((n, int(f[1]), int(f[2]), list(map(int, f[3:]))))
    return picks


def analyze():
    rank_picks = load(A, 'pd')
    test_picks = load(B, 'd')
    layers = sorted({p[2] for p in rank_picks})
    freq = defaultdict(Counter)
    for _, _, il, ex in rank_picks:
        freq[il].update(ex)
    res = {'layers': len(layers), 'rank_tokens': len({(p[0], p[1]) for p in rank_picks}),
           'test_tokens': len({(p[0], p[1]) for p in test_picks}), 'capacity': {}}
    for frac in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60):
        k = round(N_EXP * frac)
        hot = {il: {e for e, _ in freq[il].most_common(k)} for il in layers}
        hit = sum(e in hot[il] for _, _, il, ex in test_picks for e in ex)
        tot = sum(len(ex) for *_, ex in test_picks)
        res['capacity'][f'{frac:.2f}'] = round(hit / tot, 4)
    # adaptive cache (Strata-style): per layer K slots, seeded with the profile's top-K, LRU swap-in on a miss,
    # replayed over each held-out conversation in order. Hit = the expert was resident when the token needed it.
    res['adaptive'] = {}
    for frac in (0.10, 0.20, 0.30, 0.40):
        k = round(N_EXP * frac)
        hit = tot = 0
        for n in B:
            cache = {il: {e: 0 for e, _ in freq[il].most_common(k)} for il in layers}
            tick = 0
            for _, pos, il, ex in sorted(p for p in test_picks if p[0] == n):
                c = cache[il]
                tick += 1
                for e in ex:
                    tot += 1
                    if e in c:
                        hit += 1
                    else:
                        del c[min(c, key=c.get)]
                    c[e] = tick
        res['adaptive'][f'{frac:.2f}'] = round(hit / tot, 4)
    # in-sample skew: share of picks held by the top 40% of experts (ranking set itself)
    ins = []
    for il in layers:
        c = freq[il]; tot = sum(c.values())
        ins.append(sum(v for _, v in c.most_common(round(N_EXP * 0.4))) / tot)
    res['in_sample_top40_share'] = round(sum(ins) / len(ins), 4)
    # temporal reuse on test decode: experts shared with the previous token, same layer
    prev, share, cnt = {}, 0, 0
    for n, pos, il, ex in sorted(test_picks):
        key = (n, il)
        if key in prev and prev[key][0] == pos - 1:
            share += len(set(ex) & prev[key][1]); cnt += 1
        prev[key] = (pos, set(ex))
    res['consecutive_overlap_of_8'] = round(share / max(cnt, 1), 3)
    res['uniform_overlap_of_8'] = round(TOPK * TOPK / N_EXP, 3)
    json.dump({**res, 'freq': {il: dict(freq[il]) for il in layers}},
              open(os.path.join(HERE, 'route_profile.json'), 'w'))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'run': run, 'analyze': analyze}[sys.argv[1]]()
