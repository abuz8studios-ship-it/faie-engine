"""Al-Baqarah (surah 2): every letter, word, root, noun, verse ending and phonetic class, counted.

  python -I baqarah_counts.py <data_dir> <quran-morphology.txt> <out.json>

Conventions are those of E:\\ABU\\FAIE2\\research\\AYAT_AL_KURSI_STRUCTURE.md §A.2. Before counting the surah, the script
must reproduce that file's Ayat al-Kursi (2:255) numbers exactly; any miss stops it (the gate).
Every number is COMPUTED from the text. The fitted laws (Zipf, Heaps) describe the text's statistics; they make no claim
about meaning. Phonetic classes are the TRADITIONAL tajweed letter attributes, applied letter by letter.
"""

import collections
import hashlib
import json
import math
import os
import statistics
import sys

sys.stdout.reconfigure(encoding="utf-8")

HAMZA_FORMS = "ءآأؤإئ"
BASE = HAMZA_FORMS + "ابةتثجحخدذرزسشصضطظعغفقكلمنهوىي"   # L1 alphabet: 36 code points
ALIF_WASLA = "\u0671"
DAGGER_ALIF = "\u0670"
SHADDA = "\u0651"

ABJAD = {"ا": 1, "ب": 2, "ج": 3, "د": 4, "ه": 5, "و": 6, "ز": 7, "ح": 8, "ط": 9, "ي": 10, "ك": 20, "ل": 30, "م": 40,
         "ن": 50, "س": 60, "ع": 70, "ف": 80, "ص": 90, "ق": 100, "ر": 200, "ش": 300, "ت": 400, "ث": 500, "خ": 600,
         "ذ": 700, "ض": 800, "ظ": 900, "غ": 1000,
         "ء": 1, "أ": 1, "إ": 1, "آ": 1, "ؤ": 6, "ئ": 10, "ى": 10, "ة": 5, ALIF_WASLA: 1}

# 29-symbol phonetic alphabet: every hamza form is the hamza; ة is pronounced ت in connected reading; ى is a long alif
MERGE = {"أ": "ء", "إ": "ء", "آ": "ء", "ؤ": "ء", "ئ": "ء", "ة": "ت", "ى": "ا"}

# TRADITIONAL tajweed attributes (sifat) and articulation zones (makharij), by letter
CLASSES = {
    "hams (whispered)": "فحثهشخصسكت",
    "jahr (voiced)": "ءابجدذرزضطظعغقلمنوي",
    "shidda (stop)": "ءجدقطبكت",
    "tawassut (between)": "لنعمر",
    "rakhawa (continuant)": "ثحخذزسشصضظغفهوياا",
    "itbaq (covered)": "صضطظ",
    "isti'la (raised)": "خصضغطقظ",
    "qalqala (echo)": "قطبجد",
    "ghunna (nasal)": "نم",
    "safir (whistle)": "صزس",
}
ZONES = {
    "throat (halq)": "ءهعحغخ",
    "tongue (lisan)": "قكجشيضلنرطدتصسزظذث",
    "lips (shafatan)": "فبمو",
    "empty space (jawf, alif)": "ا",
}
# rakhawa is every letter that is neither shidda nor tawassut; built here rather than typed, to avoid mistakes
CLASSES["rakhawa (continuant)"] = "".join(sorted(set("ءابتثجحخدذرزسشصضطظعغفقكلمنهوي") - set(CLASSES["shidda (stop)"])
                                                 - set(CLASSES["tawassut (between)"])))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def letters(s, uthmani=False):
    return [ch for ch in s if ch in BASE or (uthmani and ch == ALIF_WASLA)]


def words(s):
    return [t for t in s.split() if any(ch in BASE or ch == ALIF_WASLA for ch in t)]


def abjad(s, uthmani=False, ta400=False):
    tot = 0
    for ch in letters(s, uthmani):
        tot += 400 if (ta400 and ch == "ة") else ABJAD[ch]
    return tot


def skeleton(s):
    return "".join("ا" if ch == ALIF_WASLA else ch for ch in s if ch in BASE or ch == ALIF_WASLA)


def load_tanzil(path):
    d = json.load(open(path, encoding="utf-8"))
    eds = {e["edition"]["identifier"]: [a["text"] for a in e["ayahs"]] for e in d["data"]}
    # alquran.cloud puts the Bismillah in front of verse 1 of every surah except 1 and 9; it is not part of 2:1
    for k, vs in eds.items():
        w = vs[0].split()
        assert skeleton(w[0]) == "بسم" and len(w) >= 5, f"{k}: verse 1 does not start with the Bismillah"
        vs[0] = " ".join(w[4:])
    return eds


def load_qurancom(path, key):
    v = json.load(open(path, encoding="utf-8"))["verses"]
    v.sort(key=lambda x: int(x["verse_key"].split(":")[1]))
    return [x[key].strip() for x in v]


def load_morph(path, surah):
    rows = []
    for line in open(path, encoding="utf-8"):
        if not line.startswith(f"{surah}:"):
            continue
        parts = line.rstrip("\r\n").split("\t")
        parts += [""] * (4 - len(parts))
        loc, form, pos, feats = parts[:4]
        s, v, w, g = map(int, loc.split(":"))
        f = feats.split("|") if feats else []
        root = next((x[5:] for x in f if x.startswith("ROOT:")), None)
        lem = next((x[4:] for x in f if x.startswith("LEM:")), None)
        rows.append({"v": v, "w": w, "g": g, "form": form, "pos": pos, "feats": f, "root": root, "lem": lem})
    return rows


def linfit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    a = my - b * mx
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return a, b, 1 - ss_res / ss_tot


def main():
    data_dir, morph_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    tz = load_tanzil(os.path.join(data_dir, "tanzil_s2.json"))
    uth, simple, clean = tz["quran-uthmani"], tz["quran-simple"], tz["quran-simple-clean"]
    qc_uth = load_qurancom(os.path.join(data_dir, "qurancom_uthmani_s2.json"), "text_uthmani")
    qc_iml = load_qurancom(os.path.join(data_dir, "qurancom_imlaei_s2.json"), "text_imlaei")
    morph = load_morph(morph_path, 2)
    nv = len(clean)
    assert nv == 286 and all(len(x) == 286 for x in (uth, simple, qc_uth, qc_iml)), "verse counts differ from 286"

    # ---- cross-check of the two sources (letter skeletons)
    uth_diff = [i + 1 for i in range(nv) if skeleton(uth[i]) != skeleton(qc_uth[i])]
    iml_diff = [i + 1 for i in range(nv) if skeleton(clean[i]) != skeleton(qc_iml[i])]
    simple_diff = [i + 1 for i in range(nv) if skeleton(clean[i]) != skeleton(simple[i])]

    # ---- per verse, every convention
    per = []
    for i in range(nv):
        L1 = letters(clean[i])
        per.append({
            "v": i + 1,
            "W": len(words(clean[i])),
            "W_uthmani": len(words(uth[i])),
            "L1": len(L1),
            "L2": len(letters(uth[i], uthmani=True)),
            "L3": len(letters(uth[i], uthmani=True)) + uth[i].count(DAGGER_ALIF),
            "L4": len(letters(simple[i])) + simple[i].count(SHADDA),
            "A1": abjad(clean[i]),
            "A2": abjad(clean[i], ta400=True),
            "A3": abjad(uth[i], uthmani=True),
            "end1": L1[-1],
            "end2": "".join(L1[-2:]),
        })

    # ---- morphology by verse
    by_v = collections.defaultdict(list)
    for r in morph:
        by_v[r["v"]].append(r)

    def morph_stats(rows):
        wds = sorted({r["w"] for r in rows})
        root_words = {}
        for r in rows:
            if r["root"]:
                root_words.setdefault(r["w"], r["root"])
        return {"words": len(wds), "segments": len(rows), "segments_no_article": sum(1 for r in rows if "DET" not in r["feats"]),
                "root_bearing_words": len(root_words), "distinct_roots": len(set(root_words.values()))}

    # ---- GATE: reproduce the saved Ayat al-Kursi numbers
    k = per[254]
    km = morph_stats(by_v[255])
    want = {"W": 50, "L1": 189, "L2": 184, "L3": 189, "L4": 200, "A1": 13685, "A2": 14080, "A3": 13671}
    got = {x: k[x] for x in want}
    want_m = {"segments": 79, "segments_no_article": 71, "distinct_roots": 23, "root_bearing_words": 28}
    got_m = {x: km[x] for x in want_m}
    gate_ok = got == want and got_m == want_m
    print(f"GATE 2:255 text  want {want}\n               got  {got}")
    print(f"GATE 2:255 morph want {want_m}\n               got  {got_m}")
    print("GATE PASS" if gate_ok else "GATE FAIL")
    if not gate_ok:
        sys.exit(1)

    # ---- totals
    tot = {x: sum(p[x] for p in per) for x in ("W", "W_uthmani", "L1", "L2", "L3", "L4", "A1", "A2", "A3")}
    qac_words_per_verse = {v: morph_stats(rows)["words"] for v, rows in by_v.items()}
    word_mismatch = [p["v"] for p in per if qac_words_per_verse.get(p["v"]) != p["W"]]

    # ---- letters
    all_l1 = [ch for s in clean for ch in letters(s)]
    raw_freq = collections.Counter(all_l1)
    merged = [MERGE.get(ch, ch) for ch in all_l1]
    mfreq = collections.Counter(merged)
    n_l = len(merged)
    entropy = -sum(c / n_l * math.log2(c / n_l) for c in mfreq.values())

    # ---- words, Zipf and Heaps
    toks = [t for s in clean for t in words(s)]
    wfreq = collections.Counter(toks)
    ranked = sorted(wfreq.values(), reverse=True)
    za, zb, zr2 = linfit([math.log10(r) for r in range(1, len(ranked) + 1)], [math.log10(f) for f in ranked])
    seen, xs, ys = set(), [], []
    for n, t in enumerate(toks, 1):
        seen.add(t)
        if n % 25 == 0 or n == len(toks):
            xs.append(math.log10(n))
            ys.append(math.log10(len(seen)))
    ha, hb, hr2 = linfit(xs, ys)
    hapax = sum(1 for c in wfreq.values() if c == 1)

    # ---- roots, lemmas, nouns, proper nouns, parts of speech
    root_of_word = {}
    for r in morph:
        if r["root"]:
            root_of_word.setdefault((r["v"], r["w"]), r["root"])
    root_freq = collections.Counter(root_of_word.values())
    pos_freq = collections.Counter(r["pos"] for r in morph)
    noun_rows = [r for r in morph if r["pos"] == "N" and "PRON" not in r["feats"]]
    noun_lem = collections.Counter(r["lem"] for r in noun_rows if r["lem"])
    pn_lem = collections.Counter(r["lem"] for r in noun_rows if "PN" in r["feats"] and r["lem"])
    verb_lem = collections.Counter(r["lem"] for r in morph if r["pos"] == "V" and r["lem"])
    n_feat0 = collections.Counter(r["feats"][0] if r["feats"] else "" for r in morph if r["pos"] == "N")

    # ---- verse lengths and endings
    Ws = [p["W"] for p in per]
    Ls = [p["L1"] for p in per]
    end1 = collections.Counter(p["end1"] for p in per)
    end2 = collections.Counter(p["end2"] for p in per)

    # ---- phonetic classes (TRADITIONAL attributes, counted over every letter)
    phon = {name: sum(mfreq[ch] for ch in set(ls)) for name, ls in CLASSES.items()}
    zones = {name: sum(mfreq[ch] for ch in set(ls)) for name, ls in ZONES.items()}

    res = {
        "sources": {
            "tanzil_s2.json": sha(os.path.join(data_dir, "tanzil_s2.json")),
            "qurancom_uthmani_s2.json": sha(os.path.join(data_dir, "qurancom_uthmani_s2.json")),
            "qurancom_imlaei_s2.json": sha(os.path.join(data_dir, "qurancom_imlaei_s2.json")),
            "quran-morphology.txt": sha(morph_path),
        },
        "gate_2_255": {"text": got, "morph": got_m, "pass": gate_ok},
        "cross_check": {"uthmani_tanzil_vs_qurancom_differs": uth_diff, "imlaei_qurancom_vs_tanzil_clean_differs": iml_diff,
                        "tanzil_simple_vs_clean_differs": simple_diff},
        "verses": nv,
        "totals": tot,
        "qac": {"words": sum(qac_words_per_verse.values()), "segments": len(morph),
                "segments_no_article": sum(1 for r in morph if "DET" not in r["feats"]),
                "root_bearing_words": len(root_of_word), "distinct_roots": len(root_freq),
                "verses_where_qac_words_differ_from_W": word_mismatch, "pos": dict(pos_freq),
                "noun_first_feature": dict(n_feat0.most_common(12))},
        "letters": {"raw_36": dict(raw_freq.most_common()), "merged_29": dict(mfreq.most_common()),
                    "entropy_bits": round(entropy, 4), "entropy_max_bits": round(math.log2(len(mfreq)), 4)},
        "words": {"tokens": len(toks), "distinct_forms": len(wfreq), "hapax": hapax,
                  "top": wfreq.most_common(30),
                  "zipf": {"formula": "f(r) = C * r^(-alpha)", "C": round(10 ** za, 2), "alpha": round(-zb, 4), "R2": round(zr2, 4)},
                  "heaps": {"formula": "V(n) = K * n^beta", "K": round(10 ** ha, 3), "beta": round(hb, 4), "R2": round(hr2, 4)}},
        "roots_top": root_freq.most_common(40),
        "noun_lemmas_top": noun_lem.most_common(40),
        "proper_nouns": pn_lem.most_common(),
        "verb_lemmas_top": verb_lem.most_common(25),
        "verse_lengths": {
            "words": {"min": min(Ws), "max": max(Ws), "mean": round(statistics.mean(Ws), 2), "median": statistics.median(Ws),
                      "stdev": round(statistics.stdev(Ws), 2), "longest": [p["v"] for p in per if p["W"] == max(Ws)],
                      "shortest": [p["v"] for p in per if p["W"] == min(Ws)]},
            "letters_L1": {"min": min(Ls), "max": max(Ls), "mean": round(statistics.mean(Ls), 2), "median": statistics.median(Ls)},
        },
        "endings": {"last_letter": dict(end1.most_common()), "last_two": dict(end2.most_common(15))},
        "phonetic_classes": {k2: {"count": c, "share": round(c / n_l, 4)} for k2, c in phon.items()},
        "articulation_zones": {k2: {"count": c, "share": round(c / n_l, 4)} for k2, c in zones.items()},
        "per_verse": per,
    }
    json.dump(res, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print(f"verses {nv}  words W {tot['W']} (Uthmani tokens {tot['W_uthmani']}, QAC words {res['qac']['words']})")
    print(f"letters L1 {tot['L1']}  L2 {tot['L2']}  L3 {tot['L3']}  L4 {tot['L4']}   abjad A1 {tot['A1']}  A2 {tot['A2']}  A3 {tot['A3']}")
    print(f"cross-check: Uthmani differs in {len(uth_diff)} verses {uth_diff[:10]}; imla'i differs in {len(iml_diff)} {iml_diff[:10]}; "
          f"simple vs clean differs in {len(simple_diff)}")
    print(f"QAC words differ from W in {len(word_mismatch)} verses {word_mismatch[:10]}")
    print(f"segments {len(morph)}  distinct roots {len(root_freq)}  root-bearing words {len(root_of_word)}  POS {dict(pos_freq)}")
    print(f"distinct word forms {len(wfreq)}  hapax {hapax}  Zipf alpha {-zb:.3f} (R2 {zr2:.3f})  Heaps beta {hb:.3f} K {10 ** ha:.2f} (R2 {hr2:.3f})")
    print(f"letter entropy {entropy:.3f} bits of max {math.log2(len(mfreq)):.3f}")
    print(f"verse words: min {min(Ws)} max {max(Ws)} (v{res['verse_lengths']['words']['longest']}) mean {statistics.mean(Ws):.2f}")
    print("endings:", end1.most_common(6))
    print("top roots:", root_freq.most_common(10))
    print("proper nouns:", pn_lem.most_common(12))


if __name__ == "__main__":
    main()
