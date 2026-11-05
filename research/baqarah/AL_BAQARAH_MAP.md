# Surah Al-Baqarah (2): the counted map

**Written:** 2026-10-28, for Ahmad Odeh. Internal: the religion stack is personal, never commercial.
**What this is:** every letter, word, root, noun, verse ending and letter sound of all 286 verses, counted by code,
with the formulas that describe those counts. **What it is not:** tafsir, and no claim about meaning. Every number
below is COMPUTED unless tagged TRADITIONAL (tajweed letter classes). Each count names its convention, because
counts change with the convention.

Data: `data\` (downloaded 2026-10-28). Script: `scripts\baqarah_counts.py` (run with `python -I`). Every count, verse
by verse: `baqarah_counts.json`.

## 1. Is the text right? (verification)

| Check | Result |
|---|---|
| Sources | Tanzil (Uthmani, simple, simple-clean; via api.alquran.cloud) and quran.com API v4 (Uthmani, imla'i); morphology: Quranic Arabic Corpus (local copy, `E:\ABU\NEOCORTEX\data\corpus\quran-morphology.txt`) |
| Verses in every source | 286 |
| Trap removed | alquran.cloud puts the Bismillah in front of 2:1; it is not part of the verse (the script checks the 4 words are the Bismillah before removing them) |
| imla'i text, Tanzil vs quran.com | **identical letter for letter in all 286 verses** |
| Uthmani text, Tanzil vs quran.com | identical in 263 verses; in 23 verses one hamza is encoded differently (Tanzil: the letter ء U+0621; quran.com: the mark "hamza above" U+0654). No other letter differs |
| Gate: reproduce the earlier Ayat al-Kursi file (2:255) | **PASS, all 12 numbers**: words 50; letters 189 / 184 / 189 / 200; abjad 13,685 / 14,080 / 13,671; 79 segments, 71 without ال; 23 roots over 28 words |

## 2. Headline counts

| Quantity | Count | Convention |
|---|---:|---|
| Verses (ayat) | **286** | Kufan count, all sources |
| Words | **6,116** | Uthmani rasm; equals the Quranic Arabic Corpus word count |
| Words, imla'i spelling | 6,140 | +24: the vocative يا is written as its own word in imla'i (يا أيها), joined in Uthmani (يَٰٓأَيُّهَا) |
| Letters L1 | **26,249** | imla'i (simple-clean), every base letter once, each hamza form one letter, ة and ى letters |
| Letters L2 | 25,864 | Uthmani base letters, alif wasla ٱ counted, dagger alif not (Tanzil encoding; quran.com's encoding gives 23 fewer) |
| Letters L3 | 26,591 | L2 plus the **727** dagger alifs (ٰ) |
| Letters L4 | 27,802 | vocalized text, a letter with shadda counted twice (**1,553** shaddas) |
| Morphological segments | 10,374 | QAC; **688** are the article ال; 9,686 without it |
| Words that carry a root | 3,904 | 63.8% of the 6,116 words |
| Distinct roots | **587** | QAC |
| Distinct word forms | 2,279 | imla'i spelling; 1,522 of them (66.8%) occur once |
| Abjad A1 / A2 / A3 | 1,825,528 / 1,910,848 / 1,824,936 | Mashriqi values (A1: ة=5; A2: ة=400; A3: Uthmani rasm). No significance claimed |

## 3. The formulas that describe the text

These are standard laws of quantitative linguistics, fitted to this surah. They describe its statistics.

**3.1 Word frequency (Zipf's law).** The r-th most frequent word form occurs f(r) times:

> f(r) = 217.1 · r^(−0.736), R² = 0.928 (2,279 forms, imla'i spelling)

An exponent below 1 is what a rich morphology gives: prefixes and suffixes make many rare forms (two thirds occur once).

**3.2 Vocabulary growth (Heaps' law).** After n words, the number of distinct forms V(n) is:

> V(n) = 2.112 · n^0.804, R² = 0.997

New vocabulary keeps arriving through the whole surah, and one power law fits its growth from the first word to the last.

**3.3 Letter information (Shannon entropy).** Over the 29 sounds (hamza + 28 letters), with p_i the share of letter i:

> H = −Σ p_i · log₂ p_i = **4.171 bits per letter**; maximum log₂ 29 = 4.858; redundancy 1 − H/H_max = **14.1%**

**3.4 Verse endings (fawasil).** Of 286 verses:

> P(ends in ن) = 193/286 = 67.5%; P(ends in م) = 54/286 = 18.9%; together **86.4%**

The last two letters: ـون 129, ـين 64, ـيم 52, ـير 16, ـاب 8, ـار 4, ـيد 3, ـاد 3, and seven endings once each. The other
letters ending verses: ر 21, ب 9, د 7, ل 1, ق 1.

**3.5 Verse length.** Uthmani words per verse: min 1 (2:1 «الٓمٓ»), max **128 (2:282)**, mean 21.38, median 17,
standard deviation 14.18. Mean above median: most verses are short-to-medium, and a few long ones (legal verses
such as 2:282) stretch the average.

## 4. Letters (harf by harf), imla'i text, 26,249 letters

| Letter | Count | Share | | Letter | Count | Share | | Letter | Count | Share |
|---|---:|---:|---|---|---:|---:|---|---|---:|---:|
| ا | 3,752 | 14.29% | | ب | 918 | 3.50% | | ج | 200 | 0.76% |
| ل | 3,201 | 12.19% | | ر | 874 | 3.33% | | خ | 191 | 0.73% |
| م | 2,192 | 8.35% | | ك | 832 | 3.17% | | ش | 168 | 0.64% |
| و | 2,058 | 7.84% | | ع | 797 | 3.04% | | ص | 155 | 0.59% |
| ن | 2,019 | 7.69% | | ف | 751 | 2.86% | | ض | 133 | 0.51% |
| ي | 1,596 | 6.08% | | ق | 553 | 2.11% | | ث | 128 | 0.49% |
| ء (all forms) | 1,438 | 5.48% | | د | 458 | 1.74% | | ز | 107 | 0.41% |
| ه | 1,197 | 4.56% | | س | 451 | 1.72% | | ط | 99 | 0.38% |
| ت (with ة) | 1,186 | 4.52% | | ذ | 330 | 1.26% | | غ | 75 | 0.29% |
| | | | | ح | 328 | 1.25% | | ظ | 62 | 0.24% |

ى is counted with ا (it is read as a long alif). The raw 36-symbol counts, every hamza form separate, are in the JSON.

## 5. Sounds (TRADITIONAL tajweed letter attributes, counted over every letter)

| Attribute | Share of letters | | Articulation zone | Share |
|---|---:|---|---|---:|
| Voiced (jahr) | 79.5% | | Tongue (lisan) | 47.8% |
| Whispered (hams) | 20.5% | | Lips (shafatan) | 22.6% |
| Continuant (rakhawa) | 43.7% | | Throat (halq) | 15.3% |
| Between (tawassut) | 34.6% | | Open space (jawf, alif) | 14.3% |
| Stop (shidda) | 21.7% | | | |
| Nasal (ghunna, ن م) | 16.0% | | | |
| Echo (qalqala) | 8.5% | | | |
| Raised (isti'la) | 4.8% | | | |
| Whistle (safir) | 2.7% | | | |
| Covered (itbaq) | 1.7% | | | |

Limits: و and ي are counted as consonants (lips, tongue). Their long-vowel use is not separated, and alif's
classification differs between schools. **Harmonics need sound, not text:** acoustic frequencies come from a
recitation recording, so they are not in this map.

## 6. Roots, nouns and names (Quranic Arabic Corpus)

**Most frequent roots** (words carrying the root): أله 289 · قول 139 · علم 102 · أمن 84 · كون 78 · أتي 54 · ربب 49 · كتب 48 ·
كفر 47 · بين 46 · شيأ 43 · أنس 40 · وقي 37 · أيي 36 · نفس 35 · هدي 34 · قوم 33 · ظلم 31 · قتل 31 · بعد 27

**Common nouns and adjectives** (1,990 segments, 636 lemmas; pronouns, relatives, demonstratives and names excluded):
رَبّ 49 · ناس 39 · نَفْس 35 · كِتاب 28 · خَيْر 26 · أَرْض 24 · آيَة 23 · شَىْء 22 · حَقّ 22 · كُلّ 21 · بَعْد 21 · عَلِيم 21 · يَوْم 19 ·
عَذاب 18 · آخِر 17 · سَماء 17 · بَعْض 17 · كافِر 16 · نار 15 · رَسُول 15 · مَعْرُوف 15 · سَبِيل 14 · هُدًى 13 · قَبْل 13 · مَثَل 13

**Proper names, as the corpus tags them:** اللَّه 282 · إِبْراهِيم 15 · مُوسَى 13 · شَيْطان 7 · نَصْرانِيّ 7 · إِسْرائِيل 6 · آدَم 5 ·
جَنَّة 5 · إِسْماعِيل 5 · يَعْقُوب 4 · عِيسَى 3 · هُود 3 · يَهُود 3 · إِسْحاق 3 · جالُوت 3 · فِرْعَوْن 2 · مَرْيَم 2 · جِبْرِيل 2 · سُلَيْمان 2 ·
طالُوت 2 · and once each: إِبْلِيس, صابِئ, مِيكال, بابِل, هارُوت, مارُوت, صَفا, مَرْوَة, رَمَضان, قُرْءان, عَرَفات, جَهَنَّم, سِلْم, هارُون, داوُد

**Parts of speech** (segments): nominals 5,015 (of which 1,990 pronouns, attached and standalone) · particles and prefixes 3,830 · verbs 1,529

## 7. Not done yet, and why

- **π and other constants.** Not tested. With hundreds of counts, some ratio will land near 3.14159 by chance. A fair
  test names the quantities first, then counts how many come close, against how many chance would give.
- **Harmonics.** These need a recitation audio file and a named reciter.
- **The other 113 surahs.** Same script and sources: the text is a few MB from the same APIs.
- **Ring structure across the whole surah.** Scholars (Farrin, Cuypers) describe one; checking it needs agreed
  section boundaries before counting.
