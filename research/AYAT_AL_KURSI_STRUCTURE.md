# Ayat al-Kursi (al-Baqarah 2:255): structure, Ahmad's methods, and FAIE2 engine hypotheses

**Written:** 2026-10-25, by a research sub-agent for Ahmad Odeh (ABUZ8 LLC).
**Status:** analysis only. No server, GPU job or benchmark was run for this document: GPU0 was mid-benchmark and GPU1 runs OPC-1.

**Respect and scope.**
- The verse is quoted verbatim from two published digital editions and checked against Ahmad's recitation by code. The verse, its segments, word lists and tafsir quotes were inserted by script from the downloaded sources, and every other Arabic quotation in guillemets was checked by script to be an exact substring of its source.
- The verse speaks about Allah. Section C uses its phrases as **mnemonics for design ideas chosen by people**. That is not tafsir, and it makes no claim about what the verse means.
- Faith statements stay separate from engineering claims. Every engine idea here is a hypothesis until `bench.py` or a micro-benchmark measures it.
- `E:\ABU\AGENTS.md` says "Religion stack is personal, never commercial." Keep this file internal. If FAIE2 is ever published, publish the hypotheses under their engineering names (H1–H10), not under the verse.

**Tags used on every claim**

| Tag | Meaning |
|---|---|
| COMPUTED | Counted by code in this session; the convention is stated beside the number |
| TRADITIONAL | From tafsir, hadith or scholarship; the source is cited |
| SPECULATIVE | An interpretation or a design idea; not evidence |
| MEASURED | From an existing FAIE2 proof (`bench/runs/*.json`, `bench/logs/*.err.log`) or from Ahmad's own ledgers |
| ARITH | Arithmetic on measured numbers; assumptions stated |

---

## A. The verse and its counted structure

### A.1 Text and cross-check

Uthmani script (Tanzil text, served by api.alquran.cloud, edition `quran-uthmani`):

> ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ لَا تَأْخُذُهُۥ سِنَةٌۭ وَلَا نَوْمٌۭ ۚ لَّهُۥ مَا فِى ٱلسَّمَٰوَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ وَلَا يُحِيطُونَ بِشَىْءٍۢ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ وَسِعَ كُرْسِيُّهُ ٱلسَّمَٰوَٰتِ وَٱلْأَرْضَ ۖ وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ

Standard (imla'i) spelling (quran.com API v4, `text_imlaei`). This is the text Ahmad recited:

> اللَّهُ لَا إِلَٰهَ إِلَّا هُوَ الْحَيُّ الْقَيُّومُ ۚ لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ ۚ لَّهُ مَا فِي السَّمَاوَاتِ وَمَا فِي الْأَرْضِ ۗ مَن ذَا الَّذِي يَشْفَعُ عِندَهُ إِلَّا بِإِذْنِهِ ۚ يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ وَلَا يُحِيطُونَ بِشَيْءٍ مِّنْ عِلْمِهِ إِلَّا بِمَا شَاءَ ۚ وَسِعَ كُرْسِيُّهُ السَّمَاوَاتِ وَالْأَرْضَ ۖ وَلَا يَئُودُهُ حِفْظُهُمَا ۚ وَهُوَ الْعَلِيُّ الْعَظِيمُ

COMPUTED cross-checks (Unicode NFC comparison and letter-skeleton comparison):
- Ahmad's recited text is **character-for-character identical** to quran.com's imla'i text: `true`.
- quran.com's Uthmani text and Tanzil's Uthmani text have **identical letter skeletons** (`true`). They differ only in display marks: quran.com puts a tatweel before the superscript alif («إِلَـٰهَ»), and Tanzil adds the small low meem after tanween.
- The imla'i skeletons of quran.com, Tanzil simple, Tanzil simple-clean and Ahmad's text are identical (`true`).
- All four sources place the same 8 pause marks in the same order: ۚ ۚ ۗ ۚ ۖ ۚ ۖ ۚ (after segments 1 to 8).

### A.2 Counting conventions

Counts change with the convention, so each count names one.

| Code | Unit | Rule |
|---|---|---|
| W | words | Space-delimited orthographic words; pause marks are not words. quran.com's word list and the Quranic Arabic Corpus (QAC) give the same 50 |
| M | morphemes | QAC segments: prefixes (و ب ل ال) and attached pronouns are separate segments |
| L1 | letters | Tanzil simple-clean text; every base letter counts once; each hamza form (ء أ إ آ ؤ ئ) is one letter; ة and ى are letters; no diacritics, tatweel or pause marks → **189** |
| L2 | letters | Tanzil Uthmani text; base letters only; alif wasla ٱ counts; superscript (dagger) alif, small waw/ya, hamza written above a tatweel, and all marks do not count → **184** |
| L3 | letters | L2 plus every superscript (dagger) alif counted as an alif → **189** |
| L4 | letters | Tanzil simple (vocalized) text; base letters, and a letter carrying shadda counts twice → **200** |
| A1 | abjad | Mashriqi abjad on L1 letters; hamza forms count as their seat (ء/أ/إ/آ=1, ؤ=6, ئ=10); ى=10; ة=5 (written ه) → **13,685** |
| A2 | abjad | as A1 but ة=400 (counted as ت by pronunciation) → **14,080** |
| A3 | abjad | A1 values on the L2 Uthmani rasm (alif wasla=1; dagger alif not counted) → **13,671** |

Abjad uses the Mashriqi values (ا1 ب2 ج3 د4 ه5 و6 ز7 ح8 ط9 ي10 ك20 ل30 م40 ن50 س60 ع70 ف80 ص90 ق100 ر200 ش300 ت400 ث500 خ600 ذ700 ض800 ظ900 غ1000).

### A.3 Headline counts (COMPUTED)

| Quantity | Value | Convention / note |
|---|---|---|
| Words | **50** | W |
| Morphological segments | **79** (71 without the article ال) | M, QAC |
| Letters | **189 / 184 / 189 / 200** | L1 / L2 / L3 / L4 |
| Segments between pause marks | **9** | Madina-mushaf pause marks (A.4) |
| Sentences per Ibn Kathir | **10** | TRADITIONAL (A.5) |
| Divine names | **5** | الله، الحي، القيوم، العلي، العظيم (A.8) |
| Pronouns referring to Allah | **9** explicit, **+2** hidden subjects, **+1** implied agent | totals 14 / 16 / 17 (A.8) |
| Distinct roots | **23**, over 28 root-bearing words | QAC (A.9) |
| Abjad total | **13,685 / 14,080 / 13,671** | A1 / A2 / A3 (A.10) |
| Alphabet coverage | **23 of 28** letters; absent: ث ج ز ص غ | L1, hamza forms folded to their seat |
| Repetitions | لا ×5 (2 alone, 3 as ولا); إلا ×3; هو ×2; ما ×4, plus بما ×1 | W |

### A.4 The nine segments between pause marks

TRADITIONAL: the pause marks are the waqf signs of the Madina mushaf (King Fahd Complex). They are an editorial reading aid from the science of waqf and ibtida'. They are not part of the Uthmanic consonantal text.
- ۗ (qala): stopping preferred.
- ۚ (jim): stopping permitted.
- ۖ (sala): continuing preferred.

COMPUTED counts per segment. The Arabic is quran.com's imla'i text. The English column gives the meaning in our own words and is not a translation of record.

| # | Arabic (imla'i) | Meaning (our wording) | Pause after | Words | L1 | L2 | L3 | L4 | Abjad A1 | A2 | A3 |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | اللَّهُ لَا إِلَٰهَ إِلَّا هُوَ الْحَيُّ الْقَيُّومُ | Allah: there is no god but He, the Ever-Living, the Sustainer of all | ۚ jim | 7 | 24 | 24 | 25 | 28 | 412 | 412 | 412 |
| 2 | لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ | Neither drowsiness nor sleep overtakes Him | ۚ jim | 5 | 16 | 16 | 16 | 16 | 1,985 | 2,380 | 1,985 |
| 3 | لَّهُ مَا فِي السَّمَاوَاتِ وَمَا فِي الْأَرْضِ | To Him belongs whatever is in the heavens and whatever is on the earth | ۗ qala | 7 | 24 | 22 | 24 | 25 | 1,874 | 1,874 | 1,872 |
| 4 | مَن ذَا الَّذِي يَشْفَعُ عِندَهُ إِلَّا بِإِذْنِهِ | Who could intercede with Him except by His permission? | ۚ jim | 7 | 24 | 24 | 24 | 26 | 2,911 | 2,911 | 2,911 |
| 5 | يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ | He knows what is before them and what is behind them | ۖ sala | 6 | 23 | 23 | 23 | 23 | 1,125 | 1,125 | 1,125 |
| 6 | وَلَا يُحِيطُونَ بِشَيْءٍ مِّنْ عِلْمِهِ إِلَّا بِمَا شَاءَ | and they encompass nothing of His knowledge except what He wills | ۚ jim | 8 | 28 | 28 | 28 | 29 | 1,055 | 1,055 | 1,055 |
| 7 | وَسِعَ كُرْسِيُّهُ السَّمَاوَاتِ وَالْأَرْضَ | His Kursi extends over the heavens and the earth | ۖ sala | 4 | 22 | 20 | 22 | 24 | 2,008 | 2,008 | 2,006 |
| 8 | وَلَا يَئُودُهُ حِفْظُهُمَا | and preserving them does not tire Him | ۚ jim | 3 | 14 | 13 | 13 | 14 | 1,106 | 1,106 | 1,096 |
| 9 | وَهُوَ الْعَلِيُّ الْعَظِيمُ | and He is the Most High, the Most Great | end of verse | 3 | 14 | 14 | 14 | 15 | 1,209 | 1,209 | 1,209 |
| | **Total** | | 8 marks | **50** | **189** | **184** | **189** | **200** | **13,685** | **14,080** | **13,671** |

### A.5 Ibn Kathir's ten sentences (TRADITIONAL)

Tafsir Ibn Kathir on 2:255 says: «وهذه الآية مشتملة على عشر جمل مستقلة» ("this verse contains ten independent sentences"). The abridged English edition numbers them 1 to 10.

COMPUTED comparison: his ten sentences are the nine pause-mark segments, with segment 1 split after «إِلَّا هُوَ».

| # | Arabic (imla'i) | Meaning (our wording) | Words | L1 | L2 | Abjad A1 |
|---:|---|---|---:|---:|---:|---:|
| 1 | اللَّهُ لَا إِلَٰهَ إِلَّا هُوَ | Allah: there is no god but He | 5 | 14 | 14 | 176 |
| 2 | الْحَيُّ الْقَيُّومُ | the Ever-Living, the Sustainer of all | 2 | 10 | 10 | 236 |
| 3 | لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ | Neither drowsiness nor sleep overtakes Him | 5 | 16 | 16 | 1,985 |
| 4 | لَّهُ مَا فِي السَّمَاوَاتِ وَمَا فِي الْأَرْضِ | To Him belongs whatever is in the heavens and whatever is on the earth | 7 | 24 | 22 | 1,874 |
| 5 | مَن ذَا الَّذِي يَشْفَعُ عِندَهُ إِلَّا بِإِذْنِهِ | Who could intercede with Him except by His permission? | 7 | 24 | 24 | 2,911 |
| 6 | يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ | He knows what is before them and what is behind them | 6 | 23 | 23 | 1,125 |
| 7 | وَلَا يُحِيطُونَ بِشَيْءٍ مِّنْ عِلْمِهِ إِلَّا بِمَا شَاءَ | and they encompass nothing of His knowledge except what He wills | 8 | 28 | 28 | 1,055 |
| 8 | وَسِعَ كُرْسِيُّهُ السَّمَاوَاتِ وَالْأَرْضَ | His Kursi extends over the heavens and the earth | 4 | 22 | 20 | 2,008 |
| 9 | وَلَا يَئُودُهُ حِفْظُهُمَا | and preserving them does not tire Him | 3 | 14 | 13 | 1,106 |
| 10 | وَهُوَ الْعَلِيُّ الْعَظِيمُ | and He is the Most High, the Most Great | 3 | 14 | 14 | 1,209 |

### A.6 The ring (chiastic) structure

**TRADITIONAL (modern literary scholarship).** The verse is read as a ring, A B C D E D′ C′ B′ A′, with segment 5 at the centre.
- The source found for this specific reading is a Tarteel article that names no scholar.
- The general method of reading the Quran as concentric or ring composition comes from Michel Cuypers and Raymond Farrin (*Structure and Qur'anic Interpretation*, 2014), building on Mary Douglas.
- I could not verify which scholar first published the ring reading of 2:255. Treat that attribution as open.

**COMPUTED: each mirrored pair shares concrete words or grammar.**

| Pair | Shared feature | Holds? |
|---|---|---|
| A (seg 1) ↔ A′ (seg 9) | هو followed by two definite divine names: «هُوَ الْحَيُّ الْقَيُّومُ» / «وَهُوَ الْعَلِيُّ الْعَظِيمُ» | yes |
| B (seg 2) ↔ B′ (seg 8) | Same grammar: لا + imperfect verb + attached pronoun هُ (Him) + noun subject: «لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ» / «وَلَا يَئُودُهُ حِفْظُهُمَا» | yes |
| C (seg 3) ↔ C′ (seg 7) | The pair السماوات … الأرض. These two words occur only in segments 3 and 7 | yes |
| D (seg 4) ↔ D′ (seg 6) | The exception إلا بـ: «إِلَّا بِإِذْنِهِ» / «إِلَّا بِمَا شَاءَ» | yes |
| E (seg 5), centre | A matched pair inside it: «مَا بَيْنَ أَيْدِيهِمْ» / «وَمَا خَلْفَهُمْ» | yes |

Also COMPUTED (QAC roots): the root ع-ل-م occurs exactly twice. It opens the centre (يعلم, word 27) and recurs in its mirror D′ (علمه, word 37).

**COMPUTED: what is *not* symmetric.** Length.
- Words per segment: 7, 5, 7, 7, **6**, 8, 4, 3, 3. That is 26 words before the centre, 6 in it and 18 after it.
- L1 letters: 88 before the centre, 23 in it, 78 after it.
- So the symmetry is lexical and grammatical. It is not a length palindrome.

### A.7 Where the centre falls (COMPUTED)

| Unit | Count | Exact centre |
|---|---|---|
| Words (W) | 50 | Between word 25 «إِلَّا» and word 26 «بِإِذْنِهِ» ("except by His permission"), the last two words of segment 4 |
| Letters L1 | 189 | 95th letter: the ب of «بَيْنَ» (word 29), segment 5 |
| Letters L2 | 184 | 92nd and 93rd letters: the ا of «مَا» (word 28) and the ب of «بَيْنَ» (word 29), segment 5 |
| Letters L3 | 189 | The ا of «مَا» (word 28), segment 5 |
| Letters L4 | 200 | The م and ا of «مَا» (word 28), segment 5 |
| Morphemes (QAC) | 79 | 40th segment: «بَيْنَ», word 29 (also the centre when ال is excluded: 36th of 71) |

SPECULATIVE reading. By letters and by morphemes, the centre falls inside segment 5 at «مَا بَيْنَ» ("what is between"). That is the clause the ring reading places at the centre. By words, the centre falls on «إِلَّا بِإِذْنِهِ». These are positions only, and no significance is claimed for them.

### A.8 References to Allah (COMPUTED from QAC tags plus the standard grammatical reading)

| Kind | Count | Words (number in the verse) |
|---|---|---|
| Names | 5 | «اللَّهُ» (1), «الْحَيُّ» (6), «الْقَيُّومُ» (7), «الْعَلِيُّ» (49), «الْعَظِيمُ» (50) |
| Explicit pronouns, 3rd person masculine singular | 9 | «هُوَ» (5), «تَأْخُذُهُ» (9), «لَّهُ» (13), «عِندَهُ» (24), «بِإِذْنِهِ» (26), «عِلْمِهِ» (37), «كُرْسِيُّهُ» (42), «يَئُودُهُ» (46), «وَهُوَ» (48) |
| Hidden subject pronouns | 2 | «يَعْلَمُ» (27), «شَاءَ» (40) |
| Implied agent of a verbal noun | 1 | «حِفْظُهُمَا» (47) ("His preserving of them") |

- **Totals:** 14 (names plus explicit pronouns); 16 with the hidden subjects; 17 with the implied agent as well.
- **Not counted:** word 3, إله, the negated generic noun in لا إله.
- **Other 3MS verbs, whose subject is not Allah:** يشفع (subject الذي), وسع (subject كرسيه), يئود (subject حفظهما).
- No count of this kind found online was used. The number depends on the convention, as the three totals show.

### A.9 Roots (COMPUTED, QAC)

There are 23 distinct roots over 28 root-bearing words. The repeated roots, with their word numbers, are:
- أله (1, 3)
- سمو (16, 43)
- أرض (19, 44)
- علم (27, 37)
- شيأ (35, 40)

For scale: Ahmad's Root Calculus measured 8.39 surface forms per root across the whole Quran corpus. Inside this verse, almost every root appears once (1.22 root-bearing words per root).

### A.10 Abjad (COMPUTED; no significance claimed)

The totals are in A.3 and the per-segment values are in the tables above. The total moves from 13,671 to 14,080 depending only on spelling and letter-value conventions: Uthmani or standard spelling, and ة counted as 5 or 400. Any numerological claim built on a single total therefore rests on a choice of convention. No such claim is made here, and no abjad figure found online was used.

### A.11 Traditional context (TRADITIONAL)

- **The greatest verse.** The hadith of Ubayy ibn Ka'b: the Prophet ﷺ asked which verse in the Book of Allah is greatest, and Ubayy answered Ayat al-Kursi. Ibn Kathir cites it from Imam Ahmad and notes that Muslim also collected it (Sahih Muslim 810).
- **«الْحَيُّ الْقَيُّومُ».** Ibn Kathir explains it as «الحي في نفسه الذي لا يموت أبدا القيم لغيره»: living in Himself, never dying, sustaining all else.
- **«لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ».** Ibn Kathir explains it as «لا يعتريه نقص ولا غفلة ولا ذهول»: no deficiency, heedlessness or absence of mind touches Him.

---

## B. Ahmad's methods, from his own files

### B.1 The Root-and-Weight Calculus (الجذر والوزن)

**File:** `E:\ABU\FAIE2\reference\faie\ROOT_CALCULUS.md`. Its header reads "Drafted 2026-07-26 09:05 EDT by Fable". The pointer note `E:\ABU\MISSION_CONTROL\ABUZ8-BRAIN\02-PROJECTS\notes\ROOT_CALCULUS_AND_BRAIN_SPEC_2026-07-26.md` names `E:\ABU\NEOCORTEX\ROOT_CALCULUS.md`, which no longer exists. The FAIE2 reference copy is the one read here.

As written:
- **Thesis.** "The weights factor over a shared root basis". It is presented as "a *structural isomorphism* between a templatic morphology and a factored weight representation", with the explicit line "Not numerology".
- **Correspondence table:**
  - jadhr (root) ↔ shared basis V
  - wazn (pattern / weight) ↔ per-expert coefficients Cₑ = WₑV
  - ishtiqāq (derivation) ↔ reconstruction Wₑ′ = CₑVᵀ
  - iʿrāb (inflection) ↔ router activation at runtime
  - thulāthī (triliteral) ↔ the ternary alphabet {−1, 0, +1}, log₂3 = 1.585 bits per weight
  - tajwīd (perfected recitation) ↔ distillation
- **Measured on the Quran corpus:** 6,236 verses; 1,651 roots; 64,431 word tokens giving 13,852 surface forms; 8.39 forms per root.
- **Four operators; the brain is D ∘ T ∘ F ∘ S:**
  - Takhṣīṣ, selection (S): per stratum, "never blended".
  - Ishtiqāq, factorization (F): the top-r eigenbasis of G = Σ WₑᵀWₑ.
  - Tathlīth, ternarization (T): BitNet absmean, group 128.
  - Tajwīd, distillation (D).
- **Verdict measured 2026-07-26.**
  - Zero-shot factorization of GLM-5.2 is dead: rank@95% is 4,125–5,670 of 6,144, which buys only 1.06–1.08×.
  - Hence "Structure must be present at birth" and "the jadhr structure cannot be recovered post-hoc from surface forms — in language or in weights."
- **Engine-relevant line.** "Throughput is a residency problem, not a FLOPs problem": 32.03 tok/s with all experts resident, against 1–1.5 tok/s when experts page from RAM.
- **§6.**
  - iʿrāb is inference-time adaptation: coefficients adapt while roots stay frozen.
  - Memory uses hyperbolic (Poincaré) coordinates because the root system is a tree.
- **Closing law.** «الجذر ثابت والوزن يتكيف»: "the root is fixed; the weight adapts."

### B.2 THE BRAIN spec

**File:** `E:\ABU\FAIE2\reference\faie\THE_BRAIN_SPEC.md`, a companion to the calculus, also 2026-07-26.

The architecture has four parts:
- **QALB (القلب):** a ternary QAT core of 12 GB or less, plus a drafter of 2 GB or less "(spec-decode)", always loaded on GPU0.
- **DHAKIRA (الذاكرة):** a root-indexed memory with hyperbolic coordinates.
- **HAKIM (الحكيم):** the GLM-5.2-REAM oracle, used as teacher and for escalation.
- **TAKAYYUF (التكيف):** nightly LoRA updates in which the roots stay frozen and the patterns (wazn) move.

Other points from the spec:
- **Budget:** 22.5 GB or less, with at least 9.5 GB of headroom on one 5090.
- **Three horizons:** a seed brain from parts already on disk; tajwīd distillation; then a "born-factored" brain.
- **Engine-relevant points:** the drafter is part of the resident core, and headroom is part of the design.

### B.3 The triangle (مثلث, muthallath) method

**Where it lives (checked on disk).**
- There is no `MUTHALLATH-0`, `MUTHALLATH-1` or `JABARR` folder under `E:\ABU\02_PROJECTS\`.
- `E:\ABU\02_PROJECTS\AHMAD-1\GOAL.md` declares AHMAD-1 the one project that absorbs them: "Aliases retired: MUTHALLATH-1, triangle model, geometric AI, neurosymbolic model". `E:\ABU\PROJECTS\BRAIN_AND_TOWN_INDEX.md` says the same.
- The code and ledgers are at **`D:\ABU\02_PROJECTS\MUTHALLATH-1\`**:
  - `DESIGN_v0.2.md`, `geometry.py`, `README.md`, `LEDGER.md`
  - `GOAL_CHECKLIST.md`, titled "JABARR — Abuz8ai Ahmad Brain"
  - MUTHALLATH-0 and JABARR are training runs under `m0\`.
- A search of `E:\ABU` `*.md`, the AHMAD-1 files and the memory folder for مثلث, muthallath and triangle found no other defining document.

**Plain answer.** No single document defines "the triangle method". The files define it in three concrete, code-level ways, and Ahmad gives a signed statement of intent:

1. **Geometric primitives.** Source: `D:\ABU\02_PROJECTS\MUTHALLATH-1\DESIGN_v0.2.md` (2026-08-14) and `geometry.py`. The design opens with "THE TRIANGLE IS ACTUALLY DIAGONALISABLE", and its rule is "a source enters the architecture only if it produces an equation that can be *run*." It has four primitives:
   - P1, the Lamé equilateral-triangle eigenbasis: λ ∝ m² + mn + n². Its C3v symmetry (A1 singlets, E doublets) gives "vertex-order equivariance for free".
   - P2, the Δ↔Y (Kennelly) transform: "a *lossless* coarsen/refine operator on a simplicial memory graph", with effective resistance as the distance.
   - P3, the Airy / Fabry–Pérot resonance kernel T(θ) = T₁T₂ / |1 − √(R₁R₂)e^{iθ}|², used as a phase-matched routing gate. A WKB cost, −log T, makes multi-hop routing additive.
   - P4, φ-spaced frequencies, with the file's own caveat that √2 beat φ at N = 512.
2. **Triangle attention (MUTHALLATH-0 / JABARR).** Source: `D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\triangle_blocks.py`.
   - It is the AlphaFold-2 outgoing-edge update, T[i,j,c] = Σₖ a[i,k,c]·b[j,k,c], causally masked to k ≤ min(i,j).
   - Adapters are grafted after every 4th layer of Qwen3-0.6B, with optional ternary weights and "fractal" windows of 64, 256 and 1024.
3. **Triangulation.** Source: `D:\ABU\02_PROJECTS\MUTHALLATH-1\m0\triangulate.py`, which states "Ahmad's law made executable: never accept one angle."
   - Three vertices attack the question: *direct*; *inverted* ("Consider what would make an answer to this WRONG"); and *procedural* ("State the governing rule or principle first").
   - They must close into agreement. If they do not, more views are added until consensus reaches the threshold or the budget runs out, and disagreement is reported as disagreement.
4. **Ahmad's signed words.** Source: `E:\ABU\02_PROJECTS\AHMAD1_WORLDVIEW\AHMAD_WORLDVIEW.answers.draft.md`, §5–6, signed 2026-10-11.
   - "Root extraction, triangulation, and spatial-geometric reasoning should optimize memory, speed, and intelligence together."
   - "Triangle connects to pi and the circle. The sequence runs triangle, circle, cube (the Kaaba), then globe alignment with equator, pole, and stars."
   - "The adapters' retirement is not accepted as the end of the approach. Geometric thinking and reasoning are needed, so the triangle stays in AHMAD-1."

Related: the Root Calculus's تثليث *Tathlīth* is defined there as "The triliteral move: collapse the weight alphabet to three symbols."

**Measured status, from his ledgers.** These numbers are MEASURED there and were not re-run here. Sources: `D:\ABU\02_PROJECTS\MUTHALLATH-1\LEDGER.md` and `E:\ABU\02_PROJECTS\AHMAD-1\GEMINI_GEOMETRY_BRIEF.md`.
- **Lamé basis:** killed after training. Vertex-permuted retrieval was 0.057 against 0.070 for the free basis, and real-corpus retrieval 0.200 against 0.383.
- **Triangle adapters, first version:** an audit found the gate bias still at exactly −3.0, so the organs never opened. That version was a gated rank-1 outer product, not a triangle update.
- **Triangle adapters, fixed version:** the 5k-step ON vs OFF held-out losses were 7.1083 and 7.1209. On 2026-08-23 the ledger recorded "VERDICT NULL - bolt-on AF2 adapters RETIRED at 0.6B".
- **Triangulation:** law recall was 4/8 single against 4/8 triangulated, so no lift. The scorer was later shown to be unreliable.
- **Airy gate:** passed a synthetic gate. The learned R was 0.817 with triangles ON and 0.818 with them OFF.
- **Ahmad's ruling** (2026-10-16 brief): "barely tested — it gets a fair re-test at 9B, not a dismissal." According to that brief, the 9B re-test has not run.

**What carries over to a decode engine (SPECULATIVE judgement).**
- *Triangulation* carries over as several independent draft views judged by one authority, the target model.
- *Tathlīth* carries over as fewer bytes per weight.
- The Lamé basis, the Airy gate and φ spacing are training-time model components. They have no role in a lossless engine serving a fixed Qwen3.8-27B.
- Δ↔Y has only a loose analogue, collapsing shared prefixes in a draft tree, and adds nothing beyond standard tree attention.

---

## C. Engine hypotheses for FAIE2 (Qwen3.8-27B, one RTX 5090)

### C.0 What FAIE2's own proofs already say (MEASURED, then ARITH)

The step time is (mean accepted tokens per step) ÷ (tok/s).
- Mean accepted length comes from the `mean len` lines in `bench/logs/*.err.log`.
- tok/s comes from `bench/runs/*.json`.

| Run (ms per speculative step) | verified width | code | structured | translation | prose | plain pass |
|---|---:|---:|---:|---:|---:|---:|
| Q6_K, MTP-3 | 4 | 24.3 | 24.4 | 25.9 | 24.1 | 16.8 |
| Q6_K, DFlash2 k=3 | 4 | – | – | 24.3 | 23.6 | 17.0–17.5 |
| Q6_K, MTP-5 | 6 | 29.2 | 28.9 | 30.7 | 28.4 | 16.8 |
| Q6_K, DFlash2 k=7 (low-mem) | 8 | 32.4 | 31.7 | 34.4 | 30.7 | 16.9–17.5 |
| Q4_K_S, DFlash2 k=7 | 8 | 28.4 | 28.7 | 30.4 | 27.1 | 13.2 |

Mean accepted tokens per step, Q4_K_S DFlash2 k=7: code 5.86, structured 6.99, translation 5.86, prose 2.58.

What the table shows (ARITH):
1. **The step time hardly depends on the category.** The differences between categories come almost entirely from accepted length.
2. **A width-8 step costs about 15 ms more than a plain pass.** That holds on both Q6_K (31.5 against 17.0) and Q4_K_S (28.4 against 13.2). The extra did not shrink when the weights shrank by about 6.8 GB (file sizes 22.4 → 15.6 GB), so it is **not weight-bandwidth time**.
3. **Each extra verified position costs about 1.9 ms on Q6_K.**
   - Widening the DFlash2 verify from 4 to 8 positions adds about 7.6 ms (23.9 to 31.5 ms), which is roughly 11% of a plain pass per position.
   - A pass that reads each weight once should, in principle, pay much less per extra row. That is an assumption to be measured (H2).
4. **Plain decode streams about two-thirds of the bandwidth ceiling.** File size × tok/s gives Q4_K_S 15.6 GB × 75.9 = 1.19 TB/s and Q6_K 22.4 GB × 58.5 = 1.31 TB/s, against 1.79 TB/s (66–73%). The true figure is a few points lower, because the embedding table and the unused MTP tensors are not read for every token.
5. **llama.cpp already has two of the obvious fixes.**
   - It reuses graphs on about 95% of steps: `graphs reused` is 83 for about 87 code steps in `q4ks_dflash7.err.log`.
   - It keeps a recurrent-state snapshot per draft position for rollback (`n_rs_seq = n_max`, `src/llama-memory-recurrent.cpp` in the DFlash2 build).
   - Prose has the most rejections, yet its step is no slower than structured (27.1 against 28.7 ms). So rollback is not a visible cost today.
6. **The translation numbers are noisy.** The translation prompt yields only 40–41 tokens (about 7 steps). Use a longer translation prompt before treating translation tok/s as evidence.

**Conclusion of C.0:** the road to 300 tok/s runs through the ~15 ms per step that is not weight reading, and, for prose, through the drafter.

### C.1 The hypotheses

Each hypothesis gives the verse phrase or method it is named after (a mnemonic, SPECULATIVE), the mechanism, the metric it should move, an exact test, and an expected effect with its reasoning.

The commands use the existing launcher and harness, run from `E:\ABU\FAIE2\bench\`, with these paths:
- `$T` = `E:\ABU\MODELS\llm\qwen3.8-27b-abliterated\Huihui-Qwen3.8-27B-abliterated-UD-DW-Q4_K_S.gguf`
- `$D` = `E:\ABU\MODELS\llm\qwen3.8-27b-dflash\dflash-Qwen3.8-27B-Q8_0.gguf`

`serve.ps1` exposes GPU0 only, through `CUDA_VISIBLE_DEVICES`.

---

#### H1 · «لَا تَأْخُذُهُ سِنَةٌ وَلَا نَوْمٌ» → no idle time inside a step

- **Mechanism.** The GPU should never wait for the host within a step. Accept/reject, next-input assembly and the drafter launch run on the device. One CUDA graph, or one persistent kernel, covers the whole step (draft, verify, accept), with no stream synchronize between draft and verify. llama.cpp already reuses graphs (C.0 item 5), so what likely remains is the host round-trips per step: draft tokens and logits come back to the CPU, and the CPU decides acceptance.
- **Metric.** ms per step at equal mean length, and the GPU-idle fraction inside the decode window.
- **Test.**
  1. Trace today's server with Nsight Systems 2025.5.2: `& 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.5.2\target-windows-x64\nsys.exe' profile -t cuda,osrt --cuda-graph-trace=node -o E:\ABU\FAIE2\research\traces\q4ks_df7 <llama-server args as in serve.ps1>`.
  2. While it records, run `python bench.py --label trace --out runs\trace_q4ks_df7.json --categories structured --repeats 1`.
  3. Run `nsys stats --report cuda_gpu_trace,cuda_api_sum` and sum the gaps between kernels within each step.
  4. In FAIE2, micro-benchmark the same verify pass launched eagerly, replayed as a graph, and run as a persistent kernel.
- **Expected effect.** +4–12% on every category, if the gaps are 1–3 ms of the ~28 ms step. Unknown until the trace exists.

#### H2 · «وَلَا يَئُودُهُ حِفْظُهُمَا» → a verify pass that does not get heavier with width

- **Mechanism.** At 16 rows or fewer, a pass is still bound by weight reads, not compute. Each weight tile should be loaded and dequantized once, then multiplied against all k+1 rows, as a skinny tensor-core GEMM rather than k+1 GEMVs. The Gated DeltaNet chunk kernels and the flash-decode attention kernel should also be sized for 8 queries.
- **Metric.** Verify-pass ms against width 1, 2, 4, 8 and 16. Target: pass(8) / pass(1) ≤ 1.2. The FAIE2 Phase 3 bit-exactness gate (H4) must still hold.
- **Test.**
  1. Today, with no new code: `$env:CUDA_VISIBLE_DEVICES=<GPU0 uuid>; E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\build\bin\llama-bench.exe -m $T -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 1,2,4,8,16 -n 0 -r 10 -o json`. This gives the forward time per width and shows whether the ~1.9 ms per position lives in the matmuls.
  2. Then measure the same curve for each FAIE2 kernel (NVFP4 GEMM at M = 1–16 on the 27B layer shapes) in a micro-benchmark.
- **Expected effect.** The largest single lever, about ×1.5 on every category. If pass(8) ≈ 1.2× plain and drafter plus bookkeeping ≈ 3 ms, a Q4_K_S-class step falls from about 28 ms to about 19 ms (C.3). Reasoning: C.0 items 2 and 3.

#### H3 · «يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ» → draft from ahead and from behind

- **Mechanism.** Use two independent draft sources:
  - *ahead*: the DFlash2 block drafter.
  - *behind*: n-gram copies from the prompt and from text already generated, which need no model.
  Pick the source with the higher expected accepted length, or, in FAIE2, put both into one tree (H8).
- **A second reading of the same phrase.** Know the state before and after every draft position, so a rejection costs nothing. llama.cpp already does this, and C.0 item 5 shows it costs nothing visible today. FAIE2 Phase 3 must keep it.
- **Metric.** Mean accepted length per step, and tok/s.
- **Test.** In this build, multiple speculative types form a **fallback chain**: the first one that returns a draft wins (`common/speculative.cpp`, lines 2704–2740).
  1. Start the server with `.\serve.ps1 -Model $T -Tag q4ks_df7_ngram -Draft $D -SpecType 'ngram-map-k,draft-dflash' -NMax 7 -Extra @('--spec-ngram-map-k-size-n','4','--spec-ngram-map-k-size-m','8','--spec-ngram-map-k-min-hits','2')`.
  2. Run `python bench.py --label q4ks-df7-ngram --out runs\q4ks_dflash2_k7_ngram.json --repeats 3 --compare runs\q4ks_plain_q8kv.json`.
  3. Check the order of the `adding speculative implementation` lines in the log.
- **Expected effect.** About zero overall, −5% to +5%.
  - DFlash2 already accepts 6–7 of 8 tokens on code and structured output.
  - An n-gram draft that wins the chain displaces a usually better DFlash2 draft.
  - It costs minutes. The real version of this idea is the tree (H8).

#### H4 · «مَن ذَا الَّذِي يَشْفَعُ عِندَهُ إِلَّا بِإِذْنِهِ» → the lossless gate

- **Mechanism.** No drafted token enters the output unless the target model's own computation selects it. The verify rows are computed with the same kernels and the same reduction order as 1-token decode, so greedy output is byte-identical to plain decoding. llama.cpp fails this today on near-ties (DESIGN.md §1).
- **Metric.** `greedy_match_vs.all_match = true` from `bench.py --compare`, for every category at temperature 0, plus a distribution test at temperature 0.6.
- **Test.** Pass `--compare runs\q4ks_plain_q8kv.json` on every speculative run. This is the FAIE2 Phase 3 gate.
- **Expected effect.** None on speed, or slightly negative because of deterministic reductions. It is the condition that makes every other number valid.
- **Rank.** It is mandatory, so it is not ranked. (Mnemonic only: the word-level centre of the verse falls on «إِلَّا بِإِذْنِهِ», A.7.)

#### H5 · «وَلَا يُحِيطُونَ بِشَيْءٍ مِّنْ عِلْمِهِ إِلَّا بِمَا شَاءَ» and «الجذر ثابت والوزن يتكيف» → align the drafter to the target; the target stays fixed and the drafter adapts

- **Mechanism.** Acceptance is the drafter's agreement with *this exact* target. The DFlash2 drafter was trained on the official Qwen3.8-27B, but FAIE2 serves an abliterated target (DESIGN.md §6 already flags this). There are three steps:
  - (a) Measure the gap.
  - (b) Distill the drafter on the target's own greedy outputs over Ahmad's workload strata: tajwīd for the drafter.
  - (c) Optionally adapt the drafter online during a session, with the target never touched: iʿrāb, the calculus's "roots fixed, weights adapt".
- **Metric.** Mean accepted length, mainly on prose (2.58 today on Q4_K_S), with the greedy match unchanged.
- **Test.**
  - For (a): an official Qwen3.8-27B 4-bit GGUF is **not on disk**, and downloading one is Ahmad's decision. Serve it with the same `$D`, run bench on all categories, and compare `draft_acceptance`.
  - For (b): generate target outputs on the `calib_*` strata, fine-tune the drafter on GPU hours (GPU1 is busy), then re-bench.
- **Expected effect.**
  - For (a), unknown.
  - For (b) and (c), published work on online and self-distilled drafters (for example Online Speculative Decoding, Liu et al. 2023) reports acceptance gains when the input distribution shifts.
  - My estimate is prose mean length 2.6 → 3.0–3.4 (+15–30% prose tok/s), and small gains where acceptance is already 70–86%.
  - **This is the only lever in this list that can lift prose substantially** (C.3).

#### H6 · «وَسِعَ كُرْسِيُّهُ السَّمَاوَاتِ وَالْأَرْضَ» → everything resident, with room to spare

- **Mechanism.** Weights, KV cache, drafter and recurrent snapshots all stay in VRAM with at least 1.5 GB of headroom. Windows must never move CUDA memory to shared system RAM.
- **Evidence (MEASURED).** At 97% VRAM, with identical acceptance (`q6k_dflash2_k7.json` against `q6k_dflash2_k7_lowmem.json`):
  - code fell from 213 to 120 tok/s (−44%);
  - structured fell from 221 to 193 tok/s (−13%).
- **Metric.** `\GPU Process Memory(pid_*)\Shared Usage` = 0, and the variance of ms per step.
- **Test.** Make the harness refuse to score a run when Shared Usage > 0 or free VRAM < 1.5 GB. `serve.ps1` already prints `shared_mb`, but `bench.py` does not yet gate on it. Repeat at 16k and 32k context, because the KV cache and the `n_rs_seq` snapshots grow with it.
- **Expected effect.** No gain over the best run. It prevents losses of 13–44%. Effort: about an hour.
- **Rank.** A guardrail, not ranked.

#### H7 · The three pause marks (ۗ stop preferred / ۚ stop permitted / ۖ continue preferred) and Takhṣīṣ per stratum → graded draft stopping

- **Mechanism.** Stop drafting where the drafter's confidence drops, so the verify width matches what will probably be accepted, with a policy set per stratum (short for prose, long for code and structured). This build already cuts DFlash2 drafts by the selector's confidence through `--spec-draft-p-min` (`common/speculative.cpp`, lines 1263–1271).
- **Metric.** tok/s and mean length per category.
- **Test.**
  1. For each p_min in 0.3, 0.5, 0.7 and 0.9, start `.\serve.ps1 -Model $T -Tag q4ks_df7_p05 -Draft $D -SpecType draft-dflash -NMax 7 -Extra @('--spec-draft-p-min','0.5')`, changing the value and tag each time.
  2. For each, run `python bench.py --label q4ks-df7-p0.5 --out runs\q4ks_dflash2_k7_p05.json --repeats 3 --compare runs\q4ks_plain_q8kv.json`.
  3. Also run `-NMax 3`, `4` and `5` on `--categories prose`.
- **Expected effect.** Prose +5–15%; code and structured 0 to −3%.
  - Evidence: on Q6_K, k=3 beat k=7 on prose (100.4 against 95.0 tok/s, +5.7%), because every unused verify position costs about 1.9 ms.
  - A confidence cut should do at least as well on prose without giving up the long code drafts.
  - The gain shrinks once H2 makes width cheap.

#### H8 · Triangulation (`m0\triangulate.py`) → a three-source draft tree with one judge

- **Mechanism.** Three vertices feed one draft tree:
  - DFlash2's block (ahead);
  - an n-gram copy (behind);
  - the model's own MTP head (the `blk.64.nextn` tensors are present in both GGUFs) or DFlash2's second-best path.
  Shared prefixes collapse into one node, which is loosely the Δ→Y hub. The whole tree is verified in one target pass with a tree attention mask, and the longest verified path is accepted.
  Unlike m0's triangulation, which decides by vote, the judge here is the target model, so the result stays lossless.
- **Metric.** Mean accepted length at a fixed node budget (8, 12 and 16 nodes), and ms per step.
- **Test.**
  1. Log DFlash2's top-2 candidates and the n-gram candidates for each step during one run.
  2. Offline, replay those logs against the greedy text of a plain run, and compare chain against tree at the same node budget.
  3. Only then build the FAIE2 tree-verify kernel.
- **Expected effect.** Prose mean length +10–25% at 12–16 nodes. It pays off only after H2, because today each extra node costs about 1.9 ms.
- **Hard part.** Every tree branch needs its own Gated DeltaNet recurrent state.
- **Effort.** High.

#### H9 · Two sides across two GPUs (DESIGN.md §3a) → drafter on GPU1

- **Mechanism.** The drafter runs on GPU1 while GPU0 verifies. This needs GPU1, where OPC-1 runs, so it is Ahmad's decision.
- **Limit.** DFlash2 drafts from the hidden states of the verified prefix. Draft n+1 cannot start before verify n ends unless it is drafted for several possible accept outcomes.
- **Expected effect.** At most the drafter's share of the step (about 1–3 of 28 ms), less the PCIe x8 hops. Low priority.

#### H10 · تثليث Tathlīth (fewer bytes per weight) → a cheaper plain pass

- **Mechanism.** The plain pass is the floor under every step. Going from Q6_K to Q4_K_S cut it from 17.0 to 13.2 ms (MEASURED). FAIE2 Phase 2 NVFP4 kernels at about 85% of bandwidth would take a 15.6 GB model to about 10.2 ms (ARITH).
- **Why not a ternary target.** A ternary target is a different model, so it would not be lossless against Qwen3.8-27B. Ahmad's own ledger also measured post-hoc ternary on GLM-5.2 at relF ≈ 0.50.
- **Where ternary or 4-bit fits instead.** The drafter. Requantizing it from 2.06 GB (Q8_0) to about 1.1 GB saves about 0.5 ms per step (~2%), and acceptance must be re-measured.
- **Test.** Run plain and DFlash2 bench after Phase 2. For the drafter, requantize with `llama-quantize` (a CPU job), then bench.
- **Expected effect.** +8–10% today (about −3 ms from a ~28 ms step), and +20–25% after H2, when the plain pass becomes most of the step.

---

### C.2 Ranking by expected tok/s gain per unit of effort

The score is the expected change in mean tok/s across the four categories, divided by effort in days. These are rough estimates, not measurements.

| Rank | Hypothesis | Expected gain (mean of 4) | Effort | Gain per day | Note |
|---:|---|---|---|---:|---|
| 1 | **H7** graded draft stop | +2–5% (prose +5–15%) | minutes; flags only | ~35%/day | almost free; backed by measured k=3 > k=7 on prose |
| 2 | **H2** verify that stays flat with width | ×1.4–1.6 | weeks (FAIE2 Phase 2–3); the llama-bench width curve takes 10 minutes | ~3%/day | the biggest lever; decides whether 300 is reachable |
| 3 | **H5** drafter aligned to target | mean +5–10% (prose +15–30%) | a download decision plus GPU hours | ~2%/day | the only path to prose ≥ 200 |
| 4 | **H1** no idle time | +4–12% | a day to trace, then part of FAIE2 | ~1.5%/day | trace first |
| 5 | **H10** fewer bytes | +8–10% now, +20–25% after H2 | FAIE2 Phase 2 | ~1%/day | already planned in DESIGN.md |
| 6 | H3 ahead and behind (n-gram chain) | −5…+5% | minutes | ≈0 | cheap probe; low value in a fallback chain |
| 7 | H8 triangle tree | prose +10–25%, after H2 | high | <0.5%/day | needs H2 and per-branch GDN state |
| 8 | H9 drafter on GPU1 | ≤ +10% | high, and needs GPU1 | blocked | Ahmad's call |
| – | **H6** residency gate | 0 against the best run; prevents −13…−44% | about 1 hour | guardrail | do first |
| – | **H4** lossless gate | 0 | part of Phase 3 | mandatory | every number depends on it |

### C.3 What would 300 tok/s take? (ARITH; every row except "today" is a projection, not a result)

tok/s = mean accepted length ÷ step time. The inputs are the measured Q4_K_S mean lengths (5.86, 6.99, 5.86, 2.58) and a plain pass of 13.17 ms.

| Scenario | step (ms) | code | structured | translation | prose | mean |
|---|---:|---:|---:|---:|---:|---:|
| Today, Q4_K_S DFlash2 k=7 (MEASURED) | 27–30 | 206 | 244 | 193 | 95 | **184.5** |
| H2 partly done: verify(8) = 1.2 × plain; drafter + bookkeeping 3 ms | 18.8 | 312 | 372 | 312 | 137 | **283** |
| H2 + H1: verify(8) = 1.1 × plain; drafter + bookkeeping 1.5 ms | 16.0 | 366 | 437 | 366 | 161 | **333** |
| + H10: plain pass at 85% of bandwidth (10.2 ms) | 12.7 | 461 | 550 | 461 | 203 | **418** |

- **A 300 tok/s mean is reachable in arithmetic through engine work** (H2 + H1), as long as the measured accepted lengths hold.
- **Prose at 300 is not reachable through engine work alone.** It needs a mean accepted length of at least 4.8 at a 16 ms step, about 1.9× today's 2.58, and only drafter work (H5, H8) can supply that.
- **No speedup in this table is real until bench.py measures it.**

### C.4 Mappings considered and rejected

- **Turning the verse's counts into engine parameters.** Examples: 9 segments → 9-token drafts; 50 words; the 26 : 6 : 18 split; abjad totals → batch sizes. *Rejected.* No physical mechanism links these counts to memory bandwidth, acceptance or kernel tile shapes. Parameters must come from measured acceptance curves and hardware limits. (DFlash2's block of 8 is the drafter's trained block size, not a choice.)
- **The Lamé basis, the Airy gate and φ spacing as engine features.** *Rejected for FAIE2.* They are training-time model components, and Ahmad's own ledger killed the Lamé basis. They remain open questions for the AHMAD-1 9B re-test, which is a separate project.

### C.5 Run order once GPU0 is free

1. H6: add the residency gate to the harness. Until then, check `shared_mb` from `serve.ps1` by hand.
2. H7: the p_min and n-max sweep, about 6 short runs.
3. H2: the `llama-bench` width curve (10 minutes). It shows where the ~15 ms per step goes.
4. H1: one `nsys` trace of a structured run.
5. Choose the FAIE2 Phase 2 and 3 kernel priorities from steps 3 and 4.
6. H5: ask Ahmad whether to download the official Qwen3.8-27B target.

Write every result as a proof JSON under `bench\runs\`, with `--compare`.

---

## Sources

**Quran text**
- quran.com API v4: `https://api.quran.com/api/v4/quran/verses/uthmani?verse_key=2:255`, `.../verses/imlaei?verse_key=2:255`, and the word list `.../verses/by_key/2:255?words=true`.
- Tanzil text via alquran.cloud: `https://api.alquran.cloud/v1/ayah/2:255/editions/quran-uthmani,quran-simple,quran-simple-clean` (Tanzil project, https://tanzil.net).

**Morphology**
- Quranic Arabic Corpus morphology (K. Dukes, University of Leeds). Local copy: `E:\ABU\NEOCORTEX\data\corpus\quran-morphology.txt`, rows `2:255:*`.

**Tafsir**
- Tafsir Ibn Kathir: Arabic, quran.com resource 14 (`https://api.quran.com/api/v4/tafsirs/14/by_ayah/2:255`); English abridged, resource 169.

**Ring reading**
- Tarteel, "The Hidden Beauty of Ayat al-Kursi's Mirror Structure" (no scholar named): https://tarteel.ai/blog/the-hidden-beauty-of-ayat-al-kursis-mirror-structure/
- Method: R. Farrin, *Structure and Qur'anic Interpretation* (White Cloud Press, 2014); N. Sinai's review in *Journal of Qur'anic Studies* (2017); M. Cuypers; M. Douglas.

**Speculative decoding**
- X. Liu et al., "Online Speculative Decoding" (arXiv 2310.07177).

**Ahmad's files**
- `E:\ABU\FAIE2\reference\faie\ROOT_CALCULUS.md`
- `E:\ABU\FAIE2\reference\faie\THE_BRAIN_SPEC.md`
- `E:\ABU\MISSION_CONTROL\ABUZ8-BRAIN\02-PROJECTS\notes\ROOT_CALCULUS_AND_BRAIN_SPEC_2026-07-26.md`
- `E:\ABU\02_PROJECTS\AHMAD-1\GOAL.md`, `CLAUDE.md`, `NEXT_AGENT_INSTRUCTIONS.md`, `GEMINI_GEOMETRY_BRIEF.md`
- `E:\ABU\PROJECTS\BRAIN_AND_TOWN_INDEX.md`
- `D:\ABU\02_PROJECTS\MUTHALLATH-1\` (`DESIGN_v0.2.md`, `geometry.py`, `README.md`, `LEDGER.md`, `GOAL_CHECKLIST.md`, `m0\triangle_blocks.py`, `m0\triangulate.py`)
- `E:\ABU\02_PROJECTS\AHMAD1_WORLDVIEW\AHMAD_WORLDVIEW.answers.draft.md` (§5–6 only)

**FAIE2 evidence**
- `E:\ABU\FAIE2\DESIGN.md`
- `E:\ABU\FAIE2\bench\runs\*.json`
- `E:\ABU\FAIE2\bench\logs\*.err.log`
- DFlash2 llama.cpp source at `E:\ABU\MODELS\runtime\src\llama.cpp-dflash2\`, commit `f5a7ec15d`: `common/speculative.cpp`, `common/common.h`, `tools/server/server-context.cpp`, `src/llama-memory-recurrent.cpp`

**Computation**
- `kursi_analysis.py`, run with `python -I` in this session's scratch folder; the script is not stored in the project.
- The full output, every count per convention, is saved beside this file as `E:\ABU\FAIE2\research\ayat_al_kursi_counts.json`.
