# Quran text (full), fetched 2026-11-03 on Ahmad's order

Source: Quran.com API v4, `GET https://api.quran.com/api/v4/quran/verses/{uthmani|imlaei|indopak}` (the same source as
`research/baqarah/data/qurancom_*_s2.json`).

| file | verses | surahs | chars | sha256 (first 16) |
|---|---|---|---|---|
| `data/qurancom_uthmani_full.json` | 6236 | 114 | 710,339 | 7d1e5c2d98f4ddac |
| `data/qurancom_imlaei_full.json` | 6236 | 114 | 687,661 | 71749989da4d2d1d |
| `data/qurancom_indopak_full.json` | 6236 | 114 | 736,662 | 0664a9bc62dec29a |

Checks: Al-Fatiha 7, Al-Baqarah 286, An-Nas 6 verses (canonical counts match).
Use: Arabic-first tokenizer work (root/pattern segmentation, tokens per Arabic word) and the Arabic bench set.
Text is kept verbatim; never edited.
