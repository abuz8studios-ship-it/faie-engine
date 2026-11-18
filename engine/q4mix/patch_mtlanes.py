import re, sys
p = r"E:\ABU\FAIE2\engine\q4mix\faie_qmma.cuh"
s = open(p, encoding="utf-8").read()
old1 = "const uint8_t * src = tm ? Wt + (size_t) sb * RT * S + (size_t) r * S + o : Wt + (size_t) r * row_bytes + (size_t) sb * S + o;"
new1 = ("// v16: tile-major is laid out per 16-row tile, so at MT 2 row r lives in sub-tile r >> 4 (MT 1: same address as v11)\n"
        "            const uint8_t * src = tm ? Wt + (size_t) (r >> 4) * 16 * row_bytes + (size_t) sb * 16 * S + (size_t) (r & 15) * S + o\n"
        "                                     : Wt + (size_t) r * row_bytes + (size_t) sb * S + o;")
assert s.count(old1) == 1; s = s.replace(old1, new1)
old2 = "        if (!tm && qm_mt<T>(rows, cols) == 2) { qm_launch_mt<T, 2>(W, rows, cols, x16, y, nt, acc, s, 0); return; }\n"
new2 = old2 + ("        // v16 (lanes): more than 8 token rows -> 32-row CTAs, so each activation fragment feeds two weight tiles (half the\n"
               "        // L2 activation traffic, which is what bounds nt 64 at ~320 GB/s). Values are bit-identical (see k_qmma). nt <= 8 is\n"
               "        // untouched, so single-reply speed cannot change. FAIE2_QM_MT_LANES=1 turns it off for A/B.\n"
               "        if (nt > 8 && rows % 32 == 0 && qm_mt_lanes() == 2) { qm_launch_mt<T, 2>(W, rows, cols, x16, y, nt, acc, s, tm); return; }\n")
assert s.count(old2) == 1; s = s.replace(old2, new2)
old3 = "template <int T> static void qm_launch_t("
new3 = ("static inline int qm_mt_lanes() {\n"
        "    static const int v = [] { const char * e = getenv(\"FAIE2_QM_MT_LANES\"); return e ? atoi(e) : 2; }();\n"
        "    return v;\n}\n") + old3
assert s.count(old3) == 1; s = s.replace(old3, new3)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
