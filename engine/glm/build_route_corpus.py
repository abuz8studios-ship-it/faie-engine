"""Routing-profile corpus for expert placement: chat prompts across the traffic FAIE serves (English, code, business,
Arabic, Quran text), rendered with GLM's chat template, one id line each -> route_corpus_<date>.txt for G2_PROMPTS.
None of bench/faie_glm_served.py's prompts are in here, so a bench after re-placement stays fair.

  python build_route_corpus.py 20261103
"""
import json
import os
import sys

from glm_tok import chat_ids

HERE = os.path.dirname(os.path.abspath(__file__))
QURAN = r"E:\ABU\FAIE2\docs\research\quran\data\qurancom_imlaei_full.json"

PROMPTS = [
    "Summarize the causes of the 2008 financial crisis in five bullet points.",
    "What is the difference between TCP and UDP? Give a use case for each.",
    "Write a haiku about the desert at night.",
    "Explain gradient descent to a high-school student.",
    "Draft a polite email asking a client to pay an overdue invoice.",
    "Compare renting versus buying a home for a young family.",
    "How do vaccines train the immune system?",
    "List the planets of the solar system with one fact each.",
    "What are the main ideas of stoic philosophy?",
    "Give me a 3-day workout plan for a beginner.",
    "Write a SQL query that returns the top 5 customers by total order value.",
    "Implement binary search in C++ and explain its complexity.",
    "Fix this Python bug: for i in range(len(xs)): if xs[i] == target: return i; return -1 is returning too early.",
    "Write a bash script that backs up a folder to a dated zip file.",
    "Explain what a CUDA warp is and why divergence hurts performance.",
    "Write a React component that shows a counter with + and - buttons.",
    "How does a hash map handle collisions?",
    "Write a regex that matches a valid email address and explain it.",
    "Create a one-page business plan outline for a car detailing shop.",
    "How should a small dealership price used cars against the market?",
    "Write three Instagram captions for a new coffee shop opening.",
    "What KPIs should a SaaS startup track in its first year?",
    "Write a short product description for wireless earbuds.",
    "How do I negotiate a lower rent for my store?",
    "ما هي عاصمة المملكة العربية السعودية؟ أجب بجملة واحدة.",
    "اكتب فقرة قصيرة عن أهمية القراءة.",
    "اشرح الفرق بين الفعل الماضي والفعل المضارع مع أمثلة.",
    "ما هو الجذر الثلاثي لكلمة مكتبة؟ وما الكلمات المشتقة منه؟",
    "اكتب رسالة شكر لموظف متميز.",
    "كيف أبدأ مشروعا صغيرا بميزانية محدودة؟",
    "ترجم إلى الإنجليزية: العلم نور والجهل ظلام.",
    "اشرح باختصار كيف يعمل الذكاء الاصطناعي.",
    "Translate to Arabic: The meeting is postponed until next Monday.",
    "Explain the triliteral root system of Arabic morphology with examples.",
]


def quran_prompts():
    vs = json.load(open(QURAN, encoding="utf-8"))["verses"]
    picks = ["1:1", "2:255", "2:286", "36:1", "55:1", "55:9", "67:1", "93:1", "96:1", "103:1", "112:1", "114:1"]
    text = {v["verse_key"]: v["text_imlaei"] for v in vs}
    out = [f"اشرح معنى هذه الآية باختصار: {text[k]}" for k in picks[:8]]
    out += [f"ما هي الكلمات الرئيسية وجذورها في هذه الآية؟ {text[k]}" for k in picks[8:]]
    return out


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "x"
    allp = PROMPTS + quran_prompts()
    path = os.path.join(HERE, f"route_corpus_{tag}.txt")
    with open(path, "w") as f:
        for p in allp:
            f.write(",".join(map(str, chat_ids([{"role": "user", "content": p}]))) + "\n")
    print(len(allp), "prompts ->", path)
