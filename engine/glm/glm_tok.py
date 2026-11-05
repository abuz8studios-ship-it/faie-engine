"""GLM-5.3-Flash prompt -> token ids with the model's own chat template (rendered by jinja2) and the tokenizer copied
into FAIE's tree (vendor/strata_tokenizer.py, from Project Maya, MIT), both read from the pack next to our GGUF.

  python glm_tok.py "question" [more questions ...]     -> one comma-separated id list per line
"""
import sys

sys.path.insert(0, r"E:\ABU\FAIE2\engine\glm\vendor")
import jinja2  # noqa: E402
import strata_tokenizer as ST  # noqa: E402

PACK = r"E:\ABU\MODELS\llm\glm-5.3-flash-uncensored\Q3_K_M_fixed\pack\tokenizer"
_tok = ST.Tokenizer.from_dir(PACK)
_tpl = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"]).from_string(
    open(PACK + r"\chat_template.jinja", encoding="utf-8").read())


def chat_ids(messages, reasoning_effort=None):
    kw = {"messages": messages, "add_generation_prompt": True}
    if reasoning_effort:
        kw["reasoning_effort"] = reasoning_effort
    return _tok.encode(_tpl.render(**kw), parse_special=True)


def decode(ids):
    return _tok.decode(ids)


if __name__ == "__main__":
    for q in sys.argv[1:]:
        print(",".join(map(str, chat_ids([{"role": "user", "content": q}]))))
