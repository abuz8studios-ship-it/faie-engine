"""Point Hermes and OpenClaw at one FAIE brain. Backs up first; refuses if anything but model id and context would change.
  python point_agents.py <model id> <context tokens>
"""
import json
import pathlib
import re
import sys
import time

import yaml

MODELS = ("qwen3.8-27b-faie2", "qwen3.8-flash-next-faie2fn", "glm-5.3-flash")
HERMES = pathlib.Path(r"E:\ABU\HERMES\home\config.yaml")
CLAW = pathlib.Path(r"C:\Users\wirec\.openclaw-OPC-1\home\openclaw.json")
STAMP = time.strftime("%Y%m%d_%H%M%S")


def swap(text, model):
    for other in MODELS:
        if other != model:
            text = text.replace(other, model)
    return text


def write(path, old, new):
    backup = path.with_name(f"{path.name}.before_point_{STAMP}")
    with backup.open("xb") as f:
        f.write(old.encode("utf-8"))
    tmp = path.with_name(path.name + ".point_tmp")
    tmp.write_bytes(new.encode("utf-8"))
    tmp.replace(path)
    print("backup", backup)


def main():
    model, ctx = sys.argv[1], int(sys.argv[2])
    if model not in MODELS:
        raise SystemExit("unknown model")
    h = HERMES.read_bytes().decode("utf-8-sig")
    hn = re.sub(r"(?m)^(\s+context_length: )\d+(\r?)$", rf"\g<1>{ctx}\2", swap(h, model))
    parsed = yaml.safe_load(hn)
    # Hermes's own default may be another brain (e.g. Muse): then only the faie-local provider is ours to change.
    ours = yaml.safe_load(h)["model"]["default"] in MODELS
    if (ours and parsed["model"]["default"] != model) or parsed["providers"]["faie-local"]["context_length"] != ctx:
        raise SystemExit("Hermes edit did not land")
    before = yaml.safe_load(h)
    if ours:
        before["model"]["default"] = model
    before["providers"]["faie-local"] = parsed["providers"]["faie-local"]
    if before != parsed:
        raise SystemExit("Hermes edit changed more than model and context")

    c = CLAW.read_bytes().decode("utf-8")
    cn = swap(c, model)
    start = cn.index('"faie-local"')
    head, tail = cn[:start], cn[start:]
    tail = re.sub(r'"contextWindow":\s*\d+', f'"contextWindow": {ctx}', tail, count=1)
    cn = head + tail
    data = json.loads(cn)
    entry = data["models"]["providers"]["faie-local"]["models"][0]
    if entry["id"] != model or entry["contextWindow"] != ctx or data["agents"]["defaults"]["model"]["primary"] != "faie-local/" + model:
        raise SystemExit("OpenClaw edit did not land")
    write(HERMES, h, hn)
    write(CLAW, c, cn)
    print("agents now on", model, "context", ctx)


if __name__ == "__main__":
    main()
