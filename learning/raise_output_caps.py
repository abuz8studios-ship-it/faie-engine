"""Raise the FAIE output cap in Hermes and OpenClaw OPC-1. Backs up first; refuses if anything but the cap would change."""
import json
import pathlib
import re
import time

import yaml

CAP = 48000
HERMES = pathlib.Path(r"E:\ABU\HERMES\home\config.yaml")
CLAW = pathlib.Path(r"C:\Users\wirec\.openclaw-OPC-1\home\openclaw.json")
SCRIPT = pathlib.Path(r"C:\Users\wirec\Documents\Codex\2026-11-03\use-weight-space-programming-to-make\outputs\qwen-evolution\configure_faie_agents.py")
STAMP = time.strftime("%Y%m%d_%H%M%S")


def backup(path):
    target = path.with_name(f"{path.name}.before_cap48k_{STAMP}")
    with target.open("xb") as f:
        f.write(path.read_bytes())
    return target


def main():
    raw = HERMES.read_bytes().decode("utf-8-sig")
    new, n = re.subn(r"(?m)^(model:\r?\n(?:  .*\r?\n)*?  max_tokens: )16384(\r?)$", rf"\g<1>{CAP}\2", raw, count=1)
    if n != 1:
        raise SystemExit("Hermes model.max_tokens not found at 16384")
    before, after = yaml.safe_load(raw), yaml.safe_load(new)
    before["model"]["max_tokens"] = CAP
    if before != after:
        raise SystemExit("Hermes edit changed more than the cap")

    text = CLAW.read_bytes().decode("utf-8")
    old = json.loads(text)
    block = re.search(r'"faie-local":\s*\{.*?"maxTokens":\s*8192', text, re.S)
    if not block:
        raise SystemExit("OpenClaw faie-local maxTokens not found at 8192")
    cnew = text[:block.start()] + block.group(0)[:-4] + str(CAP) + text[block.end():]
    want = json.loads(text)
    want["models"]["providers"]["faie-local"]["models"][0]["maxTokens"] = CAP
    if json.loads(cnew) != want or old == want:
        raise SystemExit("OpenClaw edit changed more than the cap")

    src = SCRIPT.read_text(encoding="utf-8")
    if "'maxTokens':8192" not in src:
        raise SystemExit("configure script no longer holds the old cap")

    print("backup", backup(HERMES))
    print("backup", backup(CLAW))
    print("backup", backup(SCRIPT))
    for path, data in ((HERMES, new), (CLAW, cnew), (SCRIPT, src.replace("'maxTokens':8192", f"'maxTokens':{CAP}"))):
        tmp = path.with_name(path.name + ".cap_tmp")
        tmp.write_bytes(data.encode("utf-8"))
        tmp.replace(path)
    print("raised to", CAP)


if __name__ == "__main__":
    main()
