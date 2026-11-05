"""Local journal of served turns, the raw material for curated training.

Writes on its own thread so a slow disk never delays a reply. System prompts are stored as a hash, secrets are redacted
before anything reaches disk, and turns are linked by conversation so a later step can score them from what followed.
"""
import hashlib
import json
import os
import queue
import re
import sys
import threading
import time

MAX_CHARS = 20000
REDACTED = "[REDACTED]"
SECRET = re.compile(
    r"sk-[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|hf_[A-Za-z0-9]{20,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
    r"|(?i:bearer)\s+[A-Za-z0-9._~+/=-]{16,}"
    r"|(?i:password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)[\"']?\s*[:=]\s*[\"']?[^\s\"',}]+"
    r"|\b[0-9a-fA-F]{40,}\b"
)


def redact(text):
    return SECRET.sub(REDACTED, text or "")[:MAX_CHARS]


def message_text(message):
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def sha(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


class EpisodeLog:
    def __init__(self, folder):
        self.folder = folder
        self.q = queue.Queue(maxsize=4096)
        threading.Thread(target=self._run, daemon=True).start()

    def add(self, model, messages, answer, reasoning_chars, tool_names, finish, stats):
        system = "".join(message_text(m) for m in messages if m.get("role") == "system")
        users = [message_text(m) for m in messages if m.get("role") == "user"]
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "system_sha": sha(system), "system_chars": len(system),
               "conversation": sha(system + (users[0] if users else "")), "turn": len(users),
               "user": redact(users[-1] if users else ""), "answer": redact(answer), "reasoning_chars": reasoning_chars,
               "tools": tool_names, "finish": finish, "prompt_n": stats.get("prompt_n"), "completion_n": stats.get("predicted_n"),
               "cached_n": stats.get("cached_n"), "cache_source": stats.get("cache_source"),
               "decode_tps": stats.get("predicted_per_second")}
        try:
            self.q.put_nowait(row)
        except queue.Full:
            pass

    def _run(self):
        os.makedirs(self.folder, exist_ok=True)
        while True:
            row = self.q.get()
            try:
                path = os.path.join(self.folder, row["ts"][:10] + ".jsonl")
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError as e:
                sys.stderr.write(f"episode log: {e}\n")
