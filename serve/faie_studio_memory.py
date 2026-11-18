"""Bounded read-only Studio adapter for an owner-selected FAIE checkpoint.

The CLI and checkpoint paths are configured locally, never selected by HTTP.
No inference job, learning operation or checkpoint write is exposed here.
"""
from pathlib import Path
import json
import os
import subprocess
import sys


class StudioMemory:
    def __init__(self, cli, checkpoint):
        self.cli = Path(cli).resolve() if cli else None
        self.checkpoint = Path(checkpoint).resolve() if checkpoint else None

    def status(self):
        available = bool(self.cli and self.cli.is_file() and self.checkpoint and
                         all((self.checkpoint / name).is_file()
                             for name in ("facts.bin", "edges.bin", "encoder.bin")))
        return {"available": available, "mode": "read-only", "label": self.checkpoint.name if self.checkpoint else "Not configured",
                "description": "Owner-selected learned checkpoint. The bundled controlled checkpoint is a twelve-concept demonstration; Arabic roots and relations are supplied annotations.",
                "reason": "" if available else "Configure the existing FAIE memory CLI and checkpoint in the local launcher.",
                "examples": ["source of water", "عين"] if available else []}

    def query(self, body):
        if not isinstance(body, dict) or set(body) != {"query"}:
            raise ValueError("Supply only a query field")
        query = body["query"]
        if not isinstance(query, str) or not query.strip() or len(query.encode("utf8")) > 4096:
            raise ValueError("Query must contain 1..4096 UTF8 bytes")
        if not self.status()["available"]:
            raise ValueError("Semantic memory is not configured")
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        result = subprocess.run([str(python), str(self.cli), "--checkpoint", str(self.checkpoint), "--query", query],
                                capture_output=True, timeout=20, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode or len(result.stdout) > 32768:
            raise ValueError("Memory query failed; checkpoint was not modified")
        try:
            answer = json.loads(result.stdout.decode("utf8"))
        except (ValueError, UnicodeError) as error:
            raise ValueError("Memory returned an invalid response") from error
        if not isinstance(answer, dict) or answer.get("ok") is not True:
            raise ValueError("Memory returned an unsuccessful response")
        allowed = {"ok", "found", "reason", "surface", "revision", "method", "value", "value_base64", "steps",
                   "explicit_buffer_bytes", "weights_before_sha256", "weights_after_sha256"}
        return {key: value for key, value in answer.items() if key in allowed}
