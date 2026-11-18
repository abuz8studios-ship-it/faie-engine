"""Tests only: on Windows, start a stand-in engine that is a .py file.

StrataEngine starts its engine as an executable, which is what a real engine is.  The scripted engines of test_multi and
test_logprobs are .py files with a #! line: POSIX runs them, Windows refuses them (WinError 193), so those tests never
ran here.  Importing this module makes such a start go through this Python.  serve/server.py is not touched, and nothing
imports this outside the tests.  On other systems it does nothing.
"""
from __future__ import annotations

import os
import subprocess
import sys

if os.name == "nt":
    _Popen = subprocess.Popen

    class _PyEnginePopen(_Popen):
        def __init__(self, args, *a, **k):
            if isinstance(args, (list, tuple)) and args and str(args[0]).lower().endswith(".py"):
                args = [sys.executable, *map(str, args)]
            super().__init__(args, *a, **k)

    subprocess.Popen = _PyEnginePopen
