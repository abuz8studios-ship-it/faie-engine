"""Run the serve tests that launch a scripted .py engine directly, on Windows, without changing the tests.

serve/test_multi.py and friends start serve/fake_multi_engine.py as if it were an executable, which Windows refuses
(WinError 193), so the several-conversations tests never run here.  This launches a .py argv[0] through this Python.

  python bench/run_multi_tests.py serve.test_multi serve.test_logprobs serve.test_stop     (run from engine/core)
"""
import subprocess
import sys
import unittest

_Popen = subprocess.Popen


class WindowsPyPopen(_Popen):
    def __init__(self, args, *a, **k):
        if isinstance(args, (list, tuple)) and args and str(args[0]).lower().endswith(".py"):
            args = [sys.executable, *map(str, args)]
        super().__init__(args, *a, **k)


subprocess.Popen = WindowsPyPopen
sys.path.insert(0, ".")
suite = unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:])
result = unittest.TextTestRunner(verbosity=1).run(suite)
print(f"ran {result.testsRun} failures {len(result.failures)} errors {len(result.errors)} skipped {len(result.skipped)}")
sys.exit(0 if result.wasSuccessful() else 1)
