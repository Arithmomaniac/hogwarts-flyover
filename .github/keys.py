"""Temporary: every processor suite's key, to compare this machine's with another's."""
import platform, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "src")]
from tools.testrun import suite_key
print("python", platform.python_version())
for suite, shift in (("assets", None), ("assets", 140.0), ("assets", -140.0), ("checks", None), ("site", None), ("tools", None), ("uncached", None)):
    print("KEY", suite, shift, suite_key(suite, None, shift), flush=True)
