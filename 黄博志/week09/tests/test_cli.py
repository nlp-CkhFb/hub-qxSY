from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_toolcli_returns_structured_json():
    env = os.environ.copy()
    env["TOOLCLI_JSON"] = "1"
    env["TOOLS_MOCK"] = "1"
    # Regression: the JSON channel must be UTF-8 even when the parent
    # process has no UTF-8 mode / PYTHONIOENCODING set.
    env.pop("PYTHONUTF8", None)
    env.pop("PYTHONIOENCODING", None)
    proc = subprocess.run(
        [sys.executable, "modes/cli/toolcli.py", "calc", "--expression", "(12+8)*3"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["data"]["value"] == 60
