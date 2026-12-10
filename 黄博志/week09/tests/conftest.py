from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Tests must never hit the network.  Live network tools are covered by the
# recording fixtures in tools/fixtures.json.
os.environ["TOOLS_MOCK"] = "1"
