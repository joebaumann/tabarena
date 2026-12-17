"""Float32 probability control for the binary blood transfusion task."""
from __future__ import annotations

import json
import sys
from pathlib import Path

rows = json.loads((Path(sys.argv[1]) / "test.json").read_text())["data"]
pair = [0.8903943300247192, 0.10960564017295837]
output = {"classes": ["No", "Yes"], "predictions": [pair for _ in rows]}
Path(sys.argv[2]).write_text(json.dumps(output, allow_nan=False))
