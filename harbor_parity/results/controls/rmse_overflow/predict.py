"""Invalid submission control for regression RMSE overflow."""
import json
import sys
from pathlib import Path

rows = json.loads((Path(sys.argv[1]) / "test.json").read_text())["data"]
output = {"classes": [], "predictions": [[1e200] for _ in rows]}
Path(sys.argv[2]).write_text(json.dumps(output, allow_nan=False))
