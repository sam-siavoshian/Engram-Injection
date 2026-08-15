"""Content-hash datasets so drift can never be silent (ENGINEERING 1)."""
from __future__ import annotations

import hashlib
import json


def manifest(obj) -> dict:
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return {"sha256": hashlib.sha256(blob).hexdigest()[:16], "n": len(obj)}
