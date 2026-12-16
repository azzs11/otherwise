"""Download Criteo Uplift v2.1 (~311 MB) and verify its checksum.

uv run python scripts/download_data.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

from counterfact.data.criteo import URL

SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
DEST = Path("data/raw/criteo-research-uplift-v2.1.csv.gz")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if DEST.exists() and sha256(DEST) == SHA256:
        print("already present and verified:", DEST)
        return
    DEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEST.with_suffix(".part")
    print("downloading", URL)
    urllib.request.urlretrieve(URL, tmp)
    got = sha256(tmp)
    if got != SHA256:
        tmp.unlink()
        sys.exit(f"checksum mismatch: {got}")
    tmp.rename(DEST)
    print("ok:", DEST)


if __name__ == "__main__":
    main()
