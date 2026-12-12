"""Download the three MaleCNS v1.0 flat files and verify their sha256.

    python scripts/fetch_data.py data/raw
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wiring.connectome import BASE_URL, FILES  # noqa: E402

SHA256 = {
    FILES["weights"]: "9b3beab17bad5f618be3f2c02d3139a8d07b822565919c013f1e5506d93e604b",
    FILES["neurotransmitters"]: "95c9289220663abeb3409f3ad9e5a7f8a53f8093f5139d15502cd08da8879621",
    FILES["annotations"]: "2177e246113e4cfbf1e7772ec37c6da1955ff22e8063d0b1f833101f99a9a3b2",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def main(out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        path = out / name
        if not (path.exists() and sha256(path) == digest):
            print("downloading", name, flush=True)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(BASE_URL + name, tmp)
            tmp.replace(path)
        if sha256(path) != digest:
            raise SystemExit(f"sha256 mismatch for {name}")
        print("ok", name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
