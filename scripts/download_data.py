"""Download the released TACO reference library and checkpoints from the GitHub release, verify, unpack.

    python scripts/download_data.py                       # data -> $IMAGIDEX_DATA (default data/), checkpoints -> checkpoints/
    python scripts/download_data.py --what data           # only the reference library (~850 MB)
    python scripts/download_data.py --what checkpoints    # only the trained policies
    python scripts/download_data.py --tag v0.1.0 --out /big/disk

Every file is checked against the release's SHA256SUMS. The data are Wuji Hand 2.1 references retargeted from TACO
(CC BY 4.0, see docs/data.md); no MANO model or parameters are included.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

REPO = "FlappyBob/ImagiDex"
ROOT = Path(__file__).resolve().parents[1]


def url(tag: str, name: str) -> str:
    return f"https://github.com/{REPO}/releases/download/{tag}/{name}"


def fetch(src: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with urllib.request.urlopen(src) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while block := r.read(1 << 22):
            f.write(block)
            done += len(block)
            if total:
                print(f"\r  {dst.name}: {done / 1e6:.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    tmp.replace(dst)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    import os

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="v0.1.0")
    ap.add_argument("--what", choices=("all", "data", "checkpoints"), default="all")
    ap.add_argument("--data", type=Path, default=Path(os.environ.get("IMAGIDEX_DATA", ROOT / "data")))
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--keep-archives", action="store_true")
    a = ap.parse_args()

    cache = a.data / ".download"
    sums_file = cache / "SHA256SUMS"
    fetch(url(a.tag, "SHA256SUMS"), sums_file)
    sums = {}
    for line in sums_file.read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip().lstrip("*").split("/")[-1]] = digest
    want = [n for n in sums if (a.what in ("all", "data") and n.startswith("imagidex_taco_data")) or
            (a.what in ("all", "checkpoints") and n.endswith((".pt", ".json")) and not n.startswith("imagidex_taco_data"))]
    if not want:
        sys.exit(f"nothing to download for --what {a.what} in release {a.tag}")
    for name in want:
        dst = (cache if name.endswith(".tar") else a.checkpoints) / name
        if not (dst.exists() and sha256(dst) == sums[name]):
            fetch(url(a.tag, name), dst)
        if sha256(dst) != sums[name]:
            sys.exit(f"checksum mismatch: {dst}")
        print(f"ok  {dst}")
        if name.endswith(".tar"):
            with tarfile.open(dst) as t:
                t.extractall(a.data, filter="data")
            print(f"    unpacked into {a.data}")
            if not a.keep_archives:
                dst.unlink()
    if a.what in ("all", "data"):
        print("next: imagidex-bench check taco_m dextrack_taco   (verifies every reference against the manifests)")


if __name__ == "__main__":
    main()
