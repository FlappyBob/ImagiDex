"""Benchmark libraries: which reference clips each one holds, and how they become a training dataset.

A library is a list of retargeted Wuji Hand 2.1 references plus the object each one moves. Its manifest
(imagidex/bench/manifests/<lib>.csv, in git) fixes the clips, the train / held-out split and a SHA-256 of every reference
file and object folder, so a rerun can prove it trains on the same data. The data themselves are the released TACO
reference library under $IMAGIDEX_DATA (default data/), see scripts/download_data.py.

    imagidex-bench list                    # libraries and their status
    imagidex-bench check taco_m            # recompute every checksum against the manifest
    imagidex-bench build taco_m            # rewrite the manifest from data/ (maintainers)

Training and evaluation read a library as --dataset bench:<lib> (imagidex.envs.datasets routes it to dataset() below).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from imagidex.paths import DATA

MANIFESTS = Path(__file__).resolve().parent / "manifests"
COLUMNS = ("clip", "object", "split", "reference", "object_dir", "frames", "seconds", "hands", "source", "source_id",
           "reference_sha256", "object_sha256")


@dataclass(frozen=True)
class Lib:
    name: str
    title: str  # figure title: the data, not the method
    users: str  # which published methods train or test on this data
    source: str  # where the human motion comes from
    hands: int  # 1 or 2
    status: str  # ready | needs-data | needs-bimanual
    z_offset: float = 0.0
    episode_length_s: float = 10.0
    note: str = ""


LIBS = {
    "taco_m": Lib("taco_m", "TACO-M (6 tools)", "this work", "TACO bimanual tool use, right hand and tool only", 1, "ready",
                  note="same data and split as the TACO-M results: every tenth clip of each tool is held out"),
    "dextrack_taco": Lib("dextrack_taco", "TACO clips used by DexTrack", "DexTrack (TACO_Tracking_PK_reduced)",
                         "TACO bimanual tool use, right hand and tool only", 1, "ready",
                         note="340 clips drawn by hash from the 1048 TACO-L clips whose TACO sequence is in DexTrack's 1555-clip release"),
    "grab": Lib("grab", "GRAB clips used by DexTrack", "DexTrack (GRAB_Tracking_PK_reduced_300)", "GRAB whole-body capture (hand and object only)",
                1, "needs-data", note="needs the raw GRAB MANO data (registration and licence)"),
    "oakink2": Lib("oakink2", "OakInk-V2 clips used by ManipTrans", "ManipTrans", "OakInk-V2 bimanual manipulation", 2, "needs-data",
                   note="needs OakInk-V2 (licence) and a two-hand environment"),
    "taco_bimanual": Lib("taco_bimanual", "TACO bimanual clips", "DexTrack / ManipTrans (TACO)", "TACO: right hand with the tool, left hand with the target",
                         2, "needs-bimanual", note="needs the left-hand references and a two-hand environment"),
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dir_sha256(path: Path) -> str:
    """SHA-256 over (relative name, file SHA-256) of every file under a folder, in name order."""
    h = hashlib.sha256()
    for p in sorted(q for q in path.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(path).as_posix()).encode())
        h.update(file_sha256(p).encode())
    return h.hexdigest()


def name_hash(name: str) -> int:
    return int(hashlib.sha1(name.encode()).hexdigest()[:8], 16)


# --- builders: each returns rows without checksums ----------------------------------------------------------------

def _taco_rows(keep: set[str] | None, objects: tuple[str, ...] | None) -> list[dict]:
    index = json.loads((DATA / "taco/references/index.json").read_text())
    rows = []
    for k, v in sorted(index["cases"].items()):
        if (objects is None or v["object"] in objects) and (keep is None or k in keep):
            rows.append({"clip": k, "object": v["object"], "reference": f"taco/references/{k}.npz", "object_dir": f"taco/sim_objects/{v['object']}",
                         "frames": v.get("frames", ""), "hz": v.get("hz", ""), "hands": 1, "source": "TACO", "source_id": "_".join(k.split("_")[-2:])})
    return rows


def build_taco_m() -> list[dict]:
    from imagidex.envs.datasets import TACO_TIERS
    rows = _taco_rows(None, TACO_TIERS["taco_m"])
    seen: dict[str, int] = {}
    for r in rows:  # same split as imagidex.envs.datasets.taco: every tenth clip of each tool, in name order
        seen[r["object"]] = seen.get(r["object"], 0) + 1
        r["split"] = "held_out" if seen[r["object"]] % 10 == 0 else "train"
    return rows


DEXTRACK_IDS = MANIFESTS / "dextrack_taco_ids.txt"  # TACO sequence ids in DexTrack's release, so a rebuild needs no DexTrack data
DEXTRACK_TACO_SIZE = 340


def build_dextrack_taco() -> list[dict]:
    ids = set(DEXTRACK_IDS.read_text().split())
    overlap = [r for r in _taco_rows(None, None) if r["source_id"] in ids]
    print(f"[dextrack_taco] {len(ids)} DexTrack TACO ids, {len(overlap)} of our TACO-L references share one")
    rows = sorted(overlap, key=lambda r: name_hash(r["clip"]))[:DEXTRACK_TACO_SIZE]
    # Hold out about one clip in ten, by hash, but never a tool's only training clip: held-out clips test new motions of
    # seen tools, as in TACO-M / TACO-L.
    by_obj: dict[str, list[dict]] = {}
    for r in rows:
        by_obj.setdefault(r["object"], []).append(r)
    for clips in by_obj.values():
        for r in clips:
            r["split"] = "train"
        if len(clips) >= 2:
            for r in sorted(clips, key=lambda r: name_hash("held:" + r["clip"])):
                if name_hash("split:" + r["clip"]) % 10 == 0 and sum(c["split"] == "train" for c in clips) > 1:
                    r["split"] = "held_out"
    return sorted(rows, key=lambda r: r["clip"])


BUILDERS = {"taco_m": build_taco_m, "dextrack_taco": build_dextrack_taco}


# --- manifest I/O ---------------------------------------------------------------------------------------------------

def build(name: str) -> Path:
    if name not in BUILDERS:
        raise SystemExit(f"{name}: status {LIBS[name].status}; {LIBS[name].note}")
    import numpy as np
    rows = BUILDERS[name]()
    obj_sha: dict[str, str] = {}
    for r in rows:
        ref = DATA / r["reference"]
        r["reference_sha256"] = file_sha256(ref)
        z = np.load(ref)
        if "timestamps_s" in z.files:  # retargeted reference
            t = z["timestamps_s"]
            r["frames"], r["seconds"] = len(t), f"{t[-1] - t[0]:.2f}"
        else:  # frozen reference at the 50 Hz control rate
            r["frames"], r["seconds"] = len(z["joints"]), f"{len(z['joints']) * 0.02:.2f}"
        r.pop("hz", None)
        if r["object_dir"] not in obj_sha:
            obj_sha[r["object_dir"]] = dir_sha256(DATA / r["object_dir"])
        r["object_sha256"] = obj_sha[r["object_dir"]]
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    out = MANIFESTS / f"{name}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    n_train = sum(r["split"] == "train" for r in rows)
    print(f"[{name}] {len(rows)} clips ({n_train} train, {len(rows) - n_train} held out), {len(obj_sha)} objects, "
          f"{sum(float(r['seconds']) for r in rows) / 60:.1f} min -> {out}")
    return out


def read(name: str) -> list[dict]:
    path = MANIFESTS / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"no manifest for library {name!r} (have {sorted(p.stem for p in MANIFESTS.glob('*.csv'))})")
    with open(path) as f:
        return list(csv.DictReader(f))


def check(name: str) -> int:
    """Number of clips whose reference or object folder does not match the manifest."""
    bad, obj_ok = 0, {}
    rows = read(name)
    for r in rows:
        if r["object_dir"] not in obj_ok:
            obj_ok[r["object_dir"]] = (DATA / r["object_dir"]).is_dir() and dir_sha256(DATA / r["object_dir"]) == r["object_sha256"]
        ref = DATA / r["reference"]
        ok = ref.exists() and file_sha256(ref) == r["reference_sha256"] and obj_ok[r["object_dir"]]
        if not ok:
            bad += 1
            print(f"[{name}] MISMATCH {r['clip']}")
    print(f"[{name}] checked {len(rows)} clips under {DATA}, {bad} mismatches")
    return bad


def dataset(name: str, objects: tuple[str, ...] | None = None):
    """The library as an imagidex Dataset (same physics as the TACO tiers)."""
    from imagidex.envs.datasets import PHYSICS, Dataset
    from imagidex.envs.library import ClipSource
    lib = LIBS[name]
    rows = [r for r in read(name) if objects is None or r["object"] in objects]
    clip = lambda r: ClipSource(str(DATA / r["reference"]), r["object"])  # noqa: E731
    dirs = {r["object"]: str(DATA / r["object_dir"]) for r in sorted(rows, key=lambda r: r["object"])}
    return Dataset([clip(r) for r in rows if r["split"] == "train"], [clip(r) for r in rows if r["split"] == "held_out"], dirs,
                   z_offset=lib.z_offset, episode_length_s=lib.episode_length_s, physics=replace(PHYSICS, merge_small_parts=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark library manifests: list, check checksums, build.")
    ap.add_argument("cmd", choices=("build", "check", "list"))
    ap.add_argument("libs", nargs="*")
    a = ap.parse_args()
    if a.cmd == "list":
        for lib in LIBS.values():
            n = len(read(lib.name)) if (MANIFESTS / f"{lib.name}.csv").exists() else "-"
            print(f"{lib.name:15s} {lib.status:15s} hands {lib.hands}  clips {n!s:5s} {lib.title}  [{lib.note}]")
        return
    bad = 0
    for name in a.libs:
        if a.cmd == "build":
            build(name)
        else:
            bad += check(name)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
