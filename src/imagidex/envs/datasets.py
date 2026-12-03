"""Which clips a run trains on and which it holds out.

    taco_m, taco_l      TACO tiers by tool model (taco_m: one model each of brush, spatula, spoon, knife, roller, eraser;
                        taco_l: all 117 tools). Every tenth clip of each tool, in name order, is held out.
    bench:<lib>         a benchmark library with a fixed manifest, imagidex/bench/manifests/<lib>.csv (taco_m, dextrack_taco)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace

from imagidex.envs.grasp_env import PHYSICS
from imagidex.envs.library import ClipSource
from imagidex.paths import TACO_OUT
from imagidex.scene import PhysicsCfg

TACO_TIERS = {"taco_s": ("taco_178",), "taco_m": ("taco_178", "taco_181", "taco_198", "taco_205", "taco_164", "taco_067"), "taco_l": None}
BENCH_PREFIX = "bench:"  # bench:<library> reads imagidex/bench/manifests/<library>.csv, see imagidex.bench.libs


class _Names(tuple):
    """argparse choices: the fixed names, plus any bench:<library>."""

    def __contains__(self, name: object) -> bool:
        return (isinstance(name, str) and name.startswith(BENCH_PREFIX)) or super().__contains__(name)


NAMES = _Names(tuple(TACO_TIERS))


@dataclass(frozen=True)
class Dataset:
    train: list[ClipSource]
    held_out: list[ClipSource]
    object_dirs: dict[str, str]
    z_offset: float = 0.0
    episode_length_s: float = 6.0
    physics: PhysicsCfg = field(default=PHYSICS)


def taco(tier: str, objects: tuple[str, ...] | None = None) -> Dataset:
    """Retargeted TACO references of a tier. Every tenth clip of each tool, in name order, is held out. The tools start
    and end on the table, so nothing is lifted; collision uses the eight-part convex decompositions in sim_objects/."""
    index_file = TACO_OUT / "references" / "index.json"
    if not index_file.exists():
        raise FileNotFoundError(f"{index_file} not found: download the reference data first (python scripts/download_data.py), "
                                "or point IMAGIDEX_DATA at it")
    index = json.loads(index_file.read_text())
    keep = objects or TACO_TIERS[tier]
    cases = sorted((k, v["object"]) for k, v in index["cases"].items() if keep is None or v["object"] in keep)
    train, held_out, seen = [], [], {}
    for k, obj in cases:
        seen[obj] = seen.get(obj, 0) + 1
        (held_out if seen[obj] % 10 == 0 else train).append(ClipSource(str(TACO_OUT / "references" / f"{k}.npz"), obj))
    names = sorted(seen)
    return Dataset(train, held_out, {n: str(TACO_OUT / "sim_objects" / n) for n in names}, episode_length_s=10.0,
                   physics=replace(PHYSICS, merge_small_parts=False))


def load(name: str, objects: tuple[str, ...] | None = None) -> Dataset:
    if name.startswith(BENCH_PREFIX):
        from imagidex.bench.libs import dataset as bench_dataset

        return bench_dataset(name.removeprefix(BENCH_PREFIX), objects)
    if name in TACO_TIERS:
        return taco(name, objects)
    raise ValueError(f"unknown dataset {name!r}: expected one of {list(TACO_TIERS)} or bench:<lib>")
