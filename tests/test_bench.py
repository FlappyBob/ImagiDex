"""CPU tests that need neither the data download nor a GPU: manifests, clip selection, speed-up arithmetic, results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from imagidex.bench import libs
from imagidex.bench.select import _select

RESULTS = Path(libs.__file__).parent / "results"


@pytest.mark.parametrize("lib, n_train, n_held", [("taco_m", 307, 31), ("dextrack_taco", 307, 33)])
def test_manifest_split(lib, n_train, n_held):
    rows = libs.read(lib)
    assert sum(r["split"] == "train" for r in rows) == n_train
    assert sum(r["split"] == "held_out" for r in rows) == n_held
    for r in rows:
        assert len(r["reference_sha256"]) == 64 and len(r["object_sha256"]) == 64
        assert r["reference"].startswith("taco/references/") and r["object_dir"].startswith("taco/sim_objects/")


def test_taco_m_split_rule():
    """taco_m holds out every tenth clip of each tool, in name order (same rule as imagidex.envs.datasets.taco)."""
    rows = sorted(libs.read("taco_m"), key=lambda r: r["clip"])
    seen: dict[str, int] = {}
    for r in rows:
        seen[r["object"]] = seen.get(r["object"], 0) + 1
        assert (r["split"] == "held_out") == (seen[r["object"]] % 10 == 0), r["clip"]


def test_dextrack_taco_ids_cover_manifest():
    ids = set(libs.DEXTRACK_IDS.read_text().split())
    assert len(ids) == 1555
    assert all(r["source_id"] in ids for r in libs.read("dextrack_taco"))


def test_dir_sha256_is_order_independent(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d, names in ((a, ["x.txt", "sub/y.txt"]), (b, ["sub/y.txt", "x.txt"])):
        for n in names:
            (d / n).parent.mkdir(parents=True, exist_ok=True)
            (d / n).write_text(n)
    assert libs.dir_sha256(a) == libs.dir_sha256(b)
    (b / "x.txt").write_text("changed")
    assert libs.dir_sha256(a) != libs.dir_sha256(b)


def test_select():
    train = [("c1", "o1"), ("c2", "o1"), ("c3", "o2")]
    held = [("h1", "o1"), ("h2", "o2")]
    assert _select(train, held, None) == (["c1", "c2", "c3"], ["h1", "h2"])
    assert _select(train, held, "n:1") == (["c1"], ["h1"])
    assert _select(train, held, "clip:c3") == (["c3"], [])
    with pytest.raises(ValueError):
        _select(train, held, "clip:nope")


def test_first_reach_and_speedups():
    pytest.importorskip("matplotlib")  # plot.py's figure() imports it lazily; the arithmetic does not need it
    from imagidex.bench.plot import first_reach, speedups

    x = np.array([1.0, 2.0, 4.0])
    y = np.array([0.0, 0.5, 1.0])
    assert first_reach(x, y, 0.25) == pytest.approx(1.5)
    assert first_reach(x, y, 0.75) == pytest.approx(3.0)
    assert first_reach(x, y, 1.5) is None
    wm = pd.DataFrame({"gpu_hours": [1.0, 2.0], "sim_steps": [10.0, 20.0], "train_success": [0.4, 0.8]})
    ppo = pd.DataFrame({"gpu_hours": [2.0, 4.0], "sim_steps": [100.0, 200.0], "train_success": [0.4, 0.8]})
    rows = speedups(wm, ppo)
    assert rows[-1]["speedup_gpu_hours"] == pytest.approx(2.0)
    assert rows[-1]["speedup_sim_steps"] == pytest.approx(10.0)


@pytest.mark.parametrize("lib", ["taco_m", "dextrack_taco"])
def test_published_results_match_manifest(lib):
    res = json.loads((RESULTS / f"{lib}.json").read_text())
    rows = libs.read(lib)
    assert res["n_train"] == sum(r["split"] == "train" for r in rows)
    assert res["n_held"] == sum(r["split"] == "held_out" for r in rows)
    for method in ("WM", "PPO"):
        last = res["series"][method][-1]
        assert res["final"][method]["train"] == last["train"]
        # rates are k / n over 2 evaluation worlds per clip
        k = last["train"] * res["n_train_worlds"]
        assert abs(k - round(k)) < 1e-4
