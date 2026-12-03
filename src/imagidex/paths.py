"""Where data, hand models, logs and outputs live. Nothing here imports MuJoCo or torch.

Everything defaults to folders under one working root, the repository checkout (or the current directory when the
package is installed elsewhere). Each location can be moved with an environment variable:

    IMAGIDEX_HOME     working root: data/, assets/, logs/, runs/, outputs/ below it   (default: repository root)
    IMAGIDEX_DATA     released reference libraries, data/taco/{references,sim_objects}  (default: $IMAGIDEX_HOME/data)
    IMAGIDEX_ASSETS   hand models fetched by scripts/fetch_assets.sh                    (default: $IMAGIDEX_HOME/assets)
    IMAGIDEX_LOGS     training runs, one folder per --run                                (default: $IMAGIDEX_HOME/logs)
    IMAGIDEX_TACO     raw TACO download, only for rebuilding references                  (default: $IMAGIDEX_DATA/taco_raw)
    IMAGIDEX_MANO     MANO model folder (MANO_RIGHT.pkl), only for rebuilding references (default: $IMAGIDEX_ASSETS/mano/models)
"""

from __future__ import annotations

import os
from pathlib import Path


def _source_root() -> Path:
    root = Path(__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").exists() else Path.cwd()


def _env(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


ROOT = _env("IMAGIDEX_HOME", _source_root())
DATA = _env("IMAGIDEX_DATA", ROOT / "data")
ASSETS = _env("IMAGIDEX_ASSETS", ROOT / "assets")
LOGS = _env("IMAGIDEX_LOGS", ROOT / "logs")
RUNS = ROOT / "runs"
OUTPUTS = ROOT / "outputs"

TACO_OUT = DATA / "taco"  # the released TACO reference library: references/*.npz + index.json, sim_objects/<tool>/
TACO_ROOT = _env("IMAGIDEX_TACO", DATA / "taco_raw")  # Hand_Poses, Object_Poses, object_models_released from TACO
MANO_MODELS = _env("IMAGIDEX_MANO", ASSETS / "mano" / "models")  # never shipped: MANO needs its own licence

# Wuji Hand 2.1 (wuji-description v2026.10.12) is the simulated hand. The references were retargeted to the beta1 hand
# (v2026.9.11) and are moved into the 2.1 wrist frame at load time, see imagidex.hand. Both files are checked by hash.
HAND21_MJCF = _env("IMAGIDEX_HAND21_MJCF", ASSETS / "wuji-description-v2026.10.12" / "hand2" / "hand2_1" / "body" / "mjcf" / "right.xml")
BETA1_MJCF = _env("IMAGIDEX_BETA1_MJCF", ASSETS / "wuji-description-v2026.9.11" / "hand2" / "hand2_beta1" / "body" / "mjcf" / "right.xml")
HAND21_MJCF_SHA256 = "01bb56ab5144545b5cd9e9202381e7859f4e78a28dfe57132f67a31d753aeabd"
BETA1_MJCF_SHA256 = "ee860215e6ae0b2f6ded7fa69d3b7ced36ab6d8a72aace99d20259aa78dc1742"
