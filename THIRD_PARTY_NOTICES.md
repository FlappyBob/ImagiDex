# Third-party notices

| Component | Use in ImagiDex | Licence |
|---|---|---|
| [SuperMimic-Rep](https://github.com/LaoYang1994/SuperMimic-Rep) | World-model, imagination, policy, training and environment modules are adapted from it (files marked "Adapted from LaoYang1994/SuperMimic-Rep") | MIT, [LICENSES/SuperMimic-Rep.txt](LICENSES/SuperMimic-Rep.txt) |
| [mjlab](https://github.com/mujocolab/mjlab) | Environment framework, PPO runner wrapper (dependency) | Apache-2.0 |
| [MuJoCo](https://github.com/google-deepmind/mujoco), [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) | Simulator (dependency) | Apache-2.0 |
| [rsl_rl](https://github.com/leggedrobotics/rsl_rl) | PPO (dependency) | BSD-3-Clause |
| [wuji-description](https://github.com/wuji-technology/wuji-description) | Wuji Hand 2.1 and beta1 MJCF and meshes, fetched by `scripts/fetch_assets.sh`, not redistributed | MIT |
| [TACO](https://github.com/leolyliu/TACO-Instructions) | Source of the hand and tool motions and tool meshes behind the released references and collision models | CC BY 4.0 (released derivatives keep this licence, see [docs/data.md](docs/data.md)) |
| MANO | Used to fit TACO hand keypoints before retargeting. Not included in any form: no model files, no MANO parameters or vertices in the released data | MANO licence (not redistributed) |

The DexTrack TACO sequence-id list in `src/imagidex/bench/manifests/dextrack_taco_ids.txt` is a list of TACO sequence
identifiers found in DexTrack's public data release; no DexTrack data is included.
