# Data

## What is released

`python scripts/download_data.py --what data` unpacks into `$IMAGIDEX_DATA` (default `data/`):

```
data/taco/references/index.json            one entry per clip: {"cases": {<clip>: {"object": <tool>, ...}}}
data/taco/references/<clip>.npz            one retargeted reference per clip (1,846 clips)
data/taco/sim_objects/<tool>/              collision model of each of the 117 tools (convex parts)
```

Clip names encode the tool and the TACO recording each clip comes from.

A reference holds the Wuji Hand wrist pose and 20 finger joint angles, the tool pose and timestamps, retargeted from the
right hand of a TACO recording. The wrist poses are in the frame of the Hand beta1 model the retargeting used; the
loader (`imagidex.envs.library.load_clip`, `imagidex.hand.wrist_pose_to_hand21`) moves them into the Hand 2.1 wrist
frame, which is why `scripts/fetch_assets.sh` fetches both hand models. Only the right hand and the tool are used; the
left hand and its target object are not part of this release.

## How the references were made

1. TACO hand poses (MANO) were turned into 3D hand keypoints, and tool poses and meshes were taken from TACO.
2. The keypoints were retargeted to the Wuji Hand (wrist pose and joint angles) with an optimisation-based retargeter.
   The retargeter is not part of this release.
3. Each tool mesh was decomposed into at most eight convex parts for simulation (`sim_objects/`).

No MANO model files, MANO parameters or MANO vertices are included.

## Quality

The references are kinematic retargets and are not guaranteed to be physically executable. `imagidex-qc` measures,
per clip, hand-object and hand-table penetration, unsupported tool frames, joint-limit violations, and whether
replaying the reference open loop in the simulator reaches the clip end. On `taco_m`, 315 of 338 clips have the hand
more than 10 mm into the table (median 18 mm) and no clip survives open-loop replay. The policy has to correct for
this, which is part of what the tracking success measures. Flagged clips are kept in every library.

## Licence

The released references and tool models are derivatives of [TACO](https://github.com/leolyliu/TACO-Instructions)
(Liu et al., CVPR 2024) and are shared under CC BY 4.0. If you use them, cite TACO as well as this repository.
