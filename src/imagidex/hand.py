"""Wuji Hand 2.1 and the beta1 -> 2.1 wrist frame change.

The references were retargeted to beta1 with ``r_wrist`` as the free root. Hand 2.1's finger chain is beta1's up to a
fixed rotation of the wrist frame, so reference wrist poses move into the 2.1 wrist frame and joint angles are kept.
We checked both claims against the references' own keypoints.
"""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from imagidex.paths import BETA1_MJCF, BETA1_MJCF_SHA256, HAND21_MJCF, HAND21_MJCF_SHA256

# Order of robot_keypoints: r_wrist, then four points per finger. *_tip are sites, the rest are bodies.
KEYPOINT_NAMES = (
    "r_wrist",
    "r_thumb_proximal_abd", "r_thumb_middle", "r_thumb_distal", "r_thumb_tip",
    "r_index_finger_proximal_abd", "r_index_finger_middle", "r_index_finger_distal", "r_index_finger_tip",
    "r_middle_finger_proximal_abd", "r_middle_finger_middle", "r_middle_finger_distal", "r_middle_finger_tip",
    "r_ring_finger_proximal_abd", "r_ring_finger_middle", "r_ring_finger_distal", "r_ring_finger_tip",
    "r_pinky_proximal_abd", "r_pinky_middle", "r_pinky_distal", "r_pinky_tip",
)


def checked(path: Path, sha256: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/fetch_assets.sh (or set IMAGIDEX_ASSETS / IMAGIDEX_HAND21_MJCF)")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"hash mismatch: {path} is {digest}, expected {sha256}")
    return path


def _quat_mat(q: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(q, scalar_first=True).as_matrix()


def _frames_in_wrist(mjcf: Path) -> dict[str, np.ndarray]:
    """Every body origin and fingertip site of an MJCF at the zero pose, in its r_wrist frame."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def vec(s: str | None, n: int) -> np.ndarray:
        return np.array([float(t) for t in s.split()]) if s else (np.zeros(3) if n == 3 else np.array([1.0, 0, 0, 0]))

    def walk(body, rot, pos):
        rot = rot @ _quat_mat(vec(body.get("quat"), 4))
        out[body.get("name")] = (rot, pos)
        for el in body:
            if el.tag == "site" and el.get("name", "").endswith("_tip"):
                out[el.get("name")] = (rot, pos + rot @ vec(el.get("pos"), 3))
            elif el.tag == "body":
                walk(el, rot, pos + rot @ vec(el.get("pos"), 3))

    for body in ET.parse(mjcf).getroot().find("worldbody").findall("body"):
        walk(body, np.eye(3), vec(body.get("pos"), 3))
    rw, pw = out["r_wrist"]
    return {k: rw.T @ (p - pw) for k, (_, p) in out.items() if k not in ("r_wrist", "r_mount")}


@lru_cache(maxsize=1)
def wrist_offset() -> tuple[np.ndarray, np.ndarray]:
    """(R, t) with ``x_2.1 = R x_beta1 + t`` for a hand point in the two wrist frames (Kabsch over 25 points)."""
    b = _frames_in_wrist(checked(BETA1_MJCF, BETA1_MJCF_SHA256))
    n = _frames_in_wrist(checked(HAND21_MJCF, HAND21_MJCF_SHA256))
    keys = sorted(set(b) & set(n))
    if len(keys) != 25:
        raise RuntimeError(f"expected 20 link origins + 5 fingertips in both MJCFs, got {len(keys)}")
    p, q = np.array([b[k] for k in keys]), np.array([n[k] for k in keys])
    cp, cq = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p - cp).T @ (q - cq))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    rot = vt.T @ d @ u.T
    return rot, cq - rot @ cp


def wrist_pose_to_hand21(pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Beta1 wrist poses (..., 3), (..., 4 wxyz) -> the Hand 2.1 wrist poses that put the fingers in the same place."""
    rot, t = wrist_offset()
    r_new = Rotation.from_quat(quat.reshape(-1, 4), scalar_first=True) * Rotation.from_matrix(rot.T)
    p_new = pos.reshape(-1, 3) - r_new.apply(t)
    return p_new.reshape(pos.shape), r_new.as_quat(scalar_first=True).reshape(quat.shape)
