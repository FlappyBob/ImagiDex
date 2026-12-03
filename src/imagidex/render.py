"""Headless rendering (export MUJOCO_GL=egl) and H.264 encoding. Hand collision hulls (group 2) are hidden."""

from __future__ import annotations

import subprocess
from pathlib import Path

import mujoco
import numpy as np


class Camera:
    def __init__(self, m: mujoco.MjModel, lookat, distance: float = 0.45, azimuth: float = 135.0,
                 elevation: float = -25.0, width: int = 640, height: int = 480):
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
        m.vis.global_.offheight = max(m.vis.global_.offheight, height)
        m.vis.headlight.ambient[:] = 0.5
        m.vis.headlight.diffuse[:] = 0.6
        m.vis.headlight.specular[:] = 0.1
        m.geom_rgba[(m.geom_rgba[:, :3] == 0).all(1), :3] = 0.35  # the black palm and mount, against a black background
        self.renderer = mujoco.Renderer(m, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[2] = 0

    def __call__(self, d: mujoco.MjData) -> np.ndarray:
        self.renderer.update_scene(d, camera=self.cam, scene_option=self.opt)
        return self.renderer.render()


def write_video(frames: list[np.ndarray], path: Path, fps: int = 30) -> None:
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(path)]
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
