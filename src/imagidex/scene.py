"""MuJoCo scene for screening: Hand 2.1, one free object, optionally a table. CPU only; training has its own env.

The fingers are the MJCF's own position actuators, with gravity on every link as in the MJCF. Two wrists:

* fixed: r_mount is a mocap body. Fine for a wrist that never moves.
* weld: r_mount is a free body held to a mocap target by a stiff weld. A moving mocap body has zero velocity in the
  solver, so friction would not see the hand rising and a grasped object would stay behind. Lifting needs this one.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from imagidex.hand import checked
from imagidex.paths import HAND21_MJCF, HAND21_MJCF_SHA256

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
GROUPS = (*FINGERS, "palm")
HAND_COLLISION_GROUP = 2


@dataclass(frozen=True)
class PhysicsCfg:
    timestep: float = 0.002
    friction: float = 1.0  # hand, object and table, sliding
    impratio: float = 10.0
    # Stiffest stable weld found at 2 ms: 1.1 mm static sag under the hand's weight, 1.7 mm peak during a 10 cm lift in 1 s.
    wrist_solref: tuple[float, float] = (0.004, 1.0)
    wrist_solimp: tuple[float, float, float, float, float] = (0.995, 0.9995, 0.001, 0.5, 2.0)
    max_hull_verts: int = -1  # -1 keeps every mesh's full convex hull
    self_collision: bool = True
    merge_small_parts: bool = False  # keep the largest collision part, hull the rest into one


def collision_meshes(object_dir: Path) -> list[Path]:
    """Convex parts as the URDF lists them (batch2 names them collision.obj, collision_001.obj, ...)."""
    root = ET.parse(object_dir / "object.urdf").getroot()
    return [object_dir / c.find("geometry/mesh").get("filename") for c in root.iter("collision")]


def collision_parts(object_dir: Path, merge_small: bool) -> list[dict]:
    """Keyword arguments for ``add_mesh``, one per part. Merging cuts the CCD pairs a finger near the object has to test."""
    paths = collision_meshes(object_dir)
    if not merge_small or len(paths) < 3:
        return [{"file": str(p)} for p in paths]
    meshes = [trimesh.load(p, force="mesh") for p in paths]
    largest = int(np.argmax([m.volume for m in meshes]))
    rest = trimesh.util.concatenate([m for i, m in enumerate(meshes) if i != largest]).convex_hull
    return [{"file": str(paths[largest])}, {"uservert": rest.vertices.astype(np.float32).ravel().tolist(),
                                            "userface": rest.faces.ravel().tolist()}]


def add_object(spec: mujoco.MjSpec, object_dir: Path, cfg: PhysicsCfg) -> None:
    p = json.loads((object_dir / "properties.json").read_text())
    i = np.array(p["inertia_kg_m2_column_major"]).reshape(3, 3)
    body = spec.worldbody.add_body(name="object", explicitinertial=True, mass=p["mass_kg"], ipos=p["com_m"],
                                   fullinertia=[i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]])
    body.add_freejoint(name="object_free")
    for n, source in enumerate(collision_parts(object_dir, cfg.merge_small_parts)):
        spec.add_mesh(name=f"object_{n}", inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL, maxhullvert=cfg.max_hull_verts, **source)
        geom = body.add_geom(name=f"object_{n}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"object_{n}", density=0, priority=1,
                             friction=[cfg.friction, 0.005, 0.0001], rgba=[0.9, 0.5, 0.2, 1], group=1)
        if not cfg.self_collision:
            geom.contype, geom.conaffinity = 2, 1


def edit_hand(spec: mujoco.MjSpec, cfg: PhysicsCfg, moving_wrist: bool) -> None:
    """Wrist and contact settings on the hand's own spec. Without self collision: hand 1, object 2, table 4 as contype; a
    pair collides if either contype meets the other's conaffinity."""
    if moving_wrist:
        spec.worldbody.add_body(name="wrist_target", mocap=True)
        spec.body("r_mount").add_freejoint(name="root")
        spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, name1="wrist_target", name2="r_mount",
                          objtype=mujoco.mjtObj.mjOBJ_BODY, solref=cfg.wrist_solref, solimp=cfg.wrist_solimp)
    else:
        spec.body("r_mount").mocap = True
    for geom in spec.geoms:
        if geom.group == HAND_COLLISION_GROUP:
            geom.friction = [cfg.friction, 0.005, 0.0001]
            if not cfg.self_collision:
                geom.contype, geom.conaffinity = 1, 2
    for mesh in spec.meshes:
        mesh.maxhullvert = cfg.max_hull_verts


def build_model(object_dir: Path, cfg: PhysicsCfg = PhysicsCfg(), table: bool = False,
                moving_wrist: bool = False) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(checked(HAND21_MJCF, HAND21_MJCF_SHA256)))
    spec.option.timestep = cfg.timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = cfg.impratio
    spec.option.iterations = 100
    spec.option.tolerance = 1e-8
    edit_hand(spec, cfg, moving_wrist)
    add_object(spec, object_dir, cfg)
    if table:  # top surface at z = 0; a plane, because box-mesh contacts jitter by 2 mm in MuJoCo Warp
        geom = spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.5, 0.5, 0.02],
                                       friction=[cfg.friction, 0.005, 0.0001], rgba=[0.6, 0.6, 0.62, 1])
        if not cfg.self_collision:
            geom.contype, geom.conaffinity = 4, 3
    return spec.compile()


def mount_from_wrist(m: mujoco.MjModel, pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pose of r_mount that puts the Hand 2.1 r_wrist at (pos, quat wxyz)."""
    b = m.body("r_wrist").id
    r = Rotation.from_quat(quat, scalar_first=True) * Rotation.from_quat(m.body_quat[b], scalar_first=True).inv()
    return pos - r.apply(m.body_pos[b]), r.as_quat(scalar_first=True)


class Scene:
    """Pose setters and a contact query. Finger joints use reference order, which is the actuator order."""

    def __init__(self, m: mujoco.MjModel, joint_names: list[str]):
        self.m, self.d = m, mujoco.MjData(m)
        self.joint_qpos = np.array([m.joint(n).qposadr[0] for n in joint_names])
        self.joint_dof = np.array([m.joint(n).dofadr[0] for n in joint_names])
        self.object_qpos = m.joint("object_free").qposadr[0]
        self.object_dof = m.joint("object_free").dofadr[0]
        self.moving_wrist = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wrist_target") >= 0
        self.mocap = m.body_mocapid[m.body("wrist_target" if self.moving_wrist else "r_mount").id]
        self.object_body = m.body("object").id
        self.object_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.object_body}
        self.table_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self.group_of_body = {}
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            for i, finger in enumerate(FINGERS):
                if name.startswith(f"r_{finger}"):
                    self.group_of_body[b] = i
            if name in ("r_wrist", "r_mount"):
                self.group_of_body[b] = len(FINGERS)

    def set_wrist(self, pos: np.ndarray, quat: np.ndarray) -> None:
        """Place the wrist: the target and, with a moving wrist, the hand itself."""
        self.drive_wrist(pos, quat)
        if self.moving_wrist:
            a = self.m.joint("root").qposadr[0]
            self.d.qpos[a:a + 3], self.d.qpos[a + 3:a + 7] = mount_from_wrist(self.m, pos, quat)

    def drive_wrist(self, pos: np.ndarray, quat: np.ndarray) -> None:
        """Move the target only."""
        self.d.mocap_pos[self.mocap], self.d.mocap_quat[self.mocap] = mount_from_wrist(self.m, pos, quat)

    def set_joints(self, q: np.ndarray) -> None:
        self.d.qpos[self.joint_qpos] = q

    def set_object(self, pos: np.ndarray, quat: np.ndarray) -> None:
        self.d.qpos[self.object_qpos:self.object_qpos + 3] = pos
        self.d.qpos[self.object_qpos + 3:self.object_qpos + 7] = quat

    def query(self, margin: float = 0.01) -> dict[str, np.ndarray | float]:
        """Closest hand-object contact per group, with gaps seen out to ``margin``, and the deepest self penetration.

        ``normal`` is the unit direction from the hand into the object, ``point`` the contact midpoint, ``body`` the
        hand body (-1 where nothing is within margin). ``table`` is each group's clearance above the table, inf if it
        is beyond margin or there is no table. The margin applies to this query only: stepping uses zero.
        """
        m, d = self.m, self.d
        m.geom_margin[:] = m.body_margin[:] = margin  # the broad phase reads body_margin, set when the model compiled
        mujoco.mj_fwdPosition(m, d)
        m.geom_margin[:] = m.body_margin[:] = 0.0
        n = len(GROUPS)
        dist, normal, point, body = np.full(n, np.inf), np.zeros((n, 3)), np.zeros((n, 3)), np.full(n, -1)
        self_pen, table = 0.0, np.full(n, np.inf)
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self.table_geom in (c.geom1, c.geom2):
                other = b1 if c.geom2 == self.table_geom else b2
                if other in self.group_of_body:
                    table[self.group_of_body[other]] = min(table[self.group_of_body[other]], c.dist)
            elif c.geom1 in self.object_geoms or c.geom2 in self.object_geoms:
                sign = 1.0 if c.geom2 in self.object_geoms else -1.0
                hand_body = b1 if sign > 0 else b2
                g = self.group_of_body[hand_body]
                if c.dist < dist[g]:
                    dist[g], normal[g], point[g], body[g] = c.dist, sign * c.frame[:3], c.pos, hand_body
            else:
                self_pen = max(self_pen, -c.dist)
        return {"dist": dist, "normal": normal, "point": point, "body": body, "self_pen": self_pen, "table": table}
