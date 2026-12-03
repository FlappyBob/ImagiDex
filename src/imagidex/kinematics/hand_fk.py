# Adapted from LaoYang1994/SuperMimic-Rep (MIT), see LICENSES/SuperMimic-Rep.txt.
"""Differentiable batched forward kinematics for Hand 2.1 (torch).

Built from a compiled ``MjModel`` of the hand alone with a free ``r_mount``, so the tree, joint axes and anchors are
exactly MuJoCo's. Fingertip sites become massless fixed bodies, so ``forward`` returns them like any other link.

``qpos`` is (..., 27): root position, root quaternion wxyz, 20 hinges. ``qvel`` is (..., 26): root linear velocity in
world, root angular velocity in the **body** frame, 20 hinge rates. Those are MuJoCo's free-joint conventions.

Quaternion math is element-wise (no 3x3 matmuls) so results are unaffected by TF32. Velocities propagate down the tree:

    w_b = w_parent + axis_w * qdot
    v_b = v_parent + w_parent x (p_b - p_parent) + (axis_w * qdot) x (p_b - anchor_w)
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from imagidex.kinematics.rotations import quat_apply, quat_from_angle_axis, quat_mul, quat_normalize


def hand_only_model(mjcf: str) -> mujoco.MjModel:
    """Hand 2.1 with a free r_mount and each fingertip site as a fixed body of the same name."""
    spec = mujoco.MjSpec.from_file(mjcf)
    spec.body("r_mount").add_freejoint(name="root")
    for site in list(spec.sites):
        if site.name.endswith("_tip"):
            spec.body(site.parent.name).add_body(name=site.name, pos=site.pos)
    return spec.compile()


@dataclass
class _BodyLink:
    body_id: int  # MuJoCo body id (1..nbody-1)
    parent_index: int  # index into our body list (0..nb-1), -1 for the root
    joint_type: int  # mjJNT_FREE / mjJNT_HINGE / -1 (fixed)
    qpos_adr: int
    dof_adr: int


class HandKinematics:
    def __init__(self, model: mujoco.MjModel, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32):
        self.device = torch.device(device)
        self.dtype = dtype
        self.nbody = model.nbody - 1  # exclude world
        self.body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]

        links: list[_BodyLink] = []
        for b in range(1, model.nbody):
            parent = int(model.body_parentid[b])
            parent_index = -1 if parent == 0 else parent - 1
            assert parent < b, "MuJoCo bodies are topologically ordered"
            njnt = int(model.body_jntnum[b])
            if njnt == 0:
                links.append(_BodyLink(b, parent_index, -1, -1, -1))
                continue
            assert njnt == 1, f"body {b} has {njnt} joints; only 0/1 supported"
            j = int(model.body_jntadr[b])
            jt = int(model.jnt_type[j])
            assert jt in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_HINGE), f"joint type {jt}"
            links.append(_BodyLink(b, parent_index, jt, int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])))
        assert links[0].joint_type == mujoco.mjtJoint.mjJNT_FREE and links[0].parent_index == -1
        self.links = links

        t = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=self.device)  # noqa: E731
        self.body_pos = t(model.body_pos[1:])
        self.body_quat = t(model.body_quat[1:])
        jnt_pos = np.zeros((self.nbody, 3))
        jnt_axis = np.zeros((self.nbody, 3))
        qpos0 = np.zeros(self.nbody)
        for i, link in enumerate(links):
            if link.joint_type == mujoco.mjtJoint.mjJNT_HINGE:
                j = int(model.body_jntadr[link.body_id])
                jnt_pos[i] = model.jnt_pos[j]
                jnt_axis[i] = model.jnt_axis[j]
                qpos0[i] = model.qpos0[link.qpos_adr]
        self.jnt_pos = t(jnt_pos)
        self.jnt_axis = t(jnt_axis)
        self.qpos0 = t(qpos0)

    def body_indices(self, names) -> torch.Tensor:
        return torch.tensor([self.body_names.index(n) for n in names], device=self.device)

    def forward(self, qpos: torch.Tensor, qvel: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        """Returns 'pos' (..., nb, 3), 'quat' (..., nb, 4) and, with qvel, world 'lin_vel' and 'ang_vel' at link origins."""
        batch = qpos.shape[:-1]
        nb = self.nbody
        pos, quat, lin, ang = [None] * nb, [None] * nb, [None] * nb, [None] * nb
        compute_vel = qvel is not None

        pos[0] = qpos[..., 0:3]
        quat[0] = quat_normalize(qpos[..., 3:7])
        if compute_vel:
            lin[0] = qvel[..., 0:3]
            ang[0] = quat_apply(quat[0], qvel[..., 3:6])  # body -> world

        for i in range(1, nb):
            link = self.links[i]
            p = link.parent_index
            pq, pp = quat[p], pos[p]
            b_pos = pp + quat_apply(pq, self.body_pos[i].expand(*batch, 3))
            b_quat = quat_mul(pq, self.body_quat[i].expand(*batch, 4))
            if link.joint_type == mujoco.mjtJoint.mjJNT_HINGE:
                anchor = b_pos + quat_apply(b_quat, self.jnt_pos[i].expand(*batch, 3))
                axis_w = quat_apply(b_quat, self.jnt_axis[i].expand(*batch, 3))
                angle = qpos[..., link.qpos_adr] - self.qpos0[i]
                b_quat = quat_mul(b_quat, quat_from_angle_axis(angle, self.jnt_axis[i].expand(*batch, 3)))
                b_pos = anchor - quat_apply(b_quat, self.jnt_pos[i].expand(*batch, 3))
                if compute_vel:
                    w_joint = axis_w * qvel[..., link.dof_adr].unsqueeze(-1)
                    ang[i] = ang[p] + w_joint
                    lin[i] = lin[p] + torch.cross(ang[p], b_pos - pp, dim=-1) + torch.cross(w_joint, b_pos - anchor, dim=-1)
            elif compute_vel:
                ang[i] = ang[p]
                lin[i] = lin[p] + torch.cross(ang[p], b_pos - pp, dim=-1)
            pos[i], quat[i] = b_pos, b_quat

        out = {"pos": torch.stack(pos, dim=-2), "quat": torch.stack(quat, dim=-2)}
        if compute_vel:
            out["lin_vel"] = torch.stack(lin, dim=-2)
            out["ang_vel"] = torch.stack(ang, dim=-2)
        return out

    __call__ = forward
