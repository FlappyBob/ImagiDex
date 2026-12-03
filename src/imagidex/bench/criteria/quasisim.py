"""QuasiSim (ECCV 2024, Sec. 4.1), on clip means: R_err, T_err, MPJPE < 10 deg-10 cm-10 cm (15-15-15).

The paper's R_err is 1 - q.q_hat; here the angle, as eval_paper_metrics.metrics. MPJPE: wrist and 20 finger body origins.
"""

NEEDS_KEYPOINTS = True
COLUMNS = ("quasisim_10", "quasisim_15")


def judge(w):
    return {"quasisim_10": (w.obj_r_deg < 10) & (w.obj_t_m < 0.10) & (w.joint_cm < 10),
            "quasisim_15": (w.obj_r_deg < 15) & (w.obj_t_m < 0.15) & (w.joint_cm < 15)}
