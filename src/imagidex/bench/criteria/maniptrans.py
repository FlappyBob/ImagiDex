"""ManipTrans (CVPR 2025, Sec. 4.1), on clip means: E_r < 30 deg, E_t < 3 cm, E_j < 8 cm, E_ft < 6 cm.

E_j: mean distance of the wrist and 20 finger body origins, E_ft: of the 5 fingertip sites, both from CPU forward
kinematics of simulated and reference states (eval_paper_metrics.keypoints). The paper compares human (MANO) joints with
robot joints; here both are robot keypoints, the reference being the retargeted robot clip. maniptrans_obj: object terms
only. Formulas as eval_paper_metrics.metrics.
"""

NEEDS_KEYPOINTS = True
COLUMNS = ("maniptrans",)


def judge(w):
    obj = (w.obj_r_deg < 30) & (w.obj_t_m < 0.03)
    return {"maniptrans": obj & (w.joint_cm < 8) & (w.tip_cm < 6), "maniptrans_obj": obj}
