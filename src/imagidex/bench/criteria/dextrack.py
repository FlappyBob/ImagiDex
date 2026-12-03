"""DexTrack (ICLR 2025, Sec. 4.1), on clip means of the errors:
    T_err < 10 cm, R_err < 20 deg (40 deg), E_hand = 0.5 E_wrist + 0.5 E_finger < 0.8 (1.2),
    E_wrist = 0.5 angle_wrist [rad] + 0.5 |dt_wrist| [m], E_finger = mean |dtheta| [rad].
Formulas as eval_paper_metrics.metrics and DexTrack's own scoring script. Completion is not required (DexTrack's test
rollouts all run the full clip); a world without valid frames fails.
"""

NEEDS_KEYPOINTS = False
COLUMNS = ("dextrack_20", "dextrack_40")


def judge(w):
    e_wrist = 0.5 * w.wrist_r_rad + 0.5 * w.wrist_t_m
    hand = 0.5 * e_wrist + 0.5 * w.finger_rad
    return {"dextrack_hand": hand,
            "dextrack_20": (w.obj_t_m < 0.10) & (w.obj_r_deg < 20) & (hand < 0.8),
            "dextrack_40": (w.obj_t_m < 0.10) & (w.obj_r_deg < 40) & (hand < 1.2)}
