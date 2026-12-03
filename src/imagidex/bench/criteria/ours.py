"""Ours: the clip plays to its end and no frame has wrist or object more than 5 cm or the object more than 0.8 rad off.

Same as eval_paper_metrics.metrics "ours". With the simulator's own too_far flags it should equal curve_eval's success
column world by world: both rollouts are identical up to the first violation and both fail from there (a violation on the
clip's last step counts in neither), so a gap means GPU nondeterminism or a bug.
"""

NEEDS_KEYPOINTS = False
COLUMNS = ("ours",)


def judge(w):
    return {"ours": w.completed & (w.violations == 0)}
