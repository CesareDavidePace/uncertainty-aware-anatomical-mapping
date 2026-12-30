"""Names and left/right structure of the marker-enhancer keypoints (inputs) and landmarks (outputs).

Every left/right pair used by the augmentation is derived from these names, never from hand-written
indices. A name starting with R (L) is paired with the same name starting with L (R).
"""
import numpy as np

from lib.model.loss import AMASS_CANONICAL_ORDER

INPUT_KEYPOINTS = [
    "Neck", "RShoulder", "LShoulder", "RHip", "LHip", "midHip",
    "RKnee", "LKnee", "RAnkle", "LAnkle", "RHeel", "LHeel",
    "RSmallToe", "LSmallToe", "RBigToe", "LBigToe",
    "RElbow", "LElbow", "RWrist", "LWrist",
]
OUTPUT_LANDMARKS = list(AMASS_CANONICAL_ORDER)
MIDLINE = {"Neck", "midHip", "C7"}


def mirror_permutation(names):
    """perm such that x_mirrored[i] = reflect(x[perm[i]]): slot i receives its contralateral point."""
    if len(set(names)) != len(names):
        raise ValueError("duplicated names")
    perm = []
    for i, n in enumerate(names):
        if n in MIDLINE:
            perm.append(i)
            continue
        other = {"R": "L", "L": "R"}.get(n[0], "?") + n[1:]
        if other not in names:
            raise ValueError(f"'{n}' has no contralateral point and is not a declared midline point")
        perm.append(names.index(other))
    return np.array(perm)
