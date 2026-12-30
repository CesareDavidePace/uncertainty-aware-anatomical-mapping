"""Training augmentation for the keypoint-to-landmark networks (20 keypoints -> 43 landmarks).

Coordinates: metres, y up; keypoints centred on midHip and landmarks on the mid-ASIS (both at the
origin); subjects face +x, so the left-right axis is z.

2026-12-22: rewritten after an audit of the previous version (git 03b0059), used by the
networks of releases v1.0.0-v1.0.2 of the repository (not by those now in checkpoints/).
  Errors corrected: mirroring used the index lists of another keypoint scheme and exchanged wrong points
    (e.g. RHip with RKnee); the validity masks did not move with the exchanged points.
  Choices made to match inference: the reflected axis is z (left-right) instead of x, so that the subject
    keeps facing +x (with correct pairs, reflecting x would also give a valid pose, facing backwards);
    rotation and scale are about the root (origin) instead of the neck, so that the root stays at zero.
"""
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from lib.data.amass.names import INPUT_KEYPOINTS, OUTPUT_LANDMARKS, mirror_permutation

AXES = {"x": 0, "y": 1, "z": 2}


class PoseAugmenter:
    """Random augmentation of one clip: kp3d (F, 20, 3), al (F, 43, 3) and their validity masks (F, J)."""

    def __init__(self, config: Dict, input_names=INPUT_KEYPOINTS, output_names=OUTPUT_LANDMARKS):
        self.config = config
        self.input_names, self.output_names = list(input_names), list(output_names)
        self.kp_mirror = mirror_permutation(self.input_names)
        self.al_mirror = mirror_permutation(self.output_names)
        for name in ("occlusion", "shift"):  # were written for another keypoint scheme and never used here
            if config.get(name, {}).get("enabled", False):
                raise NotImplementedError(f"augmentation '{name}' is not available for this keypoint scheme")

    def apply_augmentations(self, kp3d, al, kp_mask=None, al_mask=None) -> Tuple:
        """Return (kp3d, al, kp_mask, al_mask), augmented consistently. Inputs are not modified."""
        is_tensor = isinstance(kp3d, torch.Tensor)
        if is_tensor:
            kp3d, al = kp3d.detach().cpu().numpy(), al.detach().cpu().numpy()
        kp3d, al = kp3d.copy(), al.copy()
        as_mask = lambda m, x: np.ones(x.shape[:2], bool) if m is None else np.array(m, dtype=bool)
        kp_mask, al_mask = as_mask(kp_mask, kp3d), as_mask(al_mask, al)
        for x, names in ((kp3d, self.input_names), (al, self.output_names)):
            if x.shape[1] != len(names):
                raise ValueError(f"expected {len(names)} points, got {x.shape[1]}")

        if self.config.get("use_augmentation", True):
            if self._should_apply("temporal"):
                idx = self._temporal_indices(len(kp3d))
                kp3d, al, kp_mask, al_mask = kp3d[idx], al[idx], kp_mask[idx], al_mask[idx]
            if self._should_apply("rotation"):
                kp3d, al = self._apply_rotation(kp3d, al)
            if self._should_apply("scale"):
                kp3d, al = self._apply_scaling(kp3d, al)
            if self._should_apply("mirror"):
                kp3d, al, kp_mask, al_mask = self.mirror(kp3d, al, kp_mask, al_mask)
            if self._should_apply("noise"):
                kp3d = self._apply_noise(kp3d)
            if self._should_apply("jitter"):
                idx = self._jitter_indices(len(kp3d))
                kp3d, al, kp_mask, al_mask = kp3d[idx], al[idx], kp_mask[idx], al_mask[idx]

        kp3d[~kp_mask], al[~al_mask] = 0.0, 0.0  # missing points stay at zero
        if is_tensor:
            return (torch.from_numpy(kp3d.copy()).float(), torch.from_numpy(al.copy()).float(),
                    torch.from_numpy(kp_mask.copy()), torch.from_numpy(al_mask.copy()))
        return kp3d, al, kp_mask, al_mask

    def _should_apply(self, aug_type: str) -> bool:
        cfg = self.config.get(aug_type, {})
        return bool(cfg.get("enabled", False)) and np.random.random() < cfg.get("probability", 0.5)

    # ------------------------------------------------------------------ geometry (about the root = origin)
    def mirror(self, kp3d, al, kp_mask, al_mask):
        """Reflect the left-right axis and exchange every right point, and its mask, with its left one."""
        axis = AXES[self.config.get("mirror", {}).get("axis", "z")]
        kp3d, al = kp3d[:, self.kp_mirror].copy(), al[:, self.al_mirror].copy()
        kp3d[..., axis] *= -1
        al[..., axis] *= -1
        return kp3d, al, kp_mask[:, self.kp_mirror], al_mask[:, self.al_mirror]

    def _apply_rotation(self, kp3d, al):
        """Rotation about the vertical (y) axis through the root."""
        m = self.config["rotation"]["max_degrees_y"]
        a = np.deg2rad(np.random.uniform(-m, m))
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        return kp3d @ R.T, al @ R.T

    def _apply_scaling(self, kp3d, al):
        s = np.random.uniform(self.config["scale"]["min_factor"], self.config["scale"]["max_factor"])
        return kp3d * s, al * s

    # ------------------------------------------------------------------ input noise (keypoints only)
    def _apply_noise(self, kp3d):
        cfg = self.config["noise"]
        magnitude = cfg.get("magnitude", 0.02)
        aniso = cfg.get("anisotropic", {})
        axis_std = np.array(aniso.get("axis_std", [1.0, 1.0, 1.0])) if aniso.get("enabled", False) else np.ones(3)
        for j in range(kp3d.shape[1]):
            if np.random.random() < cfg.get("per_joint_probability", 0.3):
                kp3d[:, j] += np.random.normal(0, magnitude, size=(len(kp3d), 3)) * axis_std

        drop = cfg.get("joint_dropout", {})  # missing keypoints: set to zero
        if drop.get("enabled", False) and drop.get("probability", 0.02) > 0:
            kp3d[np.random.random(size=kp3d.shape[:2]) < drop.get("probability", 0.02)] = 0.0

        spike = cfg.get("temporal_spike", {})  # short outliers
        if spike.get("enabled", False) and np.random.random() <= spike.get("probability", 0.05):
            for _ in range(np.random.randint(1, max(1, int(spike.get("max_spikes", 2))) + 1)):
                t0 = np.random.randint(0, len(kp3d))
                t1 = min(len(kp3d), t0 + np.random.randint(1, max(1, int(spike.get("max_duration", 1))) + 1))
                j = np.random.randint(0, kp3d.shape[1])
                kp3d[t0:t1, j] += (np.random.normal(0, spike.get("magnitude", 3 * magnitude), size=(t1 - t0, 3))
                                   * np.array(spike.get("axis_std", [1.0, 1.0, 1.0])))
        return kp3d

    # ------------------------------------------------------------------ time (frame indices, same for all arrays)
    def _temporal_indices(self, n: int) -> np.ndarray:
        cfg = self.config["temporal"]
        ops = [op for op in ("reverse", "subsample", "random_start") if cfg.get(op, True) and np.random.random() < 0.5]
        idx = np.arange(n)
        if "reverse" in ops:
            idx = idx[::-1]
        if "subsample" in ops and n > 10:  # every 2nd/3rd frame, last frame repeated to keep the length
            step = np.random.choice([1, 2, 3])
            sub = idx[::step]
            idx = np.pad(sub, (0, n - len(sub)), mode="edge")
        if "random_start" in ops:
            idx = np.roll(idx, -np.random.randint(0, n // 2))
        return idx

    def _jitter_indices(self, n: int) -> np.ndarray:
        """Drop a few random frames and repeat as many others, in time order."""
        k = self.config["jitter"].get("max_frames_to_drop", 5)
        if n <= 2 * k:
            return np.arange(n)
        k = np.random.randint(1, k + 1)
        kept = np.sort(np.random.choice(n, n - k, replace=False))
        return np.sort(np.concatenate([kept, np.random.choice(kept, k)]))
