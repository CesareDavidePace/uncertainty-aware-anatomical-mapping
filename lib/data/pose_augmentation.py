import numpy as np
import torch
from typing import Dict, Tuple, Union, List, Optional


class PoseAugmenter:
    """
    Class for applying various data augmentations to 3D human pose data.
    """
    def __init__(self, config: Dict = None):
        """
        Initialize the augmenter with configuration.
        
        Args:
            config: Dictionary containing augmentation parameters.
                   If None, uses default values.
        """
        # Default configuration
        default_config = {
            'use_augmentation': True,
            'rotation': {
                'enabled': True,
                'probability': 0.5,
                'max_degrees_y': 60,  # Y-axis rotation (around vertical)
            },
            'scale': {
                'enabled': True,
                'probability': 0.5,
                'min_factor': 0.85,
                'max_factor': 1.15
            },
            'noise': {
                'enabled': True,
                'probability': 0.3,
                'magnitude': 0.02,  # As a fraction of the pose size
                'per_joint_probability': 0.3,
                'anisotropic': {
                    'enabled': False,
                    'axis_std': [1.0, 1.0, 1.0]
                },
                'joint_dropout': {
                    'enabled': False,
                    'probability': 0.02
                },
                'temporal_spike': {
                    'enabled': False,
                    'probability': 0.05,
                    'max_spikes': 2,
                    'max_duration': 1,
                    'magnitude': 0.05,
                    'axis_std': [1.0, 1.0, 1.0]
                }
            },
            'temporal': {
                'enabled': True,
                'probability': 0.3,
                'reverse': True,  # Enable sequence reversal
                'subsample': True,  # Enable subsampling frames
                'random_start': True  # Enable random start frame
            },
            'mirror': {
                'enabled': True,
                'probability': 0.5
            },
            'jitter': {
                'enabled': True,
                'probability': 0.3,
                'max_frames_to_drop': 5
            },
            'occlusion': {
                'enabled': True,
                'probability': 0.4,
                'min_keypoints': 1,
                'max_keypoints': 5,
                'markers_group': True,  # Enable anatomically related occlusions
                'temporal_consistency': True,  # Enable temporal consistency
                'min_duration': 5,          # Minimum duration of occlusion
                'max_duration': 15,         # Maximum duration of occlusion
                'frame_occlusion_probability': 0.3  # Probability of occlusion per frame
            },
            'shift': {                     # ➊ NEW
                'enabled': True,
                'probability': 0.5,
                # Interpret each value as a *fraction of torso length* (nose-to-mid-hip).
                'max_shift_x': 0.20,       # left / right (meters if you work in meters)
                'max_shift_y': 0.10,       # up / down
                'max_shift_z': 0.20        # forward / backward
            },
            
        }
        
        # Left and Right keypoint indices for mirroring
        self.left_indices = np.array([
            1, 2, 3, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28
        ])
        self.right_indices = np.array([
            4, 5, 6, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29
        ])

        # Indices for rotation and scaling centering (Nose + Hips)
        self.center_indices = np.array([0, 22, 23])  # nose, left_hip, right_hip

        # Define noise levels for each keypoint based on anatomical stability
        self.joint_noise_factors = np.array([
            0.2,  # 0 - nose (low noise, stable reference point)
            0.3, 0.3, 0.3,  # 1-3 - left eye (inner, middle, outer)
            0.3, 0.3, 0.3,  # 4-6 - right eye (inner, middle, outer)
            0.3, 0.3,  # 7-8 - left ear, right ear
            0.4, 0.4,  # 9-10 - mouth (left, right)
            0.5, 0.5,  # 11-12 - left shoulder, right shoulder (moderate noise)
            0.7, 0.7,  # 13-14 - left elbow, right elbow (higher noise)
            0.9, 0.9,  # 15-16 - left wrist, right wrist (very high noise)
            0.9, 0.9, 0.9, 0.9,  # 17-20 - fingers (extremely high noise)
            0.8, 0.8,  # 21-22 - thumbs (high)
            0.4, 0.4,  # 23-24 - left hip, right hip (low noise, stable)
            0.7, 0.7,  # 25-26 - left knee, right knee (moderate)
            0.9, 0.9,  # 27-28 - left ankle, right ankle (very high)
            0.9, 0.9,  # 29-30 - left heel, right heel (very high)
            0.9, 0.9   # 31-32 - left foot index, right foot index (very high)
        ])

        # set joint_noise_factors all to 0.1
        self.joint_noise_factors = np.ones(33) * 0.1

        # Define noise levels for anatomical landmarks (53 values)
        self.landmark_noise_factors = np.array([
            0.2, 0.2,  # 0-1 - ASIS (low noise)
            0.8, 0.8,  # 2-3 - Radial Styloid (high noise)
            0.4,       # 4 - Suprasternale (moderate noise)
            0.5, 0.5,  # 5-6 - Radiale (moderate)
            0.9, 0.9,  # 7-8 - Sphyrion (very high)
            0.9, 0.9,  # 9-10 - Metatarsal Phal I (very high)
            0.5, 0.5,  # 11-12 - Acromion (moderate)
            0.3,       # 13 - Substernale (low noise)
            0.5, 0.5,  # 14-15 - Iliocristale (moderate)
            0.8, 0.8,  # 16-17 - Digit II (high noise)
            0.3,       # 18 - Nuchale (low noise)
            0.5, 0.5,  # 19-20 - Axilla (moderate)
            0.7, 0.7,  # 21-22 - Olecranon (higher noise)
            0.9, 0.9,  # 23-24 - Calcaneous (very high)
            0.7, 0.7,  # 25-26 - Femoral Lateral Epicondyles (moderate)
            0.7, 0.7,  # 27-28 - Femoral Medial Epicondyles (moderate)
            0.5, 0.5,  # 27-28 - Ulnar Styloid (moderate)
            0.7, 0.7,  # 29-30 - Medial Malleolus (moderate)
            0.5, 0.5,  # 31-32 - Humeral Epicondyles (moderate)
            0.9, 0.9,  # 33-34 - Lateral Malleolus (very high)
            0.5, 0.5,  # 35-36 - Trochanterion (moderate)
            0.9, 0.9,  # 37-38 - Metatarsal Phal V (very high)
            0.5, 0.5,  # 39-40 - Axilla (moderate)
            0.3,       # 41 - Cervicale (low noise)
            0.5, 0.5,  # 42-43 - Humeral Epicondyles (moderate)
            0.7, 0.7,  # 44-45 - Gonion (higher noise)
            0.5, 0.5,  # 46-47 - Clavicle (moderate)
            0.3, 0.3,  # 48-49 - PSIS (low noise)
            0.3        # 50 - 10th Rib Midspin (low noise)
        ])

        # Define anatomical groups for realistic occlusions
        self.markers_group = {
            'head': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # Face keypoints
            'left_arm': [11, 13, 15, 17, 19, 21],        # Left shoulder, elbow, wrist, fingers
            'right_arm': [12, 14, 16, 18, 20, 22],       # Right shoulder, elbow, wrist, fingers
            'left_leg': [23, 25, 27, 29, 31],            # Left hip, knee, ankle, foot
            'right_leg': [24, 26, 28, 30, 32]            # Right hip, knee, ankle, foot
        }

        # Use provided config or default
        self.config = config if config is not None else default_config
    
    def apply_augmentations(self, 
                            kp3d: Union[np.ndarray, torch.Tensor], 
                            al: Union[np.ndarray, torch.Tensor]) -> Tuple[Union[np.ndarray, torch.Tensor], 
                                                                         Union[np.ndarray, torch.Tensor]]:
        """
        Apply a series of augmentations to the keypoints and anatomical landmarks.
        
        Args:
            kp3d: Keypoints of shape (n_frames, n_joints, 3)
            al: Anatomical landmarks of shape (n_frames, n_landmarks, 3)
            
        Returns:
            Tuple of augmented (kp3d, al)
        """
        if not self.config.get('use_augmentation', True):
            return kp3d, al
        
        # Convert to numpy if tensors
        is_tensor = isinstance(kp3d, torch.Tensor)
        if is_tensor:
            kp3d = kp3d.detach().cpu().numpy()
            al = al.detach().cpu().numpy()
        
        # Apply temporal augmentations first (they change sequence structure)
        if self._should_apply('temporal'):
            kp3d, al = self._apply_temporal_augmentation(kp3d, al)
        
        # Apply spatial augmentations to both sets of points
        if self._should_apply('rotation'):
            kp3d, al = self._apply_rotation(kp3d, al)
            
        if self._should_apply('scale'):
            kp3d, al = self._apply_scaling(kp3d, al)
            
        if self._should_apply('mirror'):
            kp3d, al = self._apply_mirroring(kp3d, al)
            
        if self._should_apply('noise'):
            kp3d, al = self._apply_noise(kp3d, al)
            
        if self._should_apply('jitter'):
            kp3d, al = self._apply_jitter(kp3d, al)

        if self._should_apply('occlusion'):
            kp3d = self._apply_occlusion(kp3d)
            
        if self._should_apply('shift'):
            kp3d, al = self._apply_shift(kp3d, al)
        
        # Convert back to tensor if input was tensor
        if is_tensor:
            kp3d, al = torch.from_numpy(kp3d).float(), torch.from_numpy(al).float()
            
        return kp3d, al

    def _valid_indices(self, indices: np.ndarray, n_joints: int) -> np.ndarray:
        indices = np.asarray(indices)
        return indices[indices < n_joints]

    def _compute_center(self, kp3d: np.ndarray) -> np.ndarray:
        n_joints = kp3d.shape[1]
        center_indices = self._valid_indices(self.center_indices, n_joints)
        if center_indices.size == 0:
            return kp3d.mean(axis=1, keepdims=True)
        return np.mean(kp3d[:, center_indices, :], axis=1, keepdims=True)

    def _swap_left_right(self, data: np.ndarray, left_indices: np.ndarray, right_indices: np.ndarray) -> np.ndarray:
        n_joints = data.shape[1]
        left = self._valid_indices(left_indices, n_joints)
        right = self._valid_indices(right_indices, n_joints)
        n_pairs = min(len(left), len(right))
        if n_pairs == 0:
            return data
        left = left[:n_pairs]
        right = right[:n_pairs]
        data[:, left], data[:, right] = data[:, right], data[:, left].copy()
        return data
    
    def _should_apply(self, aug_type: str) -> bool:
        """Check if an augmentation should be applied based on probability."""
        if aug_type not in self.config:
            return False
            
        aug_config = self.config[aug_type]
        if not aug_config.get('enabled', False):
            return False
            
        probability = aug_config.get('probability', 0.5)
        return np.random.random() < probability
    
    def _apply_rotation(self, kp3d: np.ndarray, al: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply Y-axis rotation centered around Cervicale & PSIS."""
        angle = np.deg2rad(np.random.uniform(-self.config['rotation']['max_degrees_y'], self.config['rotation']['max_degrees_y']))
        rot_matrix = np.array([
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)]
        ])

        center = self._compute_center(kp3d)
        kp3d = (kp3d - center) @ rot_matrix.T + center
        al = (al - center) @ rot_matrix.T + center

        return kp3d, al
    
    def _apply_scaling(self, kp3d: np.ndarray, al: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply uniform scaling centered at nose + hips."""
        scale_factor = np.random.uniform(self.config['scale']['min_factor'], self.config['scale']['max_factor'])
        center = self._compute_center(kp3d)

        kp3d = (kp3d - center) * scale_factor + center
        al = (al - center) * scale_factor + center

        return kp3d, al
    
    def _apply_noise(self, kp3d: np.ndarray, al: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply structured noise with varying magnitude per joint."""
        noise_cfg = self.config['noise']
        noise_level = noise_cfg.get('magnitude', 0.02)
        per_joint_prob = noise_cfg.get('per_joint_probability', 0.3)

        axis_std = np.array(noise_cfg.get('anisotropic', {}).get('axis_std', [1.0, 1.0, 1.0]), dtype=np.float32)
        if noise_cfg.get('anisotropic', {}).get('enabled', False):
            axis_scale = axis_std.reshape(1, 3)
        else:
            axis_scale = np.ones((1, 3), dtype=np.float32)

        # Iterate over keypoints
        for i in range(kp3d.shape[1]):
            if np.random.random() < per_joint_prob:
                noise = np.random.normal(0, noise_level, size=(kp3d.shape[0], 3)) * axis_scale
                kp3d[:, i, :] += noise  # Ensure all (x, y, z) receive noise independently

        kp3d = self._apply_joint_dropout(kp3d)
        kp3d = self._apply_temporal_spikes(kp3d, base_noise=noise_level)

        return kp3d, al

    def _apply_joint_dropout(self, kp3d: np.ndarray) -> np.ndarray:
        """Randomly drop joints by setting them to zero (simulates missing keypoints)."""
        cfg = self.config['noise'].get('joint_dropout', {})
        if not cfg.get('enabled', False):
            return kp3d

        prob = cfg.get('probability', 0.02)
        if prob <= 0:
            return kp3d

        drop_mask = np.random.random(size=kp3d.shape[:2]) < prob  # (F, J)
        kp3d[drop_mask] = 0.0
        return kp3d

    def _apply_temporal_spikes(self, kp3d: np.ndarray, base_noise: float = 0.02) -> np.ndarray:
        """Inject sparse temporal spikes to simulate outlier measurements."""
        cfg = self.config['noise'].get('temporal_spike', {})
        if not cfg.get('enabled', False):
            return kp3d

        if np.random.random() > cfg.get('probability', 0.05):
            return kp3d

        n_frames, n_joints, _ = kp3d.shape
        max_spikes = max(1, int(cfg.get('max_spikes', 2)))
        max_duration = max(1, int(cfg.get('max_duration', 1)))
        magnitude = cfg.get('magnitude', base_noise * 3.0)
        axis_std = np.array(cfg.get('axis_std', [1.0, 1.0, 1.0]), dtype=np.float32)

        n_spikes = np.random.randint(1, max_spikes + 1)
        for _ in range(n_spikes):
            t0 = np.random.randint(0, n_frames)
            duration = np.random.randint(1, max_duration + 1)
            t1 = min(n_frames, t0 + duration)
            j = np.random.randint(0, n_joints)
            spike = np.random.normal(0, magnitude, size=(t1 - t0, 3)) * axis_std
            kp3d[t0:t1, j, :] += spike

        return kp3d
    
    def _apply_mirroring(self, kp3d: np.ndarray, al: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply mirroring by flipping X and swapping left/right indices."""
        kp3d[:, :, 0] *= -1
        al[:, :, 0] *= -1

        kp3d = self._swap_left_right(kp3d, self.left_indices, self.right_indices)
        al = self._swap_left_right(al, self.left_indices, self.right_indices)

        return kp3d, al
    
    def _apply_temporal_augmentation(self, kp3d: np.ndarray, al: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply temporal augmentations like reversing, subsampling, etc."""
        temporal_config = self.config['temporal']
        
        # List of possible temporal operations
        operations = []
        
        if temporal_config.get('reverse', True) and np.random.random() < 0.5:
            operations.append('reverse')
            
        if temporal_config.get('subsample', True) and np.random.random() < 0.5:
            operations.append('subsample')
            
        if temporal_config.get('random_start', True) and np.random.random() < 0.5:
            operations.append('random_start')
        
        # If no operations selected, return original
        if not operations:
            return kp3d, al
            
        # Apply selected operations
        for op in operations:
            if op == 'reverse':
                kp3d = kp3d[::-1].copy()
                al = al[::-1].copy()
            
            elif op == 'subsample':
                # Randomly subsample frames while keeping sequence length the same
                n_frames = kp3d.shape[0]
                if n_frames > 10:  # Only subsample if we have enough frames
                    subsample_factor = np.random.choice([1, 2, 3])
                    if subsample_factor > 1:
                        # Create subsampled sequence
                        indices = np.arange(0, n_frames, subsample_factor)
                        if len(indices) < n_frames:
                            # Repeat last frame to maintain length
                            padding = n_frames - len(indices)
                            indices = np.pad(indices, (0, padding), mode='edge')
                        else:
                            # Truncate if longer
                            indices = indices[:n_frames]
                            
                        kp3d = kp3d[indices].copy()
                        al = al[indices].copy()
            
            elif op == 'random_start':
                # Start sequence from a random point and loop back
                n_frames = kp3d.shape[0]
                start_idx = np.random.randint(0, n_frames // 2)
                
                # Reorder frames
                indices = np.concatenate([
                    np.arange(start_idx, n_frames),
                    np.arange(0, start_idx)
                ])
                
                kp3d = kp3d[indices].copy()
                al = al[indices].copy()
        
        return kp3d, al
    
    def _apply_jitter(self, kp3d: np.ndarray, al: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply frame jitter by randomly duplicating or dropping frames.
        Maintains the sequence length by compensating accordingly.
        """
        jitter_config = self.config['jitter']
        max_frames = jitter_config.get('max_frames_to_drop', 5)
        
        n_frames = kp3d.shape[0]
        if n_frames <= max_frames * 2:
            # Not enough frames to apply jitter safely
            return kp3d, al
            
        # Randomly choose frames to drop (and duplicate)
        frames_to_drop = np.random.randint(1, max_frames + 1)
        drop_indices = np.random.choice(n_frames, frames_to_drop, replace=False)
        
        # Create new arrays without the dropped frames
        keep_mask = np.ones(n_frames, dtype=bool)
        keep_mask[drop_indices] = False
        
        jittered_kp3d = kp3d[keep_mask].copy()
        jittered_al = al[keep_mask].copy()
        
        # Duplicate some frames to maintain sequence length
        n_keep = n_frames - frames_to_drop
        duplicate_indices = np.random.choice(n_keep, frames_to_drop, replace=True)
        
        # Insert duplicated frames
        for idx in duplicate_indices:
            jittered_kp3d = np.insert(jittered_kp3d, idx, jittered_kp3d[idx], axis=0)
            jittered_al = np.insert(jittered_al, idx, jittered_al[idx], axis=0)
            
        # Ensure we have the correct number of frames
        jittered_kp3d = jittered_kp3d[:n_frames]
        jittered_al = jittered_al[:n_frames]
        
        return jittered_kp3d, jittered_al

    def _apply_shift(self,
                     kp3d: np.ndarray,
                     al:   np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Translate the whole pose by a random 3-D vector.  Shift magnitude is
        expressed as a fraction of the torso length (nose ↔ mid-hip) so the
        operation is scale-aware.
        """
        cfg = self.config['shift']

        # a) compute a data-driven length to make the shift size object-relative
        center_indices = self._valid_indices(self.center_indices, kp3d.shape[1])
        if center_indices.size >= 2:
            torso = kp3d[:, center_indices, :]
            torso_len = np.linalg.norm(torso[:, 0] - torso.mean(axis=1), axis=1)
            torso_len = torso_len.mean() + 1e-8
        else:
            center = self._compute_center(kp3d).squeeze(1)
            torso_len = np.linalg.norm(kp3d - center[:, None, :], axis=2).mean() + 1e-8

        # b) sample random offsets inside [-max, +max] for each axis
        dx = np.random.uniform(-cfg['max_shift_x'], cfg['max_shift_x']) * torso_len
        dy = np.random.uniform(-cfg['max_shift_y'], cfg['max_shift_y']) * torso_len
        dz = np.random.uniform(-cfg['max_shift_z'], cfg['max_shift_z']) * torso_len
        shift_vec = np.array([[dx, dy, dz]])            # shape (1,3)

        # c) apply
        kp3d = kp3d + shift_vec
        al   = al   + shift_vec
        return kp3d, al

    def _apply_occlusion(self, kp3d: np.ndarray) -> np.ndarray:
        """
        Apply occlusion augmentation by setting random keypoints to (0,0,0).
        
        Args:
            kp3d: Keypoints of shape (n_frames, n_joints, 3)
            
        Returns:
            Augmented keypoints with some points set to (0,0,0)
        """
        occlusion_config = self.config['occlusion']
        n_frames, n_joints, _ = kp3d.shape
        
        # Make a copy to avoid modifying the original
        kp3d_occluded = kp3d.copy()
        
        # Determine number of keypoints to occlude
        n_occlude = np.random.randint(
            occlusion_config.get('min_keypoints', 1),
            occlusion_config.get('max_keypoints', 5) + 1
        )
        
        # Decide whether to use anatomical grouping
        use_groups = occlusion_config.get('markers_group', True) and np.random.random() < 0.7
        
        if use_groups:
            # Select random anatomical group
            group_keys = list(self.markers_group.keys())
            selected_group = group_keys[np.random.randint(0, len(group_keys))]
            keypoints_to_occlude = self.markers_group[selected_group]
            
            # Ensure all indices are within valid range
            keypoints_to_occlude = [idx for idx in keypoints_to_occlude if idx < n_joints]
            
            # Limit to the requested number of occluded points
            if len(keypoints_to_occlude) > n_occlude:
                keypoints_to_occlude = np.random.choice(
                    keypoints_to_occlude, n_occlude, replace=False
                ).tolist()
        else:
            # Randomly select keypoints to occlude
            keypoints_to_occlude = np.random.choice(
                range(n_joints), n_occlude, replace=False
            ).tolist()
        
        # Apply temporal consistency if enabled
        if occlusion_config.get('temporal_consistency', True):
            # Determine duration of occlusion
            min_duration = occlusion_config.get('min_duration', 5)
            max_duration = occlusion_config.get('max_duration', 15)
            duration = min(n_frames, np.random.randint(min_duration, max_duration + 1))
            
            # Randomly select start frame
            if n_frames > duration:
                start_frame = np.random.randint(0, n_frames - duration + 1)
                end_frame = start_frame + duration
            else:
                start_frame = 0
                end_frame = n_frames
            
            # Apply occlusion to the specified frames
            for i in range(start_frame, end_frame):
                kp3d_occluded[i, keypoints_to_occlude, :] = -1
        else:
            # Apply occlusion to all frames, but independently
            frame_occlusion_prob = occlusion_config.get('frame_occlusion_probability', 0.3)
            for i in range(n_frames):
                if np.random.random() < frame_occlusion_prob:
                    # For each frame, randomly select keypoints to occlude
                    if not use_groups:
                        frame_keypoints = np.random.choice(
                            range(n_joints), n_occlude, replace=False
                        ).tolist()
                    else:
                        frame_keypoints = keypoints_to_occlude
                    
                    kp3d_occluded[i, frame_keypoints, :] = -1
        
        return kp3d_occluded
