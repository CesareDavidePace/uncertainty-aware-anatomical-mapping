import os

import sys

from lib.paths import split_file as default_split_file

import yaml
import torch
import numpy as np
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Dict, Union
import h5py
from lib.data.pose_augmentation import PoseAugmenter
from lib.utils.utils_data import split_clips
from tqdm.auto import tqdm


class AMASSDataReader:
    def __init__(
        self,
        root_dir: str,
        n_frames: int = 60,
        sample_stride: int = 1,
        data_stride_train: int = 60,
        data_stride_test: int = 60,
        split_file: str = None,
        seed: int = 42,
        datasets_to_use: List[str] = None,
        label_order: str = "legacy",
    ):
        """
        Data reader for AMASS dataset supporting multiple datasets.
        
        Args:
            root_dir: Root directory containing multiple dataset folders
            n_frames: Number of frames per sequence clip
            sample_stride: Stride for sampling frames
            data_stride_train: Stride between training clips
            data_stride_test: Stride between test clips
            split_file: Path to curated subject split file
            seed: Random seed for dataset splitting
            datasets_to_use: List of dataset names to use (e.g., ['dataset0', 'dataset1'])
        """
        self.root_dir = root_dir
        self.n_frames = n_frames
        self.sample_stride = sample_stride
        self.data_stride_train = data_stride_train
        self.data_stride_test = data_stride_test
        self.split_file = split_file or default_split_file(root_dir)
        self.seed = seed
        self.datasets_to_use = datasets_to_use
        if label_order not in ("legacy", "canonical"):
            raise ValueError(f"label_order must be 'legacy' or 'canonical', got {label_order}")
        self.label_order = label_order
        
        # Load curated splits
        self._load_subject_splits()
        
        # Load data from multiple datasets
        self._load_datasets()
        
        # split data into train/val/test based on subject splits
        
        
        
    def _load_subject_splits(self):
        """Load curated subject splits from file."""
        if not os.path.exists(self.split_file):
            raise FileNotFoundError(f"Subject split file not found: {self.split_file}")
        
        split_data = np.load(self.split_file, allow_pickle=True).item()
        
        # Extract splits for each dataset
        self.subject_splits = {}
        for dataset_key in split_data.keys():
           
            dataset_splits = split_data[dataset_key]
            
            # create a dictionary for train/val/test splits
            self.subject_splits[dataset_key] = {
                'train': dataset_splits.get('training_0', []),
                'val': dataset_splits.get('validation_0', []),
                'test': dataset_splits.get('test', [])
            }
        
        # Print loaded subject splits for debugging (only from main process)
        try:
            import torch.distributed as dist
            is_main_process = not dist.is_initialized() or dist.get_rank() == 0
        except:
            is_main_process = True  # If distributed not available, assume main process
            
        if is_main_process:
            print(f"\nLoaded subject splits from {self.split_file}")

        
    def _load_datasets(self):
        """Load data from multiple dataset directories and create clips individually."""
        self.datasets = {}  # List to store clips from all datasets
        
        
        for dataset_name in self.datasets_to_use:
            
            dataset_path = os.path.join(self.root_dir, "h5_" + dataset_name + "_60_openpose")
            
            if not os.path.exists(dataset_path):
                print(f"Warning: Dataset {dataset_name} not found at {dataset_path}")
                continue
                
            # Check for expected files
            info_path = os.path.join(dataset_path, "infoData.npy")
            h5_path = os.path.join(dataset_path, "time_sequences.h5")
            
            if not os.path.exists(info_path) or not os.path.exists(h5_path):
                print(f"Warning: Required files not found in {dataset_path}")
                continue
            
            # Load info data
            raw_info = np.load(info_path, allow_pickle=True)
            
            # filter based on scale factor
            info_data = raw_info.item() if isinstance(raw_info, np.ndarray) else raw_info
            sf = info_data['scalefactors']
            # Find all positions where scalefactor == 1.0
            keep_idx = np.where(sf == 1.0)[0]
            subjects = info_data['subjects'][keep_idx]

            # Load time sequences
            with h5py.File(h5_path, 'r') as f:
                #features = f['data']['features'][:]
                #labels = f['data']['labels'][:]
                
                features = f['data']['features'][keep_idx, ...]
                labels = f['data']['labels'][keep_idx, ...]
                
                
                
            # set a flag for onlybody data
            onlybody = True if features.shape[2] == 50 else False
                
            # store dataset features and labels in self.datasets
            self.datasets[dataset_name] = {
                'features': features,
                'labels': labels,
                'subjects': subjects,
                'onlybody': onlybody
            }
            
            
            # check print loaded dataset info (only from main process in multi-GPU)
            if not hasattr(self, '_printed_datasets'):
                self._printed_datasets = set()
            
            # Only print once per dataset, and only from main process
            try:
                import torch.distributed as dist
                is_main_process = not dist.is_initialized() or dist.get_rank() == 0
            except:
                is_main_process = True  # If distributed not available, assume main process
                
            if (dataset_name not in self._printed_datasets and is_main_process):
                print(f"Loaded dataset {dataset_name}:")
                print(f"  Features shape: {features.shape}")
                print(f"  Labels shape: {labels.shape}")
                self._printed_datasets.add(dataset_name)
            
        return 
    
    def get_sliced_data(self):
        """
        Split the loaded datasets into train/val/test based on subject splits.
        
        Returns:
            Tuple of (train_data, val_data, test_data) where each is a tuple of (features, labels, subjects)
        """
        all_train_features = []
        all_train_labels = []
        all_train_subjects = []
        
        all_val_features = []
        all_val_labels = []
        all_val_subjects = []
        
        all_test_features = []
        all_test_labels = []
        all_test_subjects = []
        
        # Process each dataset
        for dataset_name, dataset_data in tqdm(self.datasets.items(), desc="Processing datasets"):
            features = dataset_data['features'] # Shape: [num_sequences, n_frames, num_joints]
            labels = dataset_data['labels']
            subjects_array = dataset_data['subjects']
            onlybody = dataset_data['onlybody']
            

            # Get subject splits for this dataset
            if dataset_name not in self.subject_splits:
                print(f"Warning: No subject splits found for {dataset_name}, skipping...")
                continue
                
            dataset_splits = self.subject_splits[dataset_name]
            train_subjects = set(dataset_splits['train'])
            val_subjects = set(dataset_splits['val'])
            test_subjects = set(dataset_splits['test'])
            
            # Create masks for each split based on subject numbers (do this before expensive operations)
            train_mask = np.isin(subjects_array, list(train_subjects))
            val_mask = np.isin(subjects_array, list(val_subjects))
            test_mask = np.isin(subjects_array, list(test_subjects))
            
            # Check if we have any data for each split before processing
            has_train = np.any(train_mask)
            has_val = np.any(val_mask)
            has_test = np.any(test_mask)
            
            if not (has_train or has_val or has_test):
                print(f"Warning: No data found for any split in {dataset_name}, skipping...")
                continue
            
            # HARDCODED: remove weights and heights from features (remove last 2 values in last dimension)
            # Use view instead of copy when possible
            features = features[:, :, :-2]  # This still creates a copy, but it's necessary
            
            # Apply root centering: subtract midHip joint from all joints
            # CORRECTED INPUT ORDER (20 keypoints):
            # 0:Neck, 1:RShoulder, 2:LShoulder, 3:RHip, 4:LHip, 5:midHip,
            # 6:RKnee, 7:LKnee, 8:RAnkle, 9:LAnkle, 10:RHeel, 11:LHeel,
            # 12:RSmallToe, 13:LSmallToe, 14:RBigToe, 15:LBigToe,
            # 16:RElbow, 17:LElbow, 18:RWrist, 19:LWrist
            # midHip is at index 5
            N, T, F = features.shape
            J_feat = F // 3
            features_reshaped = features.reshape(N, T, J_feat, 3)
            # Center relative to midHip joint (joint index 5)
            if J_feat > 5:  # Ensure we have enough joints
                features_reshaped = features_reshaped - features_reshaped[:, :, 5:6, :]
            else:
                # Fallback: use joint 0 if joint 5 doesn't exist
                features_reshaped = features_reshaped - features_reshaped[:, :, 0:1, :]
            # Reshape back to original format
            features = features_reshaped.reshape(N, T, F)
            
            # Apply root centering to labels (anatomical landmarks) - MUST be done BEFORE padding
            # This ensures both input features and output labels are in the same coordinate system
            # CORRECTED OUTPUT ORDER (35 body markers for AMASS dataset, no arms):
            # 0:RASIS, 1:LASIS, 2:RPSIS, 3:LPSIS, 4:RKnee, 5:RMKnee, 6:RAnkle, 7:RMAnkle,
            # 8:RToe, 9:R5meta, 10:RCalc, 11:LKnee, 12:LMKnee, 13:LAnkle, 14:LMAnkle,
            # 15:LToe, 16:LCalc, 17:L5meta, 18:RShoulder, 19:LShoulder, 20:C7,
            # 21:RThigh1, 22:RThigh2, 23:RThigh3, 24:LThigh1, 25:LThigh2, 26:LThigh3,
            # 27:RSh1, 28:RSh2, 29:RSh3, 30:LSh1, 31:LSh2, 32:LSh3, 33:RHJC, 34:LHJC
            # (Arms will be added as padding: 21-28 when onlybody=True)
            N_lab, T_lab, L = labels.shape
            J_lab = L // 3
            labels_reshaped = labels.reshape(N_lab, T_lab, J_lab, 3)
            
            # CORRECTED: Calculate pelvis center as midpoint between RASIS (index 0) and LASIS (index 1)
            # This approximates the midHip reference used in input features
            # Order: RASIS(0), LASIS(1), RPSIS(2), LPSIS(3), RKnee(4), RMKnee(5), ...
            if J_lab > 1:  # Ensure we have RASIS (0) and LASIS (1)
                # Calculate pelvis center as average of RASIS and LASIS
                RASIS = labels_reshaped[:, :, 0:1, :]  # Right Anterior Superior Iliac Spine
                LASIS = labels_reshaped[:, :, 1:2, :]  # Left Anterior Superior Iliac Spine
                pelvis_center = (RASIS + LASIS) / 2.0  # Midpoint approximates midHip
                labels_reshaped = labels_reshaped - pelvis_center
            else:
                # Fallback: use first joint if we don't have enough joints
                labels_reshaped = labels_reshaped - labels_reshaped[:, :, 0:1, :]
            
            # Reshape labels back to flattened format AFTER centering
            labels = labels_reshaped.reshape(N_lab, T_lab, L)
            
            # Add padding when arms are not present - optimize memory allocation
            if onlybody:  # Assuming 20 joints are expected(16 * 3)
                # Pre-allocate final arrays instead of concatenating
                feat_shape = features.shape          # (N, T, F)
                padded_features = np.full(           # fill with -1 instead of 0
                    (feat_shape[0], feat_shape[1], feat_shape[2] + 4 * 3),
                    fill_value=-1,
                    dtype=features.dtype
                )
                padded_features[:, :, :feat_shape[2]] = features
                features = padded_features           # (N, T, F + 12)

                # ---- LABELS ---- (padding only, centering already done above)
                label_shape = labels.shape           # (N, T, L)
                padded_labels = np.full(
                    (label_shape[0], label_shape[1], label_shape[2] + 8 * 3),
                    fill_value=-1,
                    dtype=labels.dtype
                )
                padded_labels[:, :, :label_shape[2]] = labels
                labels = padded_labels               # (N, T, L + 24)

                # Body-only subsets store the 35 markers in the OpenCap
                # lower-extremity order; full subsets use the 43-marker
                # order (arms at 21-28). "canonical" reorders body-only
                # labels so that every index means the same landmark in all
                # subsets (see lib/model/loss.py). "legacy" keeps the mixed
                # order used to train all models before 2026-11-27.
                if self.label_order == "canonical":
                    from lib.model.loss import AMASS_BODYONLY_TO_CANONICAL
                    n_l = labels.shape[2] // 3
                    labels = labels.reshape(labels.shape[0], labels.shape[1], n_l, 3)
                    labels = labels[:, :, AMASS_BODYONLY_TO_CANONICAL, :]
                    labels = labels.reshape(labels.shape[0], labels.shape[1], n_l * 3)
            
            # Split features and labels based on masks - only process splits that have data
            if has_train:
                train_features_dataset = features[train_mask]
                train_labels_dataset = labels[train_mask]
                train_subjects_dataset = subjects_array[train_mask]
            else:
                train_features_dataset = train_labels_dataset = train_subjects_dataset = None
            
            if has_val:
                val_features_dataset = features[val_mask]
                val_labels_dataset = labels[val_mask]
                val_subjects_dataset = subjects_array[val_mask]
            else:
                val_features_dataset = val_labels_dataset = val_subjects_dataset = None
            
            if has_test:
                test_features_dataset = features[test_mask]
                test_labels_dataset = labels[test_mask]
                test_subjects_dataset = subjects_array[test_mask]
            else:
                test_features_dataset = test_labels_dataset = test_subjects_dataset = None
            
            # Accumulate data from all datasets - only append non-None data
            if train_features_dataset is not None and len(train_features_dataset) > 0:
                all_train_features.append(train_features_dataset)
                all_train_labels.append(train_labels_dataset)
                all_train_subjects.append(train_subjects_dataset)
            
            if val_features_dataset is not None and len(val_features_dataset) > 0:
                all_val_features.append(val_features_dataset)
                all_val_labels.append(val_labels_dataset)
                all_val_subjects.append(val_subjects_dataset)
                
            if test_features_dataset is not None and len(test_features_dataset) > 0:
                all_test_features.append(test_features_dataset)
                all_test_labels.append(test_labels_dataset)
                all_test_subjects.append(test_subjects_dataset)
            
            print(f"Dataset {dataset_name} split:")
            print(f"  Train: {len(train_features_dataset) if train_features_dataset is not None else 0} sequences")
            print(f"  Val: {len(val_features_dataset) if val_features_dataset is not None else 0} sequences")
            print(f"  Test: {len(test_features_dataset) if test_features_dataset is not None else 0} sequences")
        
        # Concatenate all datasets - use more efficient concatenation
        train_data = None
        if all_train_features:
            # Pre-calculate total size to avoid multiple reallocations
            total_train_size = sum(arr.shape[0] for arr in all_train_features)
            if total_train_size > 0:
                train_features_final = np.concatenate(all_train_features, axis=0)
                train_labels_final = np.concatenate(all_train_labels, axis=0)
                train_subjects_final = np.concatenate(all_train_subjects, axis=0)
                train_data = (train_features_final, train_labels_final, train_subjects_final)
        
        val_data = None
        if all_val_features:
            total_val_size = sum(arr.shape[0] for arr in all_val_features)
            if total_val_size > 0:
                val_features_final = np.concatenate(all_val_features, axis=0)
                val_labels_final = np.concatenate(all_val_labels, axis=0)
                val_subjects_final = np.concatenate(all_val_subjects, axis=0)
                val_data = (val_features_final, val_labels_final, val_subjects_final)
        
        test_data = None
        if all_test_features:
            total_test_size = sum(arr.shape[0] for arr in all_test_features)
            if total_test_size > 0:
                test_features_final = np.concatenate(all_test_features, axis=0)
                test_labels_final = np.concatenate(all_test_labels, axis=0)
                test_subjects_final = np.concatenate(all_test_subjects, axis=0)
                test_data = (test_features_final, test_labels_final, test_subjects_final)
        
        print(f"\nFinal dataset splits:")
        print(f"Train: {len(train_features_final) if train_data else 0} sequences")
        print(f"Val: {len(val_features_final) if val_data else 0} sequences")
        print(f"Test: {len(test_features_final) if test_data else 0} sequences")
        
        
        return train_data, val_data, test_data
        

class AMASSDataModule(pl.LightningDataModule):
    def __init__(
        self,
        root_dir: str,
        batch_size: int = 8,
        num_workers: int = 4,
        n_frames: int = 60,
        sample_stride: int = 1,
        data_stride_train: int = 20,
        data_stride_test: int = 60,
        split_file: str = None,
        seed: int = 42,
        augmentation_config: Dict = None,
        datasets_to_use: List[str] = None,
        label_order: str = "legacy",
    ):
        """
        PyTorch Lightning DataModule for the AMASS dataset.
        
        Args:
            root_dir: Root directory containing multiple AMASS dataset folders
            batch_size: Batch size for DataLoaders
            num_workers: Number of workers for DataLoaders
            n_frames: Number of frames per sequence clip
            sample_stride: Stride for sampling frames
            data_stride_train: Stride between training clips
            data_stride_test: Stride between test clips
            split_file: Path to curated subject split file
            seed: Random seed for dataset splitting
            augmentation_config: Configuration for data augmentation
            datasets_to_use: List of dataset names to use
        """
        super().__init__()
        self.root_dir = root_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.n_frames = n_frames
        self.sample_stride = sample_stride
        self.data_stride_train = data_stride_train
        self.data_stride_test = data_stride_test
        self.split_file = split_file or default_split_file(root_dir)
        self.seed = seed
        self.augmentation_config = augmentation_config or {}
        self.datasets_to_use = datasets_to_use 
        self.label_order = label_order
        self.data_reader = None
        self.val_set = None
        
        # Print setup information
        # Print initialization info (only from main process)
        try:
            import torch.distributed as dist
            is_main_process = not dist.is_initialized() or dist.get_rank() == 0
        except:
            is_main_process = True  # If distributed not available, assume main process
            
        if is_main_process:
            print(f"\nAMASS DataModule initialized")
            print(f"Root directory: {root_dir}")
            print(f"Datasets to use: {self.datasets_to_use}")
            print(f"Batch size: {batch_size}")
            print(f"Frames per clip: {n_frames}")
            print(f"Sample stride: {sample_stride}")
            print(f"Data stride (train/test): {data_stride_train}/{data_stride_test}")
            
            if self.augmentation_config.get("use_augmentation", False):
                print("\033[95m" + "Data Augmentation is enabled" + "\033[0m")
            
        # The augmentation pairs left and right points by name, in the canonical order
        if self.augmentation_config.get("use_augmentation", False) and self.label_order != "canonical":
            raise ValueError("training augmentation requires label_order='canonical'")

        # Check available datasets
        self.load_dataset_to_use()
            
    def load_dataset_to_use(self):
        """
        Check in the root folders all the datasets available and print them.
        """
        
        available_datasets = [d for d in os.listdir(self.root_dir) if os.path.isdir(os.path.join(self.root_dir, d))]
        
        # for each available dataset, get like "dataset1", "dataset2", etc.
        available_datasets = [d for d in available_datasets if d.startswith("h5_") and d.endswith("_60_openpose")]
        available_datasets = [d[3:-12] for d in available_datasets]  # Remove "h5_" prefix and "_60
        
        #print(f"Available datasets in {self.root_dir}: {available_datasets}")
            
        # Ensure datasets_to_use only contains valid dataset names
        self.datasets_to_use = available_datasets if self.datasets_to_use is None else [
            d for d in self.datasets_to_use if d in available_datasets
        ]
        
        # Print filtered datasets (only from main process)
        try:
            import torch.distributed as dist
            is_main_process = not dist.is_initialized() or dist.get_rank() == 0
        except:
            is_main_process = True  # If distributed not available, assume main process
            
        if is_main_process:
            print(f"Filtered datasets to use: {self.datasets_to_use}")
        
    def amass_collate_fn(self, batch: List[Tuple[torch.Tensor, torch.Tensor, str, torch.Tensor, torch.Tensor, torch.Tensor]]) -> Dict[str, Union[torch.Tensor, List[str]]]:
        """
        Custom collate function for AMASS data.
        """
        openpose_batch = torch.stack([item[0] for item in batch])  # OpenPose keypoints
        anatomical_batch = torch.stack([item[1] for item in batch])  # Anatomical markers
        subjects_batch = [item[2] for item in batch]  # Subject names
        anthropometrics_batch = torch.stack([item[3] for item in batch])  # Height and weight
        kp3d_mask_batch = torch.stack([item[4] for item in batch])  # Keypoints mask
        al_mask_batch = torch.stack([item[5] for item in batch])  # Landmark mask
        
        return {
            "kp3d": openpose_batch,
            "al": anatomical_batch,
            "subject": subjects_batch,
            "action": None,  # Actions not provided in AMASS
            "fps": 60,  # AMASS typically uses 60 FPS
            "anthropometrics": anthropometrics_batch,
            "kp3d_mask": kp3d_mask_batch,
            "al_mask": al_mask_batch
        }
        
    def setup(self, stage=None):
        """Prepare dataset splits."""
        if self.data_reader is None:
            # Initialize data reader
            self.data_reader = AMASSDataReader(
                root_dir=self.root_dir,
                n_frames=self.n_frames,
                sample_stride=self.sample_stride,
                data_stride_train=self.data_stride_train,
                data_stride_test=self.data_stride_test,
                split_file=self.split_file,
                seed=self.seed,
                datasets_to_use=self.datasets_to_use,
                label_order=self.label_order,
            )
            
            # Get data splits
            train_data, val_data, test_data = self.data_reader.get_sliced_data()
            
            # Create subject info dictionary (placeholder - adapt as needed)
            subject_info_dict = {}
            
            # Create datasets
            train_features, train_labels, train_subjects = train_data
            self.train_dataset = AMASSClipDataset(
                train_features, train_labels, train_subjects,
                augmentation_config=self.augmentation_config,
                subject_info_dict=subject_info_dict,
                is_train=True,
                n_frames=self.n_frames,
            )
            
            # Create validation dataset if validation data exists
            if val_data is not None:
                val_features, val_labels, val_subjects = val_data
                self.val_dataset = AMASSClipDataset(
                    val_features, val_labels, val_subjects,
                    augmentation_config=self.augmentation_config,
                    subject_info_dict=subject_info_dict,
                    is_train=False,
                    n_frames=self.n_frames,
                )
                self.val_set = True
                print(f"Val dataset: {len(self.val_dataset)} clips")
            else:
                self.val_set = False
                print("No validation set available")
            
            # Create test dataset
            test_features, test_labels, test_subjects = test_data
            self.test_dataset = AMASSClipDataset(
                test_features, test_labels, test_subjects,
                augmentation_config=self.augmentation_config,
                subject_info_dict=subject_info_dict,
                is_train=False,
                n_frames=self.n_frames,
            )
            
            print(f"Train dataset: {len(self.train_dataset)} clips")
            if self.val_set:
                print(f"Validation dataset: {len(self.val_dataset)} clips")
            print(f"Test dataset: {len(self.test_dataset)} clips")
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset, 
            batch_size=self.batch_size, 
            num_workers=self.num_workers, 
            shuffle=True, 
            collate_fn=self.amass_collate_fn
        )
    
    def val_dataloader(self):
        if self.val_set:
            return DataLoader(
                self.val_dataset, 
                batch_size=self.batch_size, 
                num_workers=self.num_workers, 
                shuffle=False, 
                collate_fn=self.amass_collate_fn
            )
        
        print("\033[93mWarning: No validation set available. Using test set as validation.\033[0m")
        return self.test_dataloader()
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset, 
            batch_size=self.batch_size, 
            num_workers=self.num_workers, 
            shuffle=False, 
            collate_fn=self.amass_collate_fn
        )


class AMASSClipDataset(Dataset):
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        subjects: np.ndarray,
        augmentation_config: Dict = None,
        subject_info_dict: Dict = None,
        is_train: bool = True,
        n_frames: int = 60,
    ):
        """
        Dataset class for AMASS clips.
        
        Args:
            features: OpenPose keypoints [num_sequences, n_frames, num_joints, 3]
            labels: Anatomical markers [num_sequences, n_frames, num_markers, 3]
            subjects: Subject IDs for each sequence [num_sequences]
            augmentation_config: Configuration for data augmentation
            subject_info_dict: Dictionary containing subject information (height, weight, etc.)
            is_train: Whether this is training data (for augmentation)
            n_frames: Number of frames per clip
        """
        self.features = features
        self.labels = labels
        self.subjects = subjects
        self.augmentation_config = augmentation_config or {}
        self.subject_info_dict = subject_info_dict or {}
        self.is_train = is_train
        self.n_frames = n_frames

        
        # Initialize augmenter if needed
        self.augmenter = None
        if self.augmentation_config.get("use_augmentation", False) and self.is_train:
            self.augmenter = PoseAugmenter(self.augmentation_config)
        
        print(f"AMassClipDataset initialized with {len(self.features)} sequences")
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        """
        Get a single data sample.
        
        Returns:
            Tuple of (openpose_keypoints, anatomical_markers, subject_id, anthropometrics)
        """
        # Get the sequence data
        openpose_seq = self.features[idx]  # Shape: [n_frames, num_joints_flattened]
        anatomical_seq = self.labels[idx]  # Shape: [n_frames, num_markers_flattened]
        subject_id = self.subjects[idx]
        
        # Reshape from [n_frames, num_joints_flattened] to [n_frames, num_joints, 3]
        # Assuming the last dimension contains flattened (x, y, z) coordinates
        n_frames = openpose_seq.shape[0]
        
        # For OpenPose features: reshape to [n_frames, num_joints, 3]
        num_joints = openpose_seq.shape[1] // 3
        openpose_seq_reshaped = openpose_seq.reshape(n_frames, num_joints, 3)
        
        # For anatomical labels: reshape to [n_frames, num_markers, 3]
        num_markers = anatomical_seq.shape[1] // 3
        anatomical_seq_reshaped = anatomical_seq.reshape(n_frames, num_markers, 3)
        
        # Convert to tensors
        openpose_tensor = torch.FloatTensor(openpose_seq_reshaped)
        anatomical_tensor = torch.FloatTensor(anatomical_seq_reshaped)

        # Build explicit masks from padding sentinel (-1) before any augmentation.
        kp3d_mask = (openpose_tensor != -1.0).all(dim=-1)
        al_mask = (anatomical_tensor != -1.0).all(dim=-1)

        # Replace padded values with zeros for clean inputs/targets.
        openpose_tensor = openpose_tensor.clone()
        anatomical_tensor = anatomical_tensor.clone()
        openpose_tensor[~kp3d_mask] = 0.0
        anatomical_tensor[~al_mask] = 0.0
        
        # Get anthropometric data (height, weight) - placeholder values if not available
        subject_key = str(subject_id)
        if subject_key in self.subject_info_dict:
            height = self.subject_info_dict[subject_key].get('height', 1.70)  # Default height in meters
            weight = self.subject_info_dict[subject_key].get('weight', 70.0)  # Default weight in kg
        else:
            height = 1.70
            weight = 70.0
        
        # Create anthropometrics tensor [height, weight] repeated for each frame
        anthropometrics = torch.FloatTensor([height, weight]).unsqueeze(0).repeat(self.n_frames, 1)
        
        # Apply augmentation if enabled and this is training data
        if self.augmenter is not None and self.is_train:
            # masks are augmented together with the points (mirroring moves both)
            openpose_tensor, anatomical_tensor, kp3d_mask, al_mask = self.augmenter.apply_augmentations(
                openpose_tensor, anatomical_tensor, kp3d_mask, al_mask
            )
        
        return openpose_tensor, anatomical_tensor, subject_key, anthropometrics, kp3d_mask, al_mask


if __name__ == "__main__":
    # Example usage
    from lib.paths import ENHANCER_DATA_DIR as ROOT_DIR  # folder containing h5_dataset*_60_openpose
    
    # Create DataModule with AMASS parameters
    data_module = AMASSDataModule(
        root_dir=ROOT_DIR,
        batch_size=16,
        num_workers=4,
        n_frames=60,  # AMASS typical frame count (2 seconds at 30 FPS)
        sample_stride=1,
        data_stride_train=20,
        data_stride_test=60,
        seed=42,
        #datasets_to_use=['dataset0', 'dataset1', 'dataset5']  # Specify which datasets to load
        datasets_to_use=None
    )
    
    # Setup dataset
    data_module.setup()
    
    # Load a batch from train dataloader
    train_loader = data_module.train_dataloader()
    test_loader = data_module.test_dataloader()
    
    #Check the first batch
    for batch in train_loader:
        print(f"OpenPose Batch Shape: {batch['openpose'].shape}")  # Expected: (batch_size, n_frames, 20, 3)
        print(f"Anatomical Batch Shape: {batch['anatomical'].shape}")  # Expected: (batch_size, n_frames, 43, 3)
        print(f"Anthropometrics Batch Shape: {batch['anthropometrics'].shape}")  # Expected: (batch_size, n_frames, 2)
        print(f"Number of subjects in batch: {len(batch['subjects'])}")
        break
