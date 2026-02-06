"""NTU-RGBD VIBE dataset loader for Lie VAE.

This module loads skeleton data in the VIBE format used by action-to-motion.
Data is stored as .pkl files with 18 joints extracted from VIBE pose estimation.
"""

import os
from typing import Tuple, List, Optional
import random

import numpy as np
import torch
from torch.utils.data import Dataset
import joblib
import codecs as cs


# NTU action labels (13 classes)
NTU_ACTION_LABELS = [6, 7, 8, 9, 22, 23, 24, 38, 80, 93, 99, 100, 102]

# Joint extraction indices from VIBE (18 joints from 49)
KINECT_VIBE_EXTRACT_JOINTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 24, 38]

# VIBE skeleton kinematic chain
VIBE_KINEMATIC_CHAIN = [
    [0, 12, 13, 14, 15],  # Right leg
    [0, 9, 10, 11, 16],   # Left leg
    [0, 1, 8, 17],        # Spine/head
    [1, 5, 6, 7],         # Right arm
    [1, 2, 3, 4]          # Left arm
]

# VIBE raw offsets (18 joints)
VIBE_RAW_OFFSETS = np.array([
    [0, 0, 0],      # Joint 0: Root
    [0, -1, 0],     # Joint 1
    [0, -1, 0],     # Joint 2
    [-1, 0, 0],     # Joint 3
    [0, 0, -1],     # Joint 4
    [0, -1, 0],     # Joint 5
    [0, -1, 0],     # Joint 6
    [0, 0, -1],     # Joint 7
    [0, -1, 0],     # Joint 8
    [0, 1, 0],      # Joint 9
    [0, 1, 0],      # Joint 10
    [0, 1, 0],      # Joint 11
    [0, 1, 0],      # Joint 12
    [0, 1, 0],      # Joint 13
    [0, 1, 0],      # Joint 14
    [0, 1, 0],      # Joint 15
    [0, 1, 0],      # Joint 16
    [0, -1, 0]      # Joint 17
])


class MotionFolderDatasetNtuVIBE(Dataset):
    """Dataset for NTU-RGBD in VIBE format.
    
    Loads .pkl files containing VIBE pose estimates with 49 joints,
    extracts 18 joints, and applies preprocessing.
    
    Args:
        file_prefix: Directory containing .pkl files.
        candi_list_desc: Filename of list file (e.g., 'ntu_vibe_list.txt').
        labels: List of action labels to use.
        joints_num: Number of joints (18 for VIBE).
        do_offset: Whether to apply root offset normalization.
        extract_joints: Indices of joints to extract from 49.
    """
    
    def __init__(
        self,
        file_prefix: str,
        candi_list_desc: str,
        labels: List[int],
        joints_num: int = 18,
        do_offset: bool = True,
        extract_joints: Optional[List[int]] = None,
    ):
        super().__init__()
        
        self.file_prefix = file_prefix
        self.joints_num = joints_num
        self.do_offset = do_offset
        
        if extract_joints is None:
            extract_joints = KINECT_VIBE_EXTRACT_JOINTS
        self.extract_joints = extract_joints
        
        # Build label encoding dictionary
        self.labels = labels
        self.label_enc = {label: i for i, label in enumerate(labels)}
        self.label_enc_rev = {i: label for i, label in enumerate(labels)}
        
        # Load file list
        candi_list = []
        candi_list_desc_name = os.path.join(file_prefix, candi_list_desc)
        with cs.open(candi_list_desc_name, 'r', 'utf-8') as f:
            for line in f.readlines():
                candi_list.append(line.strip())
        
        # Load and preprocess all data
        self.data_list = []
        self.label_list = []
        
        for path in candi_list:
            try:
                # Load pickle file
                data_org = joblib.load(os.path.join(file_prefix, path))
                # Extract joints3d: (motion_length, 49, 3)
                data_mat = data_org[1]['joints3d']
            except Exception as e:
                print(f"Warning: Failed to load {path}: {e}")
                continue
            
            # Extract action label from filename (e.g., "A6.pkl" -> 6)
            try:
                action_id = int(path[path.index('A') + 1:path.index('.pkl')])
                if action_id not in self.label_enc:
                    continue
                en_label = self.label_enc[action_id]
            except Exception as e:
                print(f"Warning: Failed to parse action label from {path}: {e}")
                continue
            
            # Preprocess motion data
            motion_mat = self.preprocess_motion(data_mat)
            
            # Store
            self.data_list.append(motion_mat)
            self.label_list.append(en_label)
        
        print(f"Loaded {len(self.data_list)} sequences from {candi_list_desc}")
    
    def preprocess_motion(self, motion_mat: np.ndarray) -> np.ndarray:
        """Preprocess motion sequence.
        
        Pipeline:
        1. Extract 18 joints from 49
        2. Swap root joints (0 <-> 8)
        3. Apply root offset normalization
        4. Flatten to (T, 54)
        
        Args:
            motion_mat: Input motion of shape (T, 49, 3).
        
        Returns:
            Preprocessed motion of shape (T, 54).
        """
        # Extract 18 joints: (T, 49, 3) -> (T, 18, 3)
        if self.extract_joints is not None:
            motion_mat = motion_mat[:, self.extract_joints, :]
        
        # Swap root joints: joint 0 <-> joint 8
        tmp = np.array(motion_mat[:, 0, :])
        motion_mat[:, 0, :] = motion_mat[:, 8, :]
        motion_mat[:, 8, :] = tmp
        
        # Root offset: translate so first frame root is at origin
        if self.do_offset:
            offset_mat = motion_mat[0][0]  # First frame, root joint
            motion_mat = motion_mat - offset_mat
        
        # Flatten: (T, 18, 3) -> (T, 54)
        motion_mat = motion_mat.reshape((-1, self.joints_num * 3))
        
        return motion_mat
    
    def __len__(self) -> int:
        return len(self.data_list)
    
    def __getitem__(self, index: int) -> Tuple[np.ndarray, int]:
        """Get motion sequence and label.
        
        Returns:
            Tuple of (motion, label):
                - motion: Shape (motion_length, 54)
                - label: Integer action class (0-12)
        """
        motion = self.data_list[index]
        label = self.label_list[index]
        return motion, label


class MotionDataset(Dataset):
    """Wrapper dataset for fixed-length motion sequences.
    
    Handles variable-length sequences by:
    - Padding short sequences (repeat last frame)
    - Sampling random subsequences from long sequences
    
    Args:
        base_dataset: Base motion dataset (e.g., MotionFolderDatasetNtuVIBE).
        motion_length: Target motion length (e.g., 60).
    """
    
    def __init__(
        self,
        base_dataset: MotionFolderDatasetNtuVIBE,
        motion_length: int = 60,
    ):
        super().__init__()
        
        self.base_dataset = base_dataset
        self.motion_length = motion_length
    
    def __len__(self) -> int:
        return len(self.base_dataset)
    
    def __getitem__(self, index: int) -> Tuple[np.ndarray, int]:
        """Get fixed-length motion sequence.
        
        Returns:
            Tuple of (motion, label):
                - motion: Shape (motion_length, 54)
                - label: Integer action class
        """
        motion, label = self.base_dataset[index]
        motion_len = motion.shape[0]
        
        if motion_len < self.motion_length:
            # Pad by repeating last frame
            gap = self.motion_length - motion_len
            last_frame = motion[-1:, :]  # (1, 54)
            padding = np.repeat(last_frame, gap, axis=0)  # (gap, 54)
            motion = np.concatenate([motion, padding], axis=0)
        elif motion_len > self.motion_length:
            # Sample random subsequence
            start_idx = random.randint(0, motion_len - self.motion_length)
            motion = motion[start_idx:start_idx + self.motion_length, :]
        
        return motion, label


def ntu_vibe_collate_fn(batch: List[Tuple[np.ndarray, int]]) -> dict:
    """Collate function for batching motion sequences.
    
    Args:
        batch: List of (motion, label) tuples.
    
    Returns:
        Dictionary containing:
            - x: Batched motions of shape (B, T, 54)
            - y: Batched labels of shape (B,)
            - y_onehot: One-hot encoded labels of shape (B, 13)
            - idx: Batch indices of shape (B,)
    """
    motions = []
    labels = []
    
    for motion, label in batch:
        motions.append(torch.from_numpy(motion).float())
        labels.append(label)
    
    # Stack into batch
    x = torch.stack(motions, dim=0)  # (B, T, 54)
    y = torch.tensor(labels, dtype=torch.long)  # (B,)
    
    # Create one-hot encoding for action labels
    y_onehot = torch.zeros(len(labels), len(NTU_ACTION_LABELS))
    y_onehot.scatter_(1, y.unsqueeze(1), 1.0)  # (B, 13)
    
    # Create batch indices
    idx = torch.arange(len(batch))
    
    return {
        'x': x,
        'y': y,
        'y_onehot': y_onehot,
        'idx': idx,
    }
