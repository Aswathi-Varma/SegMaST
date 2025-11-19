import os
import torch
import numpy as np
from monai.data import Dataset
from dataset_mms.dataset_utils_3D import retrieve_data_dir_paths_3D, Mode, Phase
import torch.nn.functional as F
import sys
# Define the MONAI-compatible dataset class
class DatasetSeg(Dataset):
    def __init__(self, data_dir, datalist, phase=Phase.TRAIN, transforms=None, preprocess=False, dim=3, view=None, fold=None):
        self.transforms = transforms
        self.preprocess = preprocess
        self.mode = Mode.LONGITUDINAL
        self.modalities = ['FLAIR', 'T2']
        self.return_mask = True
        self.use_z_score = True
        self.dim = dim
        self.phase = phase

        self.data_dir_paths, self.zero_paths, self.nonzero_paths = retrieve_data_dir_paths_3D(
            data_dir, datalist, phase, self.preprocess, self.mode, view, fold
        )
    def __len__(self):
        return len(self.data_dir_paths)

    def _normalize_data(self, volume):
        if self.use_z_score:
            return (volume - volume.mean()) / (volume.std() + 1e-5)
        max_val, min_val = volume.max(), volume.min()
        volume = (volume - min_val) / (max_val - min_val)
        return 2 * volume - 1

    def __getitem__(self, idx):
        """
        Train/Val: Returns single image + single label (from tp1 OR tp2)
        Test: Returns dual images + three labels (label_1, label_2, label_diff)
        """
        
        # ========== TRAIN/VAL MODE: Single Image ==========
        if self.phase in ['train', 'val']:
            # Load single timepoint data
            # Your training script should set which timepoint folder to use
            img_path = os.path.join(self.data_dir_paths[idx][1], 'img.npy')
            lbl_path = os.path.join(self.data_dir_paths[idx][1], 'label.npy')
            
            # Load and normalize
            x = np.load(img_path)  # (C, H, W, D) where C = num_modalities
            x = self._normalize_data(x)
            label = np.load(lbl_path)  # (H, W, D)
            
            # convert to tensors
            x = torch.as_tensor(x, dtype=torch.float32)
            label = torch.as_tensor(label, dtype=torch.int64).unsqueeze(0)  # (1, H, W, D)
            
            # Create sample dict for transforms
            sample = {
                "image": x,
                "label": label
            }
            
            # Apply transforms (augmentation + crop for train, nothing for val)
            if self.transforms is not None:
                sample = self.transforms(sample)
            
            # Extract after transforms
            x = sample["image"]        # (C, H, W, D) - tensor after transforms
            label = sample["label"]    # (H, W, D) - tensor
            
            # Convert label to one-hot: (H, W, D) -> (num_classes, H, W, D)
            label = F.one_hot(label.long(), num_classes=2).permute(3, 0, 1, 2).contiguous().float()
            
            return x, label
        
        
        # ========== TEST MODE: Dual Images + Three Labels ==========
        elif self.phase == 'test':
            # Data structure: self.data_dir_paths[idx] should point to patient folder
            # containing: img_tp1.npy, img_tp2.npy, label_1.npy, label_2.npy, label_diff.npy
            
            patient_dir = self.data_dir_paths[idx]
            img_path_1 = os.path.join(self.data_dir_paths[idx][0], 'img.npy')
            lbl_path_1 = os.path.join(self.data_dir_paths[idx][0], 'label.npy')
            img_path_2 = os.path.join(self.data_dir_paths[idx][1], 'img.npy')
            lbl_path_2 = os.path.join(self.data_dir_paths[idx][1], 'label.npy')
            lbl_path_diff = os.path.join(self.data_dir_paths[idx][1], 'label_diff.npy')
            
            # Load both timepoints
            img_tp1 = np.load(img_path_1)  # (C, H, W, D)
            img_tp2 = np.load(img_path_2)  # (C, H, W, D)
            
            # Normalize
            img_tp1 = self._normalize_data(img_tp1)
            img_tp2 = self._normalize_data(img_tp2)
            
            # Concatenate images along channel dimension: (2C, H, W, D)
            x = np.concatenate([img_tp1, img_tp2], axis=0)
            
            # Load three labels
            label_1 = np.load(lbl_path_1)      # (H, W, D)
            label_2 = np.load(lbl_path_2)      # (H, W, D)
            label_diff = np.load(lbl_path_diff) # (H, W, D)
            
            # Convert to tensors
            x = torch.as_tensor(x, dtype=torch.float32)
            label_1 = torch.as_tensor(label_1, dtype=torch.int64).unsqueeze(0)      # (1, H, W, D)
            label_2 = torch.as_tensor(label_2, dtype=torch.int64).unsqueeze(0)      # (1, H, W, D)
            label_diff = torch.as_tensor(label_diff, dtype=torch.int64).unsqueeze(0) # (1, H,
            
            # Create sample dict for transforms
            sample = {
                "image": x,
                "label_1": label_1,
                "label_2": label_2,
                "label_diff": label_diff
            }
            
            # Apply transforms (test transforms will split image into image_1, image_2)
            if self.transforms is not None:
                sample = self.transforms(sample)
            
            # After transforms, should have image_1, image_2, and three labels
            img_tp1 = sample["image_1"]      # (C, H, W, D) tensor
            img_tp2 = sample["image_2"]      # (C, H, W, D) tensor
            label_1 = sample["label_1"]      # (H, W, D) tensor
            label_2 = sample["label_2"]      # (H, W, D) tensor
            label_diff = sample["label_diff"] # (H, W, D) tensor
            
            # Concatenate images for model input: (2C, H, W, D)
            x = torch.cat([img_tp1, img_tp2], dim=0)
            
            # Convert labels to one-hot: (H, W, D) -> (num_classes, H, W, D)
            label_1 = F.one_hot(label_1.long(), num_classes=2).permute(3, 0, 1, 2).contiguous().float()
            label_2 = F.one_hot(label_2.long(), num_classes=2).permute(3, 0, 1, 2).contiguous().float()
            label_diff = F.one_hot(label_diff.long(), num_classes=2).permute(3, 0, 1, 2).contiguous().float()
            
            return x, label_1, label_2, label_diff
        
        else:
            raise ValueError(f"Invalid mode: {self.mode}. Expected 'train', 'val', or 'test'")

