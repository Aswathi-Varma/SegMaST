from math import sqrt
import os
import sys
from einops import rearrange
import torch
from torch.utils.data import Dataset
import numpy as np
from dataset_ucsf.dataset_utils import retrieve_data_dir_paths, Modalities, Phase, Views, Mode
import torchio as tio
import torch.nn.functional as F
import h5py
from tqdm import tqdm


class DatasetSeg(Dataset):

    def __init__(self, data_dir, datalist, phase=Phase.TRAIN, transforms=None, preprocess=True,
                 view: Views = None):

        # Hardcoded values
        self.mode = Mode.LONGITUDINAL
        self.modalities = ['flair', 't1', 't2', 't1ce']
        self.return_mask = True
        self.phase = phase
        self.sep_times = True
        self.use_z_score = True
        self.transforms = transforms
        
        # Retrieve data paths
        self.data_dir_paths, self.fully_non_zero_pairs, self.additional_pairs = retrieve_data_dir_paths(
            data_dir=data_dir,
            datalist=datalist,
            phase=phase,
            preprocess=preprocess,
            mode=self.mode,
            view=view
        )
        
        # Only filter invalid samples for training and validation
        if self.phase != 'test':
            self._filter_invalid_samples()
            
            if len(self.data_dir_paths) == 0:
                raise ValueError("No valid samples found after filtering!")

    def _is_valid_data(self, data, eps=1e-8):
        """Check if data is valid for normalization"""
        # Check for NaN or Inf
        if np.isnan(data).any() or np.isinf(data).any():
            return False
        
        # Check for zero variance (constant slices)
        if self.use_z_score:
            std_val = np.std(data)
            if std_val < eps:
                return False
        else:
            min_val, max_val = np.min(data), np.max(data)
            if abs(max_val - min_val) < eps:
                return False
        
        return True

    def _validate_sample(self, timepoint_paths):
        """Validate all timepoints and modalities for a sample"""
        try:
            for tp_path in timepoint_paths:
                for modality in self.modalities:
                    file_path = os.path.join(tp_path, f'{modality}.h5')
                    
                    # Check file exists
                    if not os.path.exists(file_path):
                        return False, f"Missing file: {file_path}"
                    
                    # Check data validity
                    try:
                        with h5py.File(file_path, 'r') as f:
                            if 'data' not in f:
                                return False, f"No 'data' key in {file_path}"
                            
                            data = f['data'][()]
                            
                            if not self._is_valid_data(data):
                                return False, f"Invalid data (constant/NaN/Inf) in {file_path}"
                    
                    except Exception as e:
                        return False, f"Error reading {file_path}: {str(e)}"
            
            return True, None
        
        except Exception as e:
            return False, f"Validation error: {str(e)}"

    def _filter_invalid_samples(self):
        """Filter invalid samples from all three lists"""
        valid_indices = []
        invalid_paths_set = set()
        invalid_paths = []
        
        # Validate all samples with progress bar
        for idx, timepoint_paths in enumerate(tqdm(self.data_dir_paths, desc="Validating samples")):
            is_valid, error_msg = self._validate_sample(timepoint_paths)
            
            if is_valid:
                valid_indices.append(idx)
            else:
                invalid_paths.append((idx, timepoint_paths, error_msg))
                for path in timepoint_paths:
                    invalid_paths_set.add(path)
        
        # Log invalid samples to text file
        if invalid_paths:
            invalid_file_paths = []
            for idx, paths, error in invalid_paths:
                for path in paths:
                    invalid_file_paths.append(path)
            
            with open('invalid_samples.txt', 'w') as f:
                f.write(str(invalid_file_paths))
        
        # Filter data_dir_paths using valid indices
        self.data_dir_paths = [self.data_dir_paths[i] for i in valid_indices]
        
        # Filter tuples: keep only if BOTH paths in the tuple are valid
        self.fully_non_zero_pairs = [
            pair_tuple for pair_tuple in self.fully_non_zero_pairs 
            if not any(path in invalid_paths_set for path in pair_tuple)
        ]
        
        self.additional_pairs = [
            pair_tuple for pair_tuple in self.additional_pairs 
            if not any(path in invalid_paths_set for path in pair_tuple)
        ]

    def __len__(self):
        return len(self.data_dir_paths)
    
    def _normalize_data(self, volume, eps=1e-8):
        """Safe normalization with epsilon to prevent division by zero"""
        if self.use_z_score:
            mean_val = volume.mean()
            std_val = volume.std()
            return (volume - mean_val) / (std_val + eps)
        
        max_val, min_val = volume.max(), volume.min()
        volume = (volume - min_val) / (max_val - min_val + eps)
        return 2 * volume - 1

    def _min_max_normalize_data(self, volume, eps=1e-8):
        """Safe min-max normalization"""
        max_val, min_val = volume.max(), volume.min()
        volume = (volume - min_val) / (max_val - min_val + eps)
        return volume

    def _apply_transforms(self, img, label):
        """Helper function to apply transformations."""
        if self.transforms is not None:
            img_tio = tio.ScalarImage(tensor=img)
            lbl_tio = tio.LabelMap(tensor=label)
            
            subject = tio.Subject(
                image=img_tio,
                label=lbl_tio
            )
            
            subject = self.transforms(subject)
            
            img = subject.image.tensor
            label = subject.label.tensor
        
        return img, label

    def __getitem__(self, item):
        if self.phase == 'train':
            timepoint_paths = item
        elif self.phase == 'test' or self.phase == 'val':
            idx = item
            timepoint_paths = self.data_dir_paths[idx]
        else:
            raise ValueError("Invalid phase. Phase must be 'train' 'val' or 'test'.")
        
        all_timepoints_data = []
        label = None
        label_diff = None
        c = len(self.modalities)

        # Load all available timepoints
        for tp_idx, tp_path in enumerate(timepoint_paths):
            tp_modalities = []
            
            for mod_idx, modality in enumerate(self.modalities):
                file_path = os.path.join(tp_path, f'{modality}.h5')
                
                with h5py.File(file_path, 'r') as f:
                    data = f['data'][()]
                    
                    # Normalize
                    data = self._normalize_data(data)
                    tp_modalities.append(data)
                    
                    # Load labels
                    if tp_idx == 0 and mod_idx == 0 and label is None:
                        if 'label' in f:
                            label = f['label'][()]
                        else:
                            label = np.zeros(data.shape)
                    
                    if tp_idx == 1 and mod_idx == 0 and label_diff is None:
                        if 'label_diff' in f:
                            label_diff = f['label_diff'][()]
                        else:
                            label_diff = np.zeros(data.shape)
            
            tp_stacked = np.stack(tp_modalities, axis=0)
            all_timepoints_data.append(tp_stacked)
        
        # Concatenate timepoints
        image_1 = all_timepoints_data[0]
        image_2 = all_timepoints_data[1]
        image = torch.from_numpy(np.concatenate([image_1, image_2], axis=0)).float()
        
        sample = {
            "image": image,
            "label_1": torch.from_numpy(label).unsqueeze(0),
            "label_2": torch.from_numpy(label_diff).unsqueeze(0)
        }
    
        if self.transforms is not None:
            sample = self.transforms(sample)

        img0 = sample["image_1"].unsqueeze(0)
        img1 = sample["image_2"].unsqueeze(0)
        x = torch.cat([img0, img1], dim=0)
        
        label = F.one_hot(sample["label"], num_classes=2).permute(2, 0, 1).contiguous().float()
        label_diff = F.one_hot(sample["label_diff"], num_classes=2).permute(2, 0, 1).contiguous().float()
        
        if not self.sep_times:
            x = rearrange(x, 't c h w -> (t c) h w')
            
        return x, label, label_diff
