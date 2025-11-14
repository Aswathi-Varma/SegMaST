import os
import sys
import torch
import numpy as np
from dataset_mms.dataset_utils import retrieve_data_dir_paths, Phase, Mode
import h5py
from monai.data import Dataset
from einops import rearrange
from torch.nn import functional as F

# Define the MONAI-compatible dataset class
class DatasetSeg(Dataset):
    def __init__(self, data_dir, datalist, phase=Phase.TRAIN, transforms=None, preprocess=False, view=None, fold=None):
        self.transforms = transforms
        self.preprocess = preprocess
        self.mode = Mode.LONGITUDINAL
        self.modalities = ['F2', 'T1']
        #segform change
        self.sep_times = False
        self.use_z_score = True
        self.fold = fold
        self.phase = phase

        # Retrieve data paths based on the given parameters
        self.data_dir_paths, self.fully_non_zero_pairs, self.additional_pairs = retrieve_data_dir_paths(data_dir, datalist, phase, self.preprocess, self.mode, view, self.fold)

    def __len__(self):
        return len(self.data_dir_paths)

    def _normalize_data(self, volume):
        if self.use_z_score:
            return (volume - volume.mean()) / (volume.std() + 1e-5)
        max_val, min_val = volume.max(), volume.min()
        volume = (volume - min_val) / (max_val - min_val)
        return 2 * volume - 1

    def __getitem__(self, item):
        if self.phase == 'train':
            # Training mode: Use paths
            timepoint_paths = item
        elif self.phase == 'test' or self.phase == 'val':
            # Testing mode: Use index
            idx = item
            timepoint_paths = self.data_dir_paths[idx]
        else:
            raise ValueError("Invalid phase. Phase must be 'train' 'val' or 'test'.")
        
        all_timepoints_data = []  # Store data for all timepoints
        label = None
        label_diff = None
        c = len(self.modalities)

        # Load all available timepoints
        for tp_idx, tp_path in enumerate(timepoint_paths):
            tp_modalities = []  # Store all modalities for this timepoint
            
            for mod_idx, modality in enumerate(self.modalities):
                with h5py.File(os.path.join(tp_path, f'{modality}.h5'), 'r') as f:
                    data = f['data'][0]
                    data = self._normalize_data(data)
                    tp_modalities.append(data)
                    
                    # Load label from first timepoint, first modality only
                    if tp_idx == 0 and mod_idx == 0 and label is None:
                        if 'label' in f:
                            label = f['label'][()]
                    
                    # Load label_diff from second timepoint onwards, first modality only
                    if tp_idx == 1 and mod_idx == 0 and label_diff is None:
                        if 'label_diff' in f:
                            label_diff = f['label_diff'][()]
            
            # Stack modalities for this timepoint: (C, H, W) where C = num_modalities
            tp_stacked = np.stack(tp_modalities, axis=0)
            all_timepoints_data.append(tp_stacked)
        
        # Each contains all modalities stacked
        image_1 = all_timepoints_data[0]  # (C, H, W) - first timepoint, all modalities
        image_2 = all_timepoints_data[1]  # (C, H, W) - second timepoint, all modalities
        image = torch.from_numpy(np.concatenate([image_1, image_2], axis=0)).float()
        
        sample = {
                "image": image,  # (2C, H, W) - concatenated modalities from both timepoints
                "label_1": torch.from_numpy(label).unsqueeze(0),        # (H, W)
                "label_2": torch.from_numpy(label_diff).unsqueeze(0)  # (H, W)
            }
       
        
        if self.transforms is not None:
                    sample = self.transforms(sample)

        img0 = sample["image_1"].unsqueeze(0)  # Add batch dim
        img1 = sample["image_2"].unsqueeze(0)  # Add batch dim
        x = torch.cat([img0, img1], dim=0)
        
        label = F.one_hot(sample["label"], num_classes=2).permute(2, 0, 1).contiguous().float()
        label_diff = F.one_hot(sample["label_diff"], num_classes=2).permute(2, 0, 1).contiguous().float()
        
        if self.sep_times == False:
            x = rearrange(x, 't c h w -> (t c) h w')

        return x, label, label_diff




        


