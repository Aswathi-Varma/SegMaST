import os
import torch
import numpy as np
from dataset.dataset_utils import retrieve_data_dir_paths, Phase, Mode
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
        self.modalities = ['flair']
        self.sep_times = True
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

    def __getitem__(self, idx):

        x, labels = [], []
        
        # Load 2D images
        tp_paths = self.data_dir_paths[idx]

        # TP0
        with h5py.File(os.path.join(tp_paths[0], f'flair.h5'), 'r') as f:
            img0 = torch.as_tensor(f['data'][()])
        img0 = self._normalize_data(img0)

        # TP1
        with h5py.File(os.path.join(tp_paths[1], f'flair.h5'), 'r') as f:
            img1 = torch.as_tensor(f['data'][()])
            label = torch.as_tensor(f['label_diff'][()])
        img1 = self._normalize_data(img1)
        
        sample = {
            "image_1": img0,
            "image_2": img1,
            "label": label
        }
        
        if self.transforms is not None:
            sample = self.transforms(sample)

        img0 = sample["image_1"]
        img1 = sample["image_2"]
        x = torch.cat([img0, img1], dim=0)

        label = F.one_hot(sample["label"], num_classes=2).permute(2, 0, 1).contiguous().float()

        return x, label