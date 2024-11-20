import os
import torch
import numpy as np
from dataset.dataset_utils import retrieve_data_dir_paths, Phase, Mode
import h5py
from monai.data import Dataset
from einops import rearrange

# Define the MONAI-compatible dataset class
class DatasetSeg(Dataset):
    def __init__(self, data_dir, datalist, phase=Phase.TRAIN, transforms=None, preprocess=False, view=None, fold=None):
        self.transforms = transforms
        self.preprocess = preprocess
        self.mode = Mode.LONGITUDINAL
        self.modalities = ['FLAIR', 'T2']
        self.sep_times = True
        self.use_z_score = True
        self.fold = fold

        # Retrieve data paths based on the given parameters
        self.data_dir_paths = retrieve_data_dir_paths(data_dir, datalist, phase, self.preprocess, self.mode, view, self.fold)

    def __len__(self):
        return len(self.data_dir_paths)

    def _normalize_data(self, volume):
        if self.use_z_score:
            return (volume - volume.mean()) / (volume.std() + 1e-5)
        max_val, min_val = volume.max(), volume.min()
        volume = (volume - min_val) / (max_val - min_val)
        return 2 * volume - 1

    def __getitem__(self, idx):
        # Paths for timepoints
        x_1_path, x_2_path = self.data_dir_paths[idx]
        
        # Load modalities for both timepoints and stack them
        x_1, x_2, label_1, label_2 = [], [], None, None
        c = 0
        for modality in self.modalities:
            c+=1
            with h5py.File(os.path.join(x_1_path, f'{modality}.h5'), 'r') as f:
                data_1 = f['data'][()]
                x_1.append(data_1)
                if label_1 is None:
                    label_1 = torch.as_tensor(f['label'][()])

            with h5py.File(os.path.join(x_2_path, f'{modality}.h5'), 'r') as f:
                data_2 = f['data'][()]
                x_2.append(data_2)
                if label_2 is None:
                    label_2 = torch.as_tensor(f['label'][()])

        # Stack and convert to tensors
        x_1 = torch.as_tensor(np.stack(x_1, axis=0))
        x_2 = torch.as_tensor(np.stack(x_2, axis=0))
        label_1 = label_1.unsqueeze(0)
        label_2 = label_2.unsqueeze(0)
                
        # Concatenate timepoints based on sep_times
        x = torch.cat([x_1, x_2], dim=0)
        label = torch.cat([label_1, label_2], dim=0)
            
        # Apply transforms if available
        if self.transforms:
                transformed = self.transforms({"image": x, "label": label})
                x, label = transformed["image"], transformed["label"]

        if self.sep_times:
            x = rearrange(x, '(n c) h w -> n c h w', c=c)
            label = rearrange(label, '(n 1) h w -> n 1 h w')

        # Normalize and return
        x = self._normalize_data(x)

        return x, label


        


