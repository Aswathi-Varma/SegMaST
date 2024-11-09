import os
import torch
import numpy as np
from dataset.dataset_utils import retrieve_data_dir_paths, Phase, Mode
import h5py
from monai.data import Dataset


# Define the MONAI-compatible dataset class
class DatasetSeg(Dataset):
    def __init__(self, data_dir, datalist, phase=Phase.TRAIN, transforms=None, preprocess=False, view=None):
        self.transforms = transforms
        self.preprocess = preprocess
        self.mode = Mode.LONGITUDINAL
        self.modalities = ['FLAIR', 'T2']
        self.return_mask = True
        self.use_z_score = True

        # Retrieve data paths based on the given parameters
        self.data_dir_paths = retrieve_data_dir_paths(data_dir, datalist, phase, self.preprocess, self.mode, view)

    def __len__(self):
        return len(self.data_dir_paths)

    def _normalize_data(self, volume):
        if self.use_z_score:
            return (volume - volume.mean()) / (volume.std() + 1e-5)
        max_val, min_val = volume.max(), volume.min()
        volume = (volume - min_val) / (max_val - min_val)
        return 2 * volume - 1

    def __getitem__(self, idx):
        x_1, x_2, label_1, label_2 = [], [], None, None
        x_1_path, x_2_path = self.data_dir_paths[idx]
       
        for modality in self.modalities:
            with h5py.File(os.path.join(x_1_path, f'{modality}.h5'), 'r') as f:
                x_1.append(f['data'][()])
                if label_1 is None:
                    label_1 = torch.as_tensor(f['label'][()])

            with h5py.File(os.path.join(x_2_path, f'{modality}.h5'), 'r') as f:
                x_2.append(f['data'][()])
                if label_2 is None:
                    label_2 = torch.as_tensor(f['label'][()])

        # Concatenate x_1 and x_2 along a new dimension
        x_1 = torch.as_tensor(np.stack(x_1, axis=0))
        x_2 = torch.as_tensor(np.stack(x_2, axis=0))
        x = torch.cat([x_1, x_2], dim=0)

        # Concatenate label_1 and label_2 along a new dimension
        #label = torch.cat([label_1.unsqueeze(0), label_2.unsqueeze(0)], dim=0)
        label = label_2.unsqueeze(0)

        if self.transforms is not None:
            # Apply the transforms if specified
            transformed = self.transforms({"image": x, "label": label})
            x = transformed["image"]
            label = transformed["label"]

        # Normalize the data if return_mask is enabled
        if self.return_mask:
            norm_x = self._normalize_data(x.clone())
            return norm_x.float(), label.float()
        else:
            zeros = torch.zeros_like(label_1)
            label_1_stacked = torch.stack([zeros, label_1], dim=0).unsqueeze(1)
            x = torch.cat([x, label_1_stacked], dim=1)
            norm_x = self._normalize_data(x.clone())
            return norm_x.float(), label_2.float()


