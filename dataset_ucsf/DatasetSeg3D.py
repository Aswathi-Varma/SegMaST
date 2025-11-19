import os
import torch
import numpy as np
from dataset_ucsf.dataset_utils import retrieve_data_dir_paths, Phase, Mode
import h5py
from monai.data import Dataset
from einops import rearrange

# Define the MONAI-compatible dataset class
class DatasetSeg(Dataset):
    def __init__(self, data_dir, datalist, phase=Phase.TRAIN, transforms=None, preprocess=False, view=None, fold=None):
        self.transforms = transforms
        self.preprocess = preprocess
        self.mode = Mode.LONGITUDINAL
        self.modalities = ['F2', 'T1']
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
        if self.phase == 'train' or self.phase == 'val':
            # Training mode: Use paths
            timepoint_paths = item
        elif self.phase == 'test':
            # Testing mode: Use index
            idx = item
            timepoint_paths = self.data_dir_paths[idx]
        else:
            raise ValueError("Invalid phase. Phase must be 'train' 'val' or 'test'.")
        
        x_list, diff_list = [], []
        label = None
        c = len(self.modalities)

        # Load all available timepoints
        for tp_idx, tp_path in enumerate(timepoint_paths):
            tp_data = []  # Temporary storage for modalities of a single timepoint
            label_diff = None

            for modality in self.modalities:
                with h5py.File(os.path.join(tp_path, f'{modality}.h5'), 'r') as f:
                    data = f['data'][()]
                    tp_data.append(data)

                    # Load label_diff exepct for the first timepoint
                    if tp_idx > 0 and label_diff is None:
                        label_diff = torch.as_tensor(f['label_diff'][()], dtype=torch.int64)

                    # Load label for the first timepoint only
                    if label is None:
                        label = torch.as_tensor(f['label'][()], dtype=torch.int64)

            # Stack modalities for the current timepoint
            tp_data = torch.as_tensor(np.stack(tp_data, axis=0))
            x_list.append(tp_data)
            diff_list.append(label_diff) if tp_idx > 0 else None

        # Concatenate data and label differences across timepoints
        x = torch.cat(x_list, dim=0).squeeze()  # Shape: [n * c, h, w]
        diff_mask = torch.cat(diff_list, dim=0)  # Shape: [n-1, h, w]

        # One-hot encode the label
        label = torch.nn.functional.one_hot(label, num_classes=2).permute(2, 0, 1)
        diff_mask = torch.nn.functional.one_hot(diff_mask, num_classes=2).permute(2, 0, 1)

        # Apply optional transformations
        if self.transforms is not None:
            transformed = self.transforms({"image": x, "label_1": label, "label_2": diff_mask})
            x, label, diff_mask = transformed["image"], transformed["label_1"], transformed["label_2"]

        # Separate timepoints and modalities if `sep_times` is True
        if self.sep_times:
            x = rearrange(x, '(n c) h w -> n c h w', c=c)
            #diff_mask = rearrange(diff_mask, '(n c) h w -> n c h w', c=1)
        diff_mask = diff_mask.unsqueeze(0)
        label = label.unsqueeze(0)

        # Normalize data
        x = self._normalize_data(x)

        return x, label, diff_mask



        


