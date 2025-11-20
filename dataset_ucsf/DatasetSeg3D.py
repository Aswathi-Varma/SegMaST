import os
import torch
import numpy as np
from dataset_ucsf.dataset_utils import retrieve_data_dir_paths, Phase, Mode
import h5py
from monai.data import Dataset
from einops import rearrange
import torch.nn.functional as F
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

    def __getitem__(self, idx):
            x, labels = [], []
            
            if self.mode == Mode.STATIC:
                    # Load static 3D image and label
                    img_path = os.path.join(self.data_dir_paths[idx], 'img.npy')
                    lbl_path = os.path.join(self.data_dir_paths[idx], 'label.npy')
                    lbl_diff_path = os.path.join(self.data_dir_paths[idx], 'label_diff.npy')
                    x = torch.as_tensor(np.load(img_path))
                    label = torch.as_tensor(np.load(lbl_path), dtype=torch.int64)
                    label_diff = torch.as_tensor(np.load(lbl_diff_path), dtype=torch.int64)

            elif self.mode == Mode.LONGITUDINAL:
                    # Load longitudinal 3D images and labels across timepoints
                    for tp_idx, tp_path in enumerate(self.data_dir_paths[idx]):
                        img = torch.as_tensor(np.load(os.path.join(tp_path, 'img.npy')))
                        img = self._normalize_data(img)
                        
                        if tp_idx == 0:  # First timepoint
                            lbl = torch.as_tensor(np.load(os.path.join(tp_path, 'label.npy')), dtype=torch.int64)
                        if tp_idx == 1:  # Second timepoint
                            lbl_diff = torch.as_tensor(np.load(os.path.join(tp_path, 'label_diff.npy')), dtype=torch.int64)
                        
                        x.append(img)

                    # Concatenate x and labels along 1st dimension
                    x = torch.cat(x, dim=0).to(torch.float32)
            else:
                    raise ValueError("Invalid mode")

            sample = {"image": x, "label_1": lbl.unsqueeze(0), "label_2": lbl_diff.unsqueeze(0)}
            
            # Apply optional transformations
            if self.transforms is not None:
                sample = self.transforms(sample)
                
            img0 = sample["image_1"]
            img1 = sample["image_2"]
            x = torch.cat([img0, img1], dim=0)  # (2C, H, W, D)
            
            label = F.one_hot(sample["label"], num_classes=2).permute(3, 0, 1, 2).contiguous().float()
            label_diff = F.one_hot(sample["label_diff"], num_classes=2).permute(3, 0, 1, 2).contiguous().float()

            return x, label, label_diff



            


