import os
import torch
import numpy as np
import nibabel as nib
from monai.data import Dataset
from dataset.dataset_utils_3D import retrieve_data_dir_paths_3D, Mode, Phase
from torch.nn import functional as F
# Directory to save example images
SAVE_DIR = "saved_nii_examples"
os.makedirs(SAVE_DIR, exist_ok=True)

class DatasetSeg(Dataset):
    def __init__(self, data_dir, datalist, phase=Phase.TRAIN, transforms=None, preprocess=False, dim=3, view=None):
        self.transforms = transforms
        self.preprocess = preprocess
        self.mode = Mode.LONGITUDINAL
        self.modalities = ['flair']
        self.return_mask = True
        self.sep_times = True
        self.use_z_score = False
        self.dim = dim
        self.phase = phase

        self.data_dir_paths, self.data_dir_zero_paths, self.data_dir_nonzero_paths = retrieve_data_dir_paths_3D(
            data_dir, datalist, phase, self.preprocess, self.mode, view
        )

    def __len__(self):
        if self.phase in ['train', 'val']:
            return len(self.data_dir_paths)
        else:
            return len(self.data_dir_paths)

    def _normalize_data(self, volume):
        if self.use_z_score:
            return (volume - volume.mean()) / (volume.std() + 1e-5)
        max_val, min_val = volume.max(), volume.min()
        return 2 * ((volume - min_val) / (max_val - min_val)) - 1

    def save_nii(self, data, filename):
        """Save a NumPy array as a .nii.gz file with compatible dtype."""
        if data.dtype == np.int64:  
            data = data.astype(np.uint8)  # Convert to uint8 for compatibility
        nii_img = nib.Nifti1Image(data, affine=np.eye(4))
        nib.save(nii_img, os.path.join(SAVE_DIR, filename))

    def list_to_tensor(self, sample, *, as_one_hot=False, num_classes=2):
        """
        sample: list of dicts with keys 'image' and 'label' (or a single dict)
        returns:
            images: (N, C_img, D, H, W)   # image is NOT binarized or one-hot
            labels: (N, 1, D, H, W) if not as_one_hot
                    (N, C_lbl, D, H, W) if as_one_hot (C_lbl=num_classes)
        """
        items = sample if isinstance(sample, list) else [sample]
        images, labels = [], []

        for s in items:
            # --- image ---
            img = s["image"]
            if hasattr(img, "as_tensor"):  # strip MONAI MetaTensor wrapper
                img = img.as_tensor()
            if img.ndim == 3:              # ensure (C,D,H,W)
                img = img.unsqueeze(0)
            images.append(img)

            # --- label ---
            lbl = s["label"]
            if hasattr(lbl, "as_tensor"):
                lbl = lbl.as_tensor()

            # make label (D,H,W)
            if lbl.ndim == 4 and lbl.shape[0] == 1:
                lbl = lbl.squeeze(0)

            if as_one_hot:
                lbl = lbl.long()
                # (D,H,W,C) -> (C,D,H,W)
                lbl = F.one_hot(lbl, num_classes=num_classes).movedim(-1, 0).contiguous()
            else:
                if lbl.ndim == 3:
                    lbl = lbl.unsqueeze(0)  # (1,D,H,W)

            labels.append(lbl)

        images = torch.stack(images, dim=0)
        labels = torch.stack(labels, dim=0)
        return images, labels

    def __getitem__(self, idx):
        x, labels = [], []

        data_dir_paths = self.data_dir_paths

        # Load longitudinal 3D images
        for tp_idx, tp_path in enumerate(data_dir_paths[idx]):
            img = torch.as_tensor(np.load(os.path.join(tp_path, 'img.npy')))
            #img = np.load(os.path.join(tp_path, 'img.npy'))
            #img = self._normalize_data(img)
            
            if tp_idx == 1:  # Second timepoint
                lbl_diff = torch.as_tensor(np.load(os.path.join(tp_path, 'label_diff.npy')), dtype=torch.int64).unsqueeze(0)
                #lbl_diff = np.load(os.path.join(tp_path, 'label_diff.npy'))

            x.append(img)

        image = torch.stack(x, dim=0)#.squeeze(1)
        # list to numpy
        #image = np.stack([img for img in x], axis=0)

        # Unsqueeze labels
        #lbl_diff = np.expand_dims(lbl_diff, axis=0)

        sample = {"image": image, "label": lbl_diff}

        # # print shape before transformations
        # print("Shape before transformations:")
        # for key, value in sample.items():
        #     print(f"  {key}: {value.shape}")

        # Apply optional transformations
        if self.transforms is not None:
            sample = self.transforms(sample)

        # # print shape after transformations
        # print("Shape after transformations:")
        # for key, value in sample.items():
        #     print(f"  {key}: {value.shape}")

        # One-hot encode labels
        #x, lbl_diff = self.list_to_tensor(sample, as_one_hot=True, num_classes=2)
        lbl_diff = torch.nn.functional.one_hot(sample['label'].long(), num_classes=2).permute(0, 4, 1, 2, 3).squeeze(0)

        x = sample['image'].float()

        # print(f"Final image shape: {x.shape}, Final label shape: {lbl_diff.shape}")

        return x, lbl_diff
