import os
import torch
import numpy as np
import nibabel as nib
from monai.data import Dataset
from dataset.dataset_utils_3D import retrieve_data_dir_paths_3D, Mode, Phase
from torch.nn import functional as F
from scipy import ndimage
from torchvision import transforms

# Directory to save example images
SAVE_DIR = "saved_nii_examples"
os.makedirs(SAVE_DIR, exist_ok=True)

def random_rot_flip(image_1, image_2, label):
    k = np.random.randint(0, 4)
    image_1 = np.rot90(image_1, k)
    image_2 = np.rot90(image_2, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image_1 = np.flip(image_1, axis=axis).copy()
    image_2 = np.flip(image_2, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image_1, image_2, label

def random_rotate(image_1, image_2, label):
    angle = np.random.randint(-20, 20)
    image_1 = ndimage.rotate(image_1, angle, order=0, reshape=False)
    image_2 = ndimage.rotate(image_2, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image_1, image_2, label

class WeightCrop(object):
    """
    Crop randomly the image in a sample
    Args:
    output_size (int): Desired output size
    """

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image_1, image_2, label = sample['image_1'], sample['image_2'], sample['label']

        # pad the sample if necessary
        if label.shape[0] <= self.output_size[0] or label.shape[1] <= self.output_size[1] or label.shape[2] <= self.output_size[2]:
            pw = max((self.output_size[0] - label.shape[0]) // 2 + 3, 0)
            ph = max((self.output_size[1] - label.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - label.shape[2]) // 2 + 3, 0)
            image_1 = np.pad(image_1, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)
            image_2 = np.pad(image_2, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)
            label = np.pad(label, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)

        (w, h, d) = image_1.shape
        if label.sum() > 0:
            mask = np.nonzero(label)
            num_label_pixel = mask[0].shape[0]
            center_index =np.random.randint(0, num_label_pixel-1)
            center_x, center_y, center_z = mask[0][center_index], mask[1][center_index], mask[2][center_index]
            w1 = np.random.randint(-10, 10)+self.output_size[0]//2
            h1 = np.random.randint(-10, 10)+self.output_size[1]//2
            d1 = np.random.randint(-10, 10)+self.output_size[2]//2
            lefttop_x, lefttop_y, lefttop_z = center_x-w1, center_y-h1, center_z-d1
            minx = max(lefttop_x, 0)
            miny = max(lefttop_y, 0)
            minz = max(lefttop_z, 0)
            maxx = minx +  self.output_size[0]
            maxy = miny +  self.output_size[1]
            maxz = minz +  self.output_size[2]
            if maxx>= w or maxy >= h or maxz >=d:
                maxx = min(maxx, w-1)
                maxy = min(maxy, h-1)
                maxz = min(maxz, d-1)
                minx = maxx - self.output_size[0]
                miny = maxy - self.output_size[1]
                minz = maxz - self.output_size[2]
            label = label[minx:maxx, miny:maxy, minz:maxz]
            image_1 = image_1[minx:maxx, miny:maxy, minz:maxz]
            image_2 = image_2[minx:maxx, miny:maxy, minz:maxz]
            assert(label.shape == self.output_size)
        else:
            w1 = np.random.randint(0, w - self.output_size[0])
            h1 = np.random.randint(0, h - self.output_size[1])
            d1 = np.random.randint(0, d - self.output_size[2])

            label = label[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
            image_1 = image_1[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
            image_2 = image_2[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
            assert(label.shape == self.output_size)

        return {'image_1': image_1, 'image_2': image_2, 'label': label}

class RandomRotFlip(object):
    """
    Crop randomly flip the dataset in a sample
    Args:
    output_size (int): Desired output size
    """

    def __call__(self, sample):
        image_1, image_2, label = sample['image_1'], sample['image_2'], sample['label']
        image_1, image_2, label = random_rot_flip(image_1, image_2, label)

        return {'image_1': image_1, 'image_2': image_2, 'label': label}

class RandomRot(object):
    """
    Crop randomly flip the dataset in a sample
    Args:
    output_size (int): Desired output size
    """

    def __call__(self, sample):
        image_1, image_2, label = sample['image_1'], sample['image_2'], sample['label']
        image_1, image_2, label = random_rotate(image_1, image_2, label)

        return {'image_1': image_1, 'image_2': image_2, 'label': label}


class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        image_1, image_2, label = sample['image_1'], sample['image_2'], sample['label']
        image_1 = image_1.reshape(1, image_1.shape[0], image_1.shape[1], image_1.shape[2]).astype(np.float32)
        image_2 = image_2.reshape(1, image_2.shape[0], image_2.shape[1], image_2.shape[2]).astype(np.float32)

        return {'image_1': torch.from_numpy(image_1), 'image_2': torch.from_numpy(image_2), 'label': torch.from_numpy(label).long()}


def get_transforms_coact(mode, patch_size):
    if mode == "train":
        transform =transforms.Compose(
            [RandomRotFlip(), RandomRot(), WeightCrop(patch_size), ToTensor()]
        )
    else:
        transform = transforms.Compose(
            [ToTensor()]
        )
    return transform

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

        # ------------------------------------------------
        # Load longitudinal 3D images 
        tp_paths = data_dir_paths[idx]
        # tp0
        img0 = np.load(os.path.join(tp_paths[0], "img.npy"))         # [H, W, D] 
        img0 = self._normalize_data(img0)
        # tp1
        img1 = np.load(os.path.join(tp_paths[1], "img.npy"))
        img1 = self._normalize_data(img1)
        lbl_diff = np.load(os.path.join(tp_paths[1], "label_diff.npy"))  # [H, W, D]

        # build sample with separate keys (no lists)
        sample = {
            "image_1": img0,
            "image_2": img1,
            "label":   lbl_diff,
        }

        if self.transforms is not None:
            sample = self.transforms(sample)

        i1 = sample["image_1"]  # [C, H, W, D]
        i2 = sample["image_2"]   # [C, H, W, D]
        # x = torch.cat([i1, i2], dim=0)

        lbl_diff = F.one_hot(sample['label'], num_classes=2).permute(3, 0, 1, 2).contiguous().float()

        return i1, i1, lbl_diff
        



