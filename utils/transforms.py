# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import sys
from torchvision import transforms
import numpy as np
from monai.transforms import (
    Compose,
    RandFlipd,
    RandRotate90d,
    RandAffined,
    RandGridDistortiond,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandAdjustContrastd,
    RandHistogramShiftd,
    RandGibbsNoised,
    RandKSpaceSpikeNoised,
    SqueezeDimd,
    CastToTyped,
    EnsureTyped,
)
from monai.transforms.compose import MapTransform
from monai.transforms.utils import generate_spatial_bounding_box
from skimage.transform import resize

# def get_transforms_coact(mode):
#     # 1. Spatial transforms
#     if mode == "train":
#         other_transforms = [
#             RandZoomd(
#                 keys=["image", "label_1", "label_diff"],
#                 min_zoom=0.9,
#                 max_zoom=1.2,
#                 mode=("trilinear", "nearest", "nearest"),  # Nearest for segmentation masks
#                 align_corners=(True, None, None),
#                 prob=0.3,
#             ),
#             RandGaussianNoised(keys=["image"], std=0.01, prob=0.3),
#             RandGaussianSmoothd(
#                 keys=["image"],
#                 sigma_x=(0.5, 1.15),
#                 sigma_y=(0.5, 1.15),
#                 sigma_z=(0.5, 1.15),
#                 prob=0.2,
#             ),
#             RandScaleIntensityd(keys=["image"], factors=0.3, prob=0.3),
#             RandFlipd(keys=["image", "label_1", "label_diff"], spatial_axis=0, prob=0.3),
#             RandFlipd(keys=["image", "label_1", "label_diff"], spatial_axis=1, prob=0.3),
#             ScaleIntensityRanged(keys=["image"], a_min=-1, a_max=1, b_min=0.0, b_max=1.0, clip=True),
#             NormalizeIntensityd(keys=["image"], subtrahend=0.5, divisor=0.5),
#             RandRotate90d(keys=["image", "label_1", "label_diff"], prob=0.3, max_k=3),
#             CastToTyped(keys=["image", "label_1", "label_diff"], dtype=(np.float32, np.float32, np.float32)),
#             EnsureTyped(keys=["image", "label_1", "label_diff"]),
#         ]
#     elif mode == "val":
#         other_transforms = [
#             CastToTyped(keys=["image", "label_1", "label_diff"], dtype=(np.float32, np.float32, np.float32)),
#             EnsureTyped(keys=["image", "label_1", "label_diff"]),
#         ]
#     else:
#         other_transforms = [
#             CastToTyped(keys=["image"], dtype=np.float32),
#             EnsureTyped(keys=["image"]),
#         ]

#     return Compose(other_transforms)
import torch
import numpy as np
from torch.utils.data import Dataset
import h5py
import itertools
from scipy import ndimage
from torch.utils.data.sampler import Sampler
import numpy as np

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

class MS(Dataset):
    """ MS Dataset """
    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = self._base_dir+'/train.list'
        test_path = self._base_dir+'/test.list'

        if split=='train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n','') for item in self.image_list]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        if "ms23" in image_name:
            h5f = h5py.File(image_name, 'r')
            image_1 = h5f['image'][:]
            image_2 = h5f['image'][:]
            label_1 = h5f['label_1'][:]
            label_2 = h5f['label_2'][:]
        else:
            h5f = h5py.File(image_name, 'r')
            image_1 = h5f['image_1'][:]
            image_2 = h5f['image_2'][:]
            label_1 = h5f['label_1'][:]
            label_2 = h5f['label_2'][:]
        sample = {'image_1': image_1, 'image_2': image_2, 'label_1': label_1, 'label_2': label_2}
        if self.transform:
            sample = self.transform(sample)
        return sample

# --------- 3D helpers ---------
def random_rot_flip_cross(image, label):
    """Single image rotation and flip (train/val)."""
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate_cross(image, label):
    """Single image rotation (train/val)."""
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label

 
def get_monai_transforms_3d_cross(mode: str):
    """
    MONAI transforms for cross-sectional training + longitudinal testing.

    Train: single image (C, H, W, D) + single label
    Val:   single image + single label
    Test:  dual image (2C, H, W, D) + three labels (label_1, label_2, label_diff)
    """
    if mode == "train":
        t = [
            # ===== SPATIAL TRANSFORMS (3D) =====
            RandFlipd(
                keys=["image", "label"],
                spatial_axis=[0, 1, 2],
                prob=0.5,
            ),
            RandRotate90d(
                keys=["image", "label"],
                prob=0.5,
                max_k=3,
            ),
            RandAffined(
                keys=["image", "label"],
                prob=0.3,
                rotate_range=(np.pi/12, np.pi/12, np.pi/12),
                scale_range=(0.1, 0.1, 0.1),
                mode=["bilinear", "nearest"],
                padding_mode="border",
            ),
            RandGridDistortiond(
                keys=["image", "label"],
                prob=0.3,
                distort_limit=(-0.03, 0.03),
                mode=["bilinear", "nearest"],
                padding_mode="border",
            ),

            # ===== INTENSITY TRANSFORMS =====
            RandGaussianNoised(keys=["image"], std=0.05, prob=0.3),
            RandGaussianSmoothd(
                keys=["image"],
                sigma_x=(0.5, 1.5),
                sigma_y=(0.5, 1.5),
                sigma_z=(0.5, 1.5),
                prob=0.3,
            ),
            RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.7, 1.3)),
            RandHistogramShiftd(keys=["image"], prob=0.2, num_control_points=5),
            RandGibbsNoised(keys=["image"], prob=0.2, alpha=(0.0, 0.1)),
            RandKSpaceSpikeNoised(keys=["image"], prob=0.2, intensity_range=(5, 15)),

            # ===== FINAL CLEANUP =====
            SqueezeDimd(keys=["label"], dim=0),
            CastToTyped(keys=["image", "label"], dtype=(np.float32, np.float32)),
            EnsureTyped(keys=["image", "label"], data_type="numpy"),
        ]

    elif mode == "val":
        t = [
            SqueezeDimd(keys=["label"], dim=0),
            CastToTyped(keys=["image", "label"], dtype=(np.float32, np.float32)),
            EnsureTyped(keys=["image", "label"], data_type="numpy"),
        ]

    elif mode == "test":
        # Test: THREE labels for longitudinal evaluation
        label_keys = ["label_1", "label_2", "label_diff"]
        t = [
            SqueezeDimd(keys=label_keys, dim=0),
            CastToTyped(
                keys=["image"] + label_keys,
                dtype=(np.float32, np.float32, np.float32, np.float32),
            ),
            EnsureTyped(
                keys=["image"] + label_keys,
                data_type="numpy",
            ),
        ]

    else:
        raise ValueError(f"Unknown mode: {mode}")

    return Compose(t)


class WeightCrop_cross(object):
    """
    Random 3D crop for single label training.
    - image: (C, H, W, D) where C = modalities (e.g., 2)
    - label: (H, W, D)

    Prioritizes label regions; if empty: random crop.
    """

    def __init__(self, output_size):
        if isinstance(output_size, int):
            self.output_size = (output_size, output_size, output_size)
        else:
            assert len(output_size) == 3, "output_size must be (H, W, D)"
            self.output_size = tuple(output_size)

    def __call__(self, sample):
        image, label = (
            sample['image'],    # (C, H, W, D)
            sample['label'],    # (H, W, D)
        )

        C, H, W, D = image.shape
        out_h, out_w, out_d = self.output_size

        # ---------------- PAD IF NEEDED ----------------
        if H <= out_h or W <= out_w or D <= out_d:
            ph = max((out_h - H) // 2 + 3, 0)
            pw = max((out_w - W) // 2 + 3, 0)
            pd = max((out_d - D) // 2 + 3, 0)

            pad_img = ((0, 0), (ph, ph), (pw, pw), (pd, pd))
            image = np.pad(image, pad_img, mode='constant', constant_values=0)

            pad_lbl = ((ph, ph), (pw, pw), (pd, pd))
            label = np.pad(label, pad_lbl, mode='constant', constant_values=0)

            _, H, W, D = image.shape

        # ---------------- CHOOSE CROP CENTER ----------------
        if label.sum() > 0:
            ys, xs, zs = np.nonzero(label)
            num_label_vox = ys.shape[0]
            center_index = np.random.randint(0, num_label_vox)
            cy, cx, cz = ys[center_index], xs[center_index], zs[center_index]

            h_half = np.random.randint(-10, 10) + out_h // 2
            w_half = np.random.randint(-10, 10) + out_w // 2
            d_half = np.random.randint(-10, 10) + out_d // 2

            miny = max(cy - h_half, 0)
            minx = max(cx - w_half, 0)
            minz = max(cz - d_half, 0)

            maxy = miny + out_h
            maxx = minx + out_w
            maxz = minz + out_d

            if maxy > H:
                maxy = H
                miny = max(0, maxy - out_h)
            if maxx > W:
                maxx = W
                minx = max(0, maxx - out_w)
            if maxz > D:
                maxz = D
                minz = max(0, maxz - out_d)
        else:
            miny = np.random.randint(0, H - out_h + 1)
            minx = np.random.randint(0, W - out_w + 1)
            minz = np.random.randint(0, D - out_d + 1)

            maxy = miny + out_h
            maxx = minx + out_w
            maxz = minz + out_d

        # ---------------- APPLY CROP ----------------
        image_c = image[:, miny:maxy, minx:maxx, minz:maxz]
        label_c = label[miny:maxy, minx:maxx, minz:maxz]

        assert label_c.shape == self.output_size, \
            f"Got {label_c.shape}, expected {self.output_size}"

        return {
            'image': image_c,
            'label': label_c,
        }


class ToTensor_cross(object):
    """
    Convert ndarrays to Tensors.
    
    Train/Val: image (C, H, W, D), label (H, W, D)
    Test: image_1, image_2 (C, H, W, D each), label_1, label_2, label_diff (H, W, D each)
    """
    def __call__(self, sample):
        out = {}
        
        # Train/Val: single image
        if 'image' in sample:
            out['image'] = torch.from_numpy(sample['image'].astype(np.float32))
        
        # Test: dual images
        if 'image_1' in sample:
            out['image_1'] = torch.from_numpy(sample['image_1'].astype(np.float32))
        if 'image_2' in sample:
            out['image_2'] = torch.from_numpy(sample['image_2'].astype(np.float32))

        # Single label (train/val)
        if 'label' in sample and sample['label'] is not None:
            out['label'] = torch.from_numpy(sample['label'].astype(np.int64)).long()

        # Multi-label (test)
        for key in ['label_1', 'label_2', 'label_diff']:
            if key in sample and sample[key] is not None:
                out[key] = torch.from_numpy(sample[key].astype(np.int64)).long()

        return out


class ApplyMonai_A_cross:
    def __init__(self, mode: str):
        self.tfm = get_monai_transforms_3d_cross(mode)

    def __call__(self, sample):
        if isinstance(sample, dict):
            return self.tfm(sample)
        else:
            raise ValueError(f"Unexpected sample structure: type={type(sample)}")


class RestructureSample_cross:
    """
    FOR TEST ONLY: Restructure dual-image input.
    - image: (4, H, W, D) -> split into image_1, image_2
    - labels: keep label_1, label_2, label_diff as-is
    """
    def __call__(self, sample):
        image = sample['image']  # (4, H, W, D) or (2C, H, W, D)
        
        # Split along channel axis
        image_1, image_2 = np.split(image, 2, axis=0)  # Each (2, H, W, D)

        out = {
            'image_1': image_1,
            'image_2': image_2,
        }

        # Copy all three labels
        for key in ['label_1', 'label_2', 'label_diff']:
            if key in sample:
                out[key] = sample[key]

        return out


def get_transforms_cross(mode, patch_size):
    """
    Cross-sectional training + longitudinal testing transforms.

    Train: single image + single label + augmentation + crop
    Val: single image + single label (no augmentation)
    Test: dual images + three labels (no augmentation, full volume)
    """
    if mode == "train":
        transform = transforms.Compose([
            ApplyMonai_A_cross(mode="train"),
            WeightCrop_cross(patch_size),
            ToTensor_cross(),
        ])
        
    elif mode == "val":
        transform = transforms.Compose([
            ApplyMonai_A_cross(mode="val"),
            ToTensor_cross(),
        ])
        
    elif mode == "test":
        transform = transforms.Compose([
            ApplyMonai_A_cross(mode="test"),
            RestructureSample_cross(),  # Split into image_1, image_2
            ToTensor_cross(),
        ])
        
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return transform




# --------- 3D helpers ---------
def random_rot_flip_mms(image_1, image_2, label):
    k = np.random.randint(0, 4)
    image_1 = np.rot90(image_1, k)
    image_2 = np.rot90(image_2, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image_1 = np.flip(image_1, axis=axis).copy()
    image_2 = np.flip(image_2, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image_1, image_2, label

def random_rotate_mms(image_1, image_2, label):
    angle = np.random.randint(-20, 20)
    image_1 = ndimage.rotate(image_1, angle, order=0, reshape=False)
    image_2 = ndimage.rotate(image_2, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image_1, image_2, label
 
def get_monai_transforms_3d(mode: str):
    """
    MONAI transforms for longitudinal multi-modal brain MRI segmentation (3D).
    
    Assumes input is pre-normalized per-modality before concatenation.
    Input shape: [2 timepoints, 2 modalities, H, W, D] -> (C=4, H, W, D)
    
    Args:
        mode: 'train', 'val', or 'test'
    """
    if mode == "train":
        t = [
            # ===== SPATIAL TRANSFORMS (3D) =====
            RandFlipd(
                keys=["image", "label_1", "label_2"],
                spatial_axis=[0, 1, 2],   # random axis among H,W,D
                prob=0.5
            ),
            RandRotate90d(
                keys=["image", "label_1", "label_2"],
                prob=0.5,
                max_k=3,                  # 0..3 * 90°
            ),

            # 3D affine (rotation + scaling)
            RandAffined(
                keys=["image", "label_1", "label_2"],
                prob=0.3,
                rotate_range=(np.pi/12, np.pi/12, np.pi/12),  # ±15° about each axis
                scale_range=(0.1, 0.1, 0.1),                  # ±10% scaling
                mode=["bilinear", "nearest", "nearest"],
                padding_mode="border"
            ),

            # 3D elastic / grid distortion
            RandGridDistortiond(
                keys=["image", "label_1", "label_2"],
                prob=0.3,
                distort_limit=(-0.03, 0.03),
                mode=["bilinear", "nearest", "nearest"],
                padding_mode="border"
            ),

            # ===== INTENSITY TRANSFORMS (all channels jointly) =====
            RandGaussianNoised(
                keys=["image"],
                std=0.05,
                prob=0.3
            ),
            RandGaussianSmoothd(
                keys=["image"],
                sigma_x=(0.5, 1.5),
                sigma_y=(0.5, 1.5),
                sigma_z=(0.5, 1.5),
                prob=0.3
            ),
            RandAdjustContrastd(
                keys=["image"],
                prob=0.3,
                gamma=(0.7, 1.3)
            ),
            RandHistogramShiftd(
                keys=["image"],
                prob=0.2,
                num_control_points=5
            ),

            # ===== MRI-SPECIFIC ARTIFACTS =====
            RandGibbsNoised(
                keys=["image"],
                prob=0.2,
                alpha=(0.0, 0.1)
            ),
            RandKSpaceSpikeNoised(
                keys=["image"],
                prob=0.2,
                intensity_range=(5, 15)
            ),

            # ===== FINAL CLEANUP =====
            # labels likely (1, H, W, D) before this -> squeeze channel
            SqueezeDimd(keys=["label_1", "label_2"], dim=0),

            CastToTyped(
                keys=["image", "label_1", "label_2"],
                dtype=(np.float32, np.float32, np.float32)
            ),
            EnsureTyped(
                keys=["image", "label_1", "label_2"],
                data_type="numpy"
            ),
        ]
    else:
        t = [
            SqueezeDimd(keys=["label_1", "label_2"], dim=0),
            CastToTyped(
                keys=["image", "label_1", "label_2"],
                dtype=(np.float32, np.float32, np.float32)
            ),
            EnsureTyped(
                keys=["image", "label_1", "label_2"],
                data_type="numpy"
            ),
        ]

    return Compose(t)


class WeightCrop_mms(object):
    """
    Random 3D crop.
    - image: (C, H, W, D) with C=4 (2 tp x 2 modalities)
    - label_1: (H, W, D)
    - label_2: (H, W, D)  -> label_diff

    Prioritizes label_2 (label_diff); if empty, falls back to label_1.
    If both empty: random crop.
    """

    def __init__(self, output_size):
        # output_size: int or (H, W, D)
        if isinstance(output_size, int):
            self.output_size = (output_size, output_size, output_size)
        else:
            assert len(output_size) == 3, "output_size must be (H, W, D)"
            self.output_size = tuple(output_size)

    def __call__(self, sample):
        image, label, label_diff = (
            sample['image'],    # (C, H, W, D)
            sample['label_1'],  # (H, W, D)
            sample['label_2'],  # (H, W, D)
        )

        C, H, W, D = image.shape
        assert C % 2 == 0, f"Needs to be divisible by 2"

        # split 2 tp along channel axis
        image_1, image_2 = np.split(image, 2, axis=0)  # (2, H, W, D) each
        out_h, out_w, out_d = self.output_size

        # ---------------- PAD IF NEEDED ----------------
        if H <= out_h or W <= out_w or D <= out_d:
            ph = max((out_h - H) // 2 + 3, 0)
            pw = max((out_w - W) // 2 + 3, 0)
            pd = max((out_d - D) // 2 + 3, 0)

            # image_*: (2, H, W, D) -> pad spatial dims only
            pad_img = ((0, 0), (ph, ph), (pw, pw), (pd, pd))
            image_1 = np.pad(image_1, pad_img, mode='constant', constant_values=0)
            image_2 = np.pad(image_2, pad_img, mode='constant', constant_values=0)

            # labels: (H, W, D)
            pad_lbl = ((ph, ph), (pw, pw), (pd, pd))
            label = np.pad(label, pad_lbl, mode='constant', constant_values=0)
            label_diff = np.pad(label_diff, pad_lbl, mode='constant', constant_values=0)

            _, H, W, D = image_1.shape  # update after padding

        # spatial dims after padding
        _, H, W, D = image_1.shape

        # ---------------- CHOOSE CROP CENTER ----------------
        # prioritize label_diff, then label
        if label_diff.sum() > 0 or label.sum() > 0:
            if label_diff.sum() > 0:
                target = label_diff
            else:
                target = label

            ys, xs, zs = np.nonzero(target)
            num_label_vox = ys.shape[0]
            center_index = np.random.randint(0, num_label_vox)
            cy, cx, cz = ys[center_index], xs[center_index], zs[center_index]

            # jitter around half patch size
            h_half = np.random.randint(-10, 10) + out_h // 2
            w_half = np.random.randint(-10, 10) + out_w // 2
            d_half = np.random.randint(-10, 10) + out_d // 2

            miny = max(cy - h_half, 0)
            minx = max(cx - w_half, 0)
            minz = max(cz - d_half, 0)

            maxy = miny + out_h
            maxx = minx + out_w
            maxz = minz + out_d

            # clamp to volume bounds
            if maxy > H:
                maxy = H
                miny = max(0, maxy - out_h)
            if maxx > W:
                maxx = W
                minx = max(0, maxx - out_w)
            if maxz > D:
                maxz = D
                minz = max(0, maxz - out_d)

        else:
            # ---------------- RANDOM CROP (no lesions) ----------------
            # randint high is exclusive, so use (H - out_h + 1), etc.
            miny = np.random.randint(0, H - out_h + 1)
            minx = np.random.randint(0, W - out_w + 1)
            minz = np.random.randint(0, D - out_d + 1)

            maxy = miny + out_h
            maxx = minx + out_w
            maxz = minz + out_d

        # ---------------- APPLY CROP ----------------
        image_1_c = image_1[:, miny:maxy, minx:maxx, minz:maxz]
        image_2_c = image_2[:, miny:maxy, minx:maxx, minz:maxz]
        label_c = label[miny:maxy, minx:maxx, minz:maxz]
        label_diff_c = label_diff[miny:maxy, minx:maxx, minz:maxz]

        assert label_c.shape == self.output_size, f"Got {label_c.shape}, expected {self.output_size}"
        assert label_diff_c.shape == self.output_size, f"Got {label_diff_c.shape}, expected {self.output_size}"

        return {
            'image_1': image_1_c,
            'image_2': image_2_c,
            'label': label_c,
            'label_diff': label_diff_c,
        }


# class ToTensor_mms(object):
#     """Convert ndarrays in sample to Tensors."""

#     def __call__(self, sample):
#         image_1, image_2, label = sample['image_1'], sample['image_2'], sample['label']
#         image_1 = image_1.reshape(1, image_1.shape[0], image_1.shape[1], image_1.shape[2]).astype(np.float32)
#         image_2 = image_2.reshape(1, image_2.shape[0], image_2.shape[1], image_2.shape[2]).astype(np.float32)

#         return {'image_1': torch.from_numpy(image_1), 'image_2': torch.from_numpy(image_2), 'label': torch.from_numpy(label).long()}

class ApplyMonai_A:
    def __init__(self, mode: str):
        self.tfm = get_monai_transforms_3d(mode)

    def __call__(self, sample):
        if isinstance(sample, dict):
            return self.tfm(sample)
        else:
            raise ValueError(f"Unexpected sample structure for ApplyMonai3D_A: type={type(sample)}")


class RestructureSample_mms:
    """
    Restructure MONAI dict output to:
        image_1: (2, H, W, D)
        image_2: (2, H, W, D)
        label: (H, W, D)
        label_diff: (H, W, D)
    """
    def __call__(self, sample):
        image = sample['image']              # (C=4, H, W, D)
        label_1 = sample.get('label_1', None)  # (H, W, D) or None
        label_2 = sample.get('label_2', None)  # (H, W, D) or None

        image_1, image_2 = np.split(image, 2, axis=0)
        out = {
            'image_1': image_1,
            'image_2': image_2,
            'label': label_1,
            'label_diff': label_2
        }
        return out


def get_transforms_mms(mode, patch_size):
    """
    patch_size: int or (H, W, D)
    """
    if mode == "train":
        transform = transforms.Compose([
            ApplyMonai_A(mode="train"),
            WeightCrop_mms(patch_size),
            ToTensor_mms(),
        ])
    else:  # "test"
        transform = transforms.Compose([
            ApplyMonai_A(mode="test"),
            RestructureSample_mms(),
            ToTensor_mms(),
        ])
    return transform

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


class TwoStreamBatchSampler(Sampler):
    """Iterate two sets of indices
    An 'epoch' is one iteration through the primary indices.
    During the epoch, the secondary indices are iterated through
    as many times as needed.
    """
    def __init__(self, primary_indices, secondary_indices, primary_batch_size, secondary_batch_size):
        self.primary_indices = primary_indices
        self.secondary_indices = secondary_indices
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = primary_batch_size

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices)
        secondary_iter = iterate_eternally(self.secondary_indices)
        return (
            primary_batch + secondary_batch
            for (primary_batch, secondary_batch)
            in zip(grouper(primary_iter, self.primary_batch_size),
                    grouper(secondary_iter, self.secondary_batch_size))
        )

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size

def iterate_once(iterable):
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)
    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    "Collect data into fixed-length chunks or blocks"
    # grouper('ABCDEFG', 3) --> ABC DEF"
    args = [iter(iterable)] * n
    return zip(*args)

def get_transforms_coact(mode, patch_size=None):
    if mode == "train":
        transform =transforms.Compose(
            [RandomRotFlip(), RandomRot(), WeightCrop(patch_size), ToTensor()]
        )
    else:
        transform = transforms.Compose(
            [ToTensor()]
        )
    return transform

def get_task_transforms(mode):
    # 1. spatial transforms
    if mode == "train":
        other_transforms = [
            RandZoomd(
                keys=["image", "label_1", "label_2"],
                min_zoom=0.9,
                max_zoom=1.2,
                mode=("trilinear", "nearest", "nearest"),  # Nearest for segmentation masks
                align_corners=(True, None, None),
                prob=0.3,
            ),
            RandGaussianNoised(keys=["image"], std=0.01, prob=0.3),
            RandGaussianSmoothd(
                keys=["image"],
                sigma_x=(0.5, 1.15),
                sigma_y=(0.5, 1.15),
                sigma_z=(0.5, 1.15),
                prob=0.2,
            ),
            RandScaleIntensityd(keys=["image"], factors=0.3, prob=0.3),
            RandFlipd(keys=["image", "label_1", "label_2"], spatial_axis=0, prob=0.3),
            RandFlipd(keys=["image", "label_1", "label_2"], spatial_axis=1, prob=0.3),
            ScaleIntensityRanged(keys=["image"], a_min=-1, a_max=1, b_min=0.0, b_max=1.0, clip=True),
            NormalizeIntensityd(keys=["image"], subtrahend=0.5, divisor=0.5),
            RandRotate90d(keys=["image", "label_1", "label_2"], prob=0.3, max_k=3),
            CastToTyped(keys=["image", "label_1", "label_2"], dtype=(np.float32, np.float32, np.float32)),
            EnsureTyped(keys=["image", "label_1", "label_2"]),
        ]
    elif mode == "val":
        other_transforms = [
            CastToTyped(keys=["image", "label_1", "label_2"], dtype=(np.float32, np.float32, np.float32)),
            EnsureTyped(keys=["image", "label_1", "label_2"]),
        ]
    else:
        other_transforms = [
            CastToTyped(keys=["image"], dtype=(np.float32)),
            EnsureTyped(keys=["image"]),
        ]

    return Compose(other_transforms)

class ConditionalRandCropByPosNegLabeld(MapTransform):
    def __init__(self, keys, label_key, image_key, spatial_size, pos, neg, num_samples, reduced_samples_if_empty=1):
        super().__init__(keys)
        self.label_key = label_key
        self.image_key = image_key
        self.spatial_size = spatial_size
        self.pos = pos
        self.neg = neg
        self.num_samples = num_samples
        self.reduced_samples_if_empty = reduced_samples_if_empty

    def __call__(self, data):
        label = data[self.label_key]
        label_sum = label.sum().item()  # Use PyTorch

        # print if label_sum is zero
        if label_sum == 0:
            print(f"Warning: label_sum is zero for {self.label_key}. Using reduced samples.")

        dynamic_samples = self.num_samples if label_sum > 0 else self.reduced_samples_if_empty

        cropper = RandCropByPosNegLabeld(
            keys=self.keys,
            label_key=self.label_key,
            spatial_size=self.spatial_size,
            pos=self.pos,
            neg=self.neg,
            num_samples=dynamic_samples,
        )

        return cropper(data)

# --------- 2D helpers ---------

def random_rot_flip_2d(image_1, image_2, label):
    """Random 90° rotation (k in [0..3]) + random flip over axis 0 or 1."""
    k = np.random.randint(0, 4)
    image_1 = np.rot90(image_1, k)
    image_2 = np.rot90(image_2, k)
    label   = np.rot90(label,   k)

    axis = np.random.randint(0, 2)  # 0 = vertical flip, 1 = horizontal flip
    image_1 = np.flip(image_1, axis=axis).copy()
    image_2 = np.flip(image_2, axis=axis).copy()
    label   = np.flip(label,   axis=axis).copy()
    return image_1, image_2, label


def random_rotate_2d(image_1, image_2, label):
    """Small arbitrary-angle rotation without changing output shape."""
    angle = np.random.randint(-20, 20)
    # Keep order=0 to mirror your original (nearest-neighbor) behavior
    image_1 = ndimage.rotate(image_1, angle, order=0, reshape=False)
    image_2 = ndimage.rotate(image_2, angle, order=0, reshape=False)
    label   = ndimage.rotate(label,   angle, order=0, reshape=False)
    return image_1, image_2, label


# --------- 2D transforms ---------

class WeightCrop2D(object):
    """
    Random crop centered around a random positive label pixel (if any), else random crop.
    Pads with zeros if needed.

    Args:
        output_size (int or tuple): Desired (H, W). If int, makes a square patch.
    """
    def __init__(self, output_size):
        if isinstance(output_size, int):
            self.output_size = (output_size, output_size)
        else:
            assert len(output_size) == 2, "output_size must be (H, W) for 2D"
            self.output_size = tuple(int(x) for x in output_size)

    def __call__(self, sample):
        image_1, image_2, label = sample['image_1'], sample['image_2'], sample['label']
        out_h, out_w = self.output_size

        # Pad if needed
        H, W = label.shape
        if H <= out_h or W <= out_w:
            ph = max((out_h - H) // 2 + 3, 0)
            pw = max((out_w - W) // 2 + 3, 0)
            pad = ((ph, ph), (pw, pw))
            image_1 = np.pad(image_1, pad, mode='constant', constant_values=0)
            image_2 = np.pad(image_2, pad, mode='constant', constant_values=0)
            label   = np.pad(label,   pad, mode='constant', constant_values=0)
            H, W = label.shape  # update after padding

        # Choose crop
        if label.sum() > 0:
            ys, xs = np.nonzero(label)
            idx = np.random.randint(0, len(xs))
            cy, cx = ys[idx], xs[idx]

            # jitter around half-size to avoid always perfectly centered crops
            h_half = np.random.randint(-10, 10) + out_h // 2
            w_half = np.random.randint(-10, 10) + out_w // 2

            miny = max(cy - h_half, 0)
            minx = max(cx - w_half, 0)
            maxy = miny + out_h
            maxx = minx + out_w

            if maxy > H or maxx > W:
                maxy = min(maxy, H)
                maxx = min(maxx, W)
                miny = max(0, maxy - out_h)
                minx = max(0, maxx - out_w)
        else:
            # random crop anywhere
            miny = np.random.randint(0, H - out_h + 1)
            minx = np.random.randint(0, W - out_w + 1)
            maxy = miny + out_h
            maxx = minx + out_w

        # Apply crop
        label_c   = label[miny:maxy, minx:maxx]
        image_1_c = image_1[miny:maxy, minx:maxx]
        image_2_c = image_2[miny:maxy, minx:maxx]

        assert label_c.shape == (out_h, out_w), f"Got {label_c.shape}, expected {(out_h, out_w)}"

        return {'image_1': image_1_c, 'image_2': image_2_c, 'label': label_c}


class RandomRotFlip2D(object):
    """Random 90° rot + flip for 2D arrays."""
    def __call__(self, sample):
        image_1, image_2, label = sample['image_1'], sample['image_2'], sample['label']
        image_1, image_2, label = random_rot_flip_2d(image_1, image_2, label)
        return {'image_1': image_1, 'image_2': image_2, 'label': label}


class RandomRot2D(object):
    """Random small rotation for 2D arrays."""
    def __call__(self, sample):
        image_1, image_2, label = sample['image_1'], sample['image_2'], sample['label']
        image_1, image_2, label = random_rotate_2d(image_1, image_2, label)
        return {'image_1': image_1, 'image_2': image_2, 'label': label}


class ToTensor2D(object):
    """Convert ndarrays in sample to Tensors with shape (C, H, W), C=1."""
    def __call__(self, sample):
        image_1, image_2, label = sample['image_1'], sample['image_2'], sample['label']
        # ensure contiguous float32 for images and long for label
        image_1 = image_1.astype(np.float32)[None, ...]  # (1, H, W)
        image_2 = image_2.astype(np.float32)[None, ...]  # (1, H, W)
        label   = label.astype(np.int64)                 # (H, W)
        return {
            'image_1': torch.from_numpy(image_1),
            'image_2': torch.from_numpy(image_2),
            'label': torch.from_numpy(label).long()
        }

def get_transforms_2d(mode, patch_size):
    """
    patch_size: int or (H, W)
    """
    if mode == "train":
        transform = transforms.Compose(
            [RandomRotFlip2D(), RandomRot2D(), WeightCrop2D(patch_size), ToTensor2D()]
        )
    else:
        transform = transforms.Compose([ToTensor2D()])
    return transform
    
# --------- 2D helpers ---------

def random_rot_flip_2d_mms(image_1, image_2, label, label_diff):
    """Random 90° rotation (k in [0..3]) + random flip over axis 0 or 1."""
    k = np.random.randint(0, 4)
    # Rotate on spatial axes (1, 2) for shape (C, H, W)
    image_1 = np.rot90(image_1, k, axes=(1, 2))
    image_2 = np.rot90(image_2, k, axes=(1, 2))
    label = np.rot90(label, k)
    label_diff = np.rot90(label_diff, k)

    axis = np.random.randint(1, 3)  # 1 = H axis, 2 = W axis for (C, H, W)
    image_1 = np.flip(image_1, axis=axis).copy()
    image_2 = np.flip(image_2, axis=axis).copy()
    label = np.flip(label, axis=axis-1).copy()  # axis-1 because label is (H, W)
    label_diff = np.flip(label_diff, axis=axis-1).copy()
    return image_1, image_2, label, label_diff


def random_rotate_2d_mms(image_1, image_2, label, label_diff):
    """Small arbitrary-angle rotation without changing output shape."""
    angle = np.random.randint(-20, 20)
    # Rotate each channel separately for multi-channel images
    image_1 = np.stack([ndimage.rotate(image_1[c], angle, order=0, reshape=False) 
                        for c in range(image_1.shape[0])], axis=0)
    image_2 = np.stack([ndimage.rotate(image_2[c], angle, order=0, reshape=False) 
                        for c in range(image_2.shape[0])], axis=0)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    label_diff = ndimage.rotate(label_diff, angle, order=0, reshape=False)
    return image_1, image_2, label, label_diff


class RandomRotFlip2D_mms(object):
    """Random 90° rot + flip for 2D arrays."""
    def __call__(self, sample):
        image_1, image_2, label, label_diff = (
            sample['image_1'], sample['image_2'], 
            sample['label'], sample['label_diff']
        )
        image_1, image_2, label, label_diff = random_rot_flip_2d_mms(
            image_1, image_2, label, label_diff
        )

        return {
            'image_1': image_1, 
            'image_2': image_2, 
            'label': label, 
            'label_diff': label_diff
        }


class RandomRot2D_mms(object):
    """Random small rotation for 2D arrays."""
    def __call__(self, sample):
        image_1, image_2, label, label_diff = (
            sample['image_1'], sample['image_2'], 
            sample['label'], sample['label_diff']
        )
        image_1, image_2, label, label_diff = random_rotate_2d_mms(
            image_1, image_2, label, label_diff
        )

        return {
            'image_1': image_1, 
            'image_2': image_2, 
            'label': label, 
            'label_diff': label_diff
        }


class ToTensor_mms(object):
    """Convert ndarrays in sample to Tensors. Images already (C, H, W), labels (H, W)."""
    def __call__(self, sample):
        image_1, image_2, label, label_diff = (
            sample['image_1'], sample['image_2'], 
            sample['label'], sample['label_diff']
        )
        # Images are already (C, H, W), just ensure float32
        image_1 = image_1.astype(np.float32)
        image_2 = image_2.astype(np.float32)
        label = label.astype(np.int64)
        label_diff = label_diff.astype(np.int64)
        return {
            'image_1': torch.from_numpy(image_1),
            'image_2': torch.from_numpy(image_2),
            'label': torch.from_numpy(label).long(),
            'label_diff': torch.from_numpy(label_diff).long()
        }


class WeightCrop2D_mms(object):
    """
    Random crop centered around a random positive label pixel (if any), else random crop.
    Prioritizes label_diff lesions if present, otherwise falls back to label.
    Pads with zeros if needed.

    Args:
        output_size (int or tuple): Desired (H, W). If int, makes a square patch.
    """
    def __init__(self, output_size):
        if isinstance(output_size, int):
            self.output_size = (output_size, output_size)
        else:
            assert len(output_size) == 2, "output_size must be (H, W) for 2D"
            self.output_size = tuple(int(x) for x in output_size)

    def __call__(self, sample):
        image, label, label_diff = (
            sample['image'], sample['label_1'], sample['label_2']
        )
        C, H, W = image.shape
        assert C % 2 == 0, f"expected even number of channels, got {C}"
        image_1, image_2 = np.split(image, 2, axis=0)
        out_h, out_w = self.output_size

        # Get spatial dimensions (images are (C, H, W))
        C1, H, W = image_1.shape
        
        # Pad if needed
        if H <= out_h or W <= out_w:
            ph = max((out_h - H) // 2 + 3, 0)
            pw = max((out_w - W) // 2 + 3, 0)
            # Pad: (C, H, W) -> pad only H and W dimensions
            pad = ((0, 0), (ph, ph), (pw, pw))  # No padding on channel axis
            image_1 = np.pad(image_1, pad, mode='constant', constant_values=0)
            image_2 = np.pad(image_2, pad, mode='constant', constant_values=0)
            # Labels are (H, W)
            label_pad = ((ph, ph), (pw, pw))
            label = np.pad(label, label_pad, mode='constant', constant_values=0)
            label_diff = np.pad(label_diff, label_pad, mode='constant', constant_values=0)
            H, W = label.shape  # update after padding

        # Choose crop - prioritize label_diff, then label, then random
        if label_diff.sum() > 0:
            # Crop around label_diff lesions (highest priority)
            ys, xs = np.nonzero(label_diff)
            idx = np.random.randint(0, len(xs))
            cy, cx = ys[idx], xs[idx]

            # jitter around half-size to avoid always perfectly centered crops
            h_half = np.random.randint(-20, 20) + out_h // 2
            w_half = np.random.randint(-20, 20) + out_w // 2

            miny = max(cy - h_half, 0)
            minx = max(cx - w_half, 0)
            maxy = miny + out_h
            maxx = minx + out_w

            if maxy > H or maxx > W:
                maxy = min(maxy, H)
                maxx = min(maxx, W)
                miny = max(0, maxy - out_h)
                minx = max(0, maxx - out_w)
        elif label.sum() > 0:
            # Fall back to label lesions if label_diff is empty
            ys, xs = np.nonzero(label)
            idx = np.random.randint(0, len(xs))
            cy, cx = ys[idx], xs[idx]

            # jitter around half-size to avoid always perfectly centered crops
            h_half = np.random.randint(-20, 20) + out_h // 2
            w_half = np.random.randint(-20, 20) + out_w // 2

            miny = max(cy - h_half, 0)
            minx = max(cx - w_half, 0)
            maxy = miny + out_h
            maxx = minx + out_w

            if maxy > H or maxx > W:
                maxy = min(maxy, H)
                maxx = min(maxx, W)
                miny = max(0, maxy - out_h)
                minx = max(0, maxx - out_w)
        else:
            # random crop anywhere if both labels are empty
            miny = np.random.randint(0, H - out_h + 1)
            minx = np.random.randint(0, W - out_w + 1)
            maxy = miny + out_h
            maxx = minx + out_w

        # Apply crop: images (C, H, W), labels (H, W)
        image_1_c = image_1[:, miny:maxy, minx:maxx]
        image_2_c = image_2[:, miny:maxy, minx:maxx]
        label_c = label[miny:maxy, minx:maxx]
        label_diff_c = label_diff[miny:maxy, minx:maxx]

        assert label_c.shape == (out_h, out_w), f"Got {label_c.shape}, expected {(out_h, out_w)}"

        return {
            'image_1': image_1_c, 
            'image_2': image_2_c, 
            'label': label_c, 
            'label_diff': label_diff_c
        }


def get_monai_transforms(mode: str):
    """
    MONAI transforms for longitudinal multi-modal brain MRI segmentation.
    Compatible with older MONAI versions (without channel_wise parameter).
    
    Assumes input is pre-normalized per-modality before concatenation.
    Input shape: [2 timepoints, 2 modalities, H, W] or [num_channels, H, W]
    
    Args:
        mode: One of 'train', 'val', or 'test'
    
    Returns:
        Composed MONAI transforms
    """
    if mode == "train":
        t = [
            # ===== SPATIAL TRANSFORMS (applied uniformly to all channels) =====
            RandFlipd(
                keys=["image", "label_1", "label_2"],
                spatial_axis=0,
                prob=0.5
            ),
            RandFlipd(
                keys=["image", "label_1", "label_2"],
                spatial_axis=1,
                prob=0.5
            ),
            RandRotate90d(
                keys=["image", "label_1", "label_2"],
                prob=0.5,
                max_k=3
            ),
            
            # Affine transformations (rotation + scaling)
            RandAffined(
                keys=["image", "label_1", "label_2"],
                prob=0.3,
                rotate_range=(np.pi / 12, np.pi / 12),  # ±15 degrees
                scale_range=(0.1, 0.1),  # ±10% scaling
                mode=["bilinear", "nearest", "nearest"],
                padding_mode="border"
            ),
            
            # Elastic deformation
            RandGridDistortiond(
                keys=["image", "label_1", "label_2"],
                prob=0.3,
                distort_limit=(-0.03, 0.03),
                mode=["bilinear", "nearest", "nearest"],
                padding_mode="border"
            ),
            
            # ===== INTENSITY TRANSFORMS (applied to all channels) =====
            # Note: Without channel_wise, these apply the SAME transform to all channels
            # This is acceptable for multi-modal data that's already normalized
            RandGaussianNoised(
                keys=["image"],
                std=0.05,
                prob=0.3
            ),
            
            RandGaussianSmoothd(
                keys=["image"],
                sigma_x=(0.5, 1.5),
                sigma_y=(0.5, 1.5),
                prob=0.3
            ),
            
            RandAdjustContrastd(
                keys=["image"],
                prob=0.3,
                gamma=(0.7, 1.3)
            ),
            
            RandHistogramShiftd(
                keys=["image"],
                prob=0.2,
                num_control_points=5
            ),
            
            # ===== MRI-SPECIFIC ARTIFACTS =====
            RandGibbsNoised(
                keys=["image"],
                prob=0.2,
                alpha=(0.0, 0.1)
            ),
            
            RandKSpaceSpikeNoised(
                keys=["image"],
                prob=0.2,
                intensity_range=(5, 15)
            ),
            
            # ===== FINAL CLEANUP =====
            SqueezeDimd(keys=["label_1", "label_2"], dim=0),
            
            # Keep arrays as numpy for custom WeightCrop & ToTensor
            CastToTyped(
                keys=["image", "label_1", "label_2"],
                dtype=(np.float32, np.float32, np.float32)
            ),
            EnsureTyped(
                keys=["image", "label_1", "label_2"],
                data_type="numpy"
            ),
        ]
    
    else:
        t = [
            SqueezeDimd(keys=["label_1", "label_2"], dim=0),
            CastToTyped(
                keys=["image", "label_1", "label_2"],
                dtype=(np.float32, np.float32, np.float32)
            ),
            EnsureTyped(
                keys=["image", "label_1", "label_2"],
                data_type="numpy"
            ),
        ]
    
    return Compose(t)

# 2) Adapter to apply MONAI dict transforms inside your pipeline
class ApplyMonai2D_A:
    def __init__(self, mode: str):
        self.tfm = get_monai_transforms(mode)

    def __call__(self, sample):
        if isinstance(sample, dict):
            return self.tfm(sample)
        else:
            raise ValueError(f"Unexpected sample structure for ApplyMonai2D_A: len={len(sample)}")

class RestructureSample2D_mms:
    """Restructure MONAI dict output to your expected sample dict."""
    def __call__(self, sample):
        image = sample['image']  # (C, H, W)
        label_1 = sample.get('label_1', None)  # (H, W) or None
        label_2 = sample.get('label_2', None)  # (H, W) or None

        image_1, image_2 = np.split(image, 2, axis=0)  # split channels
        out = {'image_1': image_1, 'image_2': image_2, 'label': label_1, 'label_diff': label_2}
    
        return out

# 3) A: only MONAI -> WeightCrop -> ToTensor (no other custom augs)
def get_transforms_mms_2d(mode, patch_size):
    """
    patch_size: int or (H, W)
    """
    if mode == "train":
        transform = transforms.Compose([
            ApplyMonai2D_A(mode="train"),
            WeightCrop2D_mms(patch_size),  # keep your custom weight crop
            ToTensor_mms(),              # tensorize if your pipeline expects tensors next
        ])
    elif mode == "val":
        transform = transforms.Compose([
            ApplyMonai2D_A(mode="val"),
            RestructureSample2D_mms(),
            ToTensor_mms(),
        ])
    else:  # test/infer
        transform = transforms.Compose([
            ApplyMonai2D_A(mode="test"),
            RestructureSample2D_mms(),
            ToTensor_mms(),
        ])
    return transform


def resample_image(image, shape, anisotrophy_flag):
    resized_channels = []
    if anisotrophy_flag:
        for image_c in image:
            resized_slices = []
            for i in range(image_c.shape[-1]):
                image_c_2d_slice = image_c[:, :, i]
                image_c_2d_slice = resize(
                    image_c_2d_slice,
                    shape[:-1],
                    order=3,
                    mode="edge",
                    cval=0,
                    clip=True,
                    anti_aliasing=False,
                )
                resized_slices.append(image_c_2d_slice)
            resized = np.stack(resized_slices, axis=-1)
            resized = resize(
                resized,
                shape,
                order=0,
                mode="constant",
                cval=0,
                clip=True,
                anti_aliasing=False,
            )
            resized_channels.append(resized)
    else:
        for image_c in image:
            resized = resize(
                image_c,
                shape,
                order=3,
                mode="edge",
                cval=0,
                clip=True,
                anti_aliasing=False,
            )
            resized_channels.append(resized)
    resized = np.stack(resized_channels, axis=0)
    return resized


def resample_label(label, shape, anisotrophy_flag):
    reshaped = np.zeros(shape, dtype=np.uint8)
    n_class = np.max(label)
    if anisotrophy_flag:
        shape_2d = shape[:-1]
        depth = label.shape[-1]
        reshaped_2d = np.zeros((*shape_2d, depth), dtype=np.uint8)

        for class_ in range(1, int(n_class) + 1):
            for depth_ in range(depth):
                mask = label[0, :, :, depth_] == class_
                resized_2d = resize(
                    mask.astype(float),
                    shape_2d,
                    order=1,
                    mode="edge",
                    cval=0,
                    clip=True,
                    anti_aliasing=False,
                )
                reshaped_2d[:, :, depth_][resized_2d >= 0.5] = class_
        for class_ in range(1, int(n_class) + 1):
            mask = reshaped_2d == class_
            resized = resize(
                mask.astype(float),
                shape,
                order=0,
                mode="constant",
                cval=0,
                clip=True,
                anti_aliasing=False,
            )
            reshaped[resized >= 0.5] = class_
    else:
        for class_ in range(1, int(n_class) + 1):
            mask = label[0] == class_
            resized = resize(
                mask.astype(float),
                shape,
                order=1,
                mode="edge",
                cval=0,
                clip=True,
                anti_aliasing=False,
            )
            reshaped[resized >= 0.5] = class_

    reshaped = np.expand_dims(reshaped, 0)
    return reshaped


def recovery_prediction(prediction, shape, anisotrophy_flag):
    reshaped = np.zeros(shape, dtype=np.uint8)
    n_class = shape[0]
    if anisotrophy_flag:
        c, h, w = prediction.shape[:-1]
        d = shape[-1]
        reshaped_d = np.zeros((c, h, w, d), dtype=np.uint8)
        for class_ in range(1, n_class):
            mask = prediction[class_] == 1
            resized_d = resize(
                mask.astype(float),
                (h, w, d),
                order=0,
                mode="constant",
                cval=0,
                clip=True,
                anti_aliasing=False,
            )
            reshaped_d[class_][resized_d >= 0.5] = 1

        for class_ in range(1, n_class):
            for depth_ in range(d):
                mask = reshaped_d[class_, :, :, depth_] == 1
                resized_hw = resize(
                    mask.astype(float),
                    shape[1:-1],
                    order=1,
                    mode="edge",
                    cval=0,
                    clip=True,
                    anti_aliasing=False,
                )
                reshaped[class_, :, :, depth_][resized_hw >= 0.5] = 1
    else:
        for class_ in range(1, n_class):
            mask = prediction[class_] == 1
            resized = resize(
                mask.astype(float),
                shape[1:],
                order=1,
                mode="edge",
                cval=0,
                clip=True,
                anti_aliasing=False,
            )
            reshaped[class_][resized >= 0.5] = 1

    return reshaped


class PreprocessAnisotropic(MapTransform):
    """
    This transform class takes NNUNet's preprocessing method for reference.
    That code is in:
    https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunet/preprocessing/preprocessing.py

    """

    def __init__(
        self,
        keys,
        clip_values,
        pixdim,
        normalize_values,
        model_mode,
    ) -> None:
        super().__init__(keys)
        self.keys = keys
        self.low = clip_values[0]
        self.high = clip_values[1]
        self.target_spacing = pixdim
        self.mean = normalize_values[0]
        self.std = normalize_values[1]
        self.training = False
        self.crop_foreg = CropForegroundd(keys=["image", "label"], source_key="image")
        self.normalize_intensity = NormalizeIntensity(nonzero=True, channel_wise=True)
        if model_mode in ["train"]:
            self.training = True

    def calculate_new_shape(self, spacing, shape):
        spacing_ratio = np.array(spacing) / np.array(self.target_spacing)
        new_shape = (spacing_ratio * np.array(shape)).astype(int).tolist()
        return new_shape

    def check_anisotrophy(self, spacing):
        def check(spacing):
            return np.max(spacing) / np.min(spacing) >= 3

        return check(spacing) or check(self.target_spacing)

    def __call__(self, data):
        # load data
        d = dict(data)
        image = d["image"]

        image_spacings = d["image_meta_dict"]["pixdim"][1:4].tolist()

        if "label" in self.keys:
            label = d["label"]
            label[label < 0] = 0

        if self.training:
            # only task 04 does not be impacted
            cropped_data = self.crop_foreg({"image": image, "label": label})
            image, label = cropped_data["image"], cropped_data["label"]
        else:
            d["original_shape"] = np.array(image.shape[1:])
            box_start, box_end = generate_spatial_bounding_box(image)
            image = SpatialCrop(roi_start=box_start, roi_end=box_end)(image)
            d["bbox"] = np.vstack([box_start, box_end])
            d["crop_shape"] = np.array(image.shape[1:])

        original_shape = image.shape[1:]
        # calculate shape
        resample_flag = False
        anisotrophy_flag = False

        image = image.numpy()
        if self.target_spacing != image_spacings:
            # resample
            resample_flag = True
            resample_shape = self.calculate_new_shape(image_spacings, original_shape)
            anisotrophy_flag = self.check_anisotrophy(image_spacings)
            image = resample_image(image, resample_shape, anisotrophy_flag)
            if self.training:
                label = resample_label(label, resample_shape, anisotrophy_flag)

        d["resample_flag"] = resample_flag
        d["anisotrophy_flag"] = anisotrophy_flag
        # clip image for CT dataset
        if self.low != 0 or self.high != 0:
            image = np.clip(image, self.low, self.high)
            image = (image - self.mean) / self.std
        else:
            image = self.normalize_intensity(image.copy())

        d["image"] = image

        if "label" in self.keys:
            d["label"] = label

        return d
