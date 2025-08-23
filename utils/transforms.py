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
from torchvision import transforms
import numpy as np
from monai.transforms import (
    CastToTyped,
    Compose,
    CropForegroundd,
    ScaleIntensityRanged,
    NormalizeIntensityd,
    RandRotate90d,
    NormalizeIntensity,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandScaleIntensityd,
    RandZoomd,
    SpatialCrop,
    EnsureTyped,
    RandCropByPosNegLabeld,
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

def random_rot_flip(image_1, image_2, label_1, label_2):
    k = np.random.randint(0, 4)
    axis = np.random.randint(1, 3)  # Since C is the first dim, flip along (H, W, D) only

    # Rotate and flip each channel independently
    image_1 = np.stack([np.rot90(img, k, axes=(1, 2)) for img in image_1], axis=0)
    image_2 = np.stack([np.rot90(img, k, axes=(1, 2)) for img in image_2], axis=0)
    label_1 = np.stack([np.rot90(lbl, k, axes=(1, 2)) for lbl in label_1], axis=0)
    label_2 = np.stack([np.rot90(lbl, k, axes=(1, 2)) for lbl in label_2], axis=0)

    image_1 = np.flip(image_1, axis=axis).copy()
    image_2 = np.flip(image_2, axis=axis).copy()
    label_1 = np.flip(label_1, axis=axis).copy()
    label_2 = np.flip(label_2, axis=axis).copy()

    return image_1, image_2, label_1, label_2

def random_rotate(image_1, image_2, label_1, label_2):
    angle = np.random.randint(-20, 20)

    # Rotate each channel separately
    image_1 = np.stack([ndimage.rotate(img, angle, order=0, reshape=False) for img in image_1], axis=0)
    image_2 = np.stack([ndimage.rotate(img, angle, order=0, reshape=False) for img in image_2], axis=0)
    label_1 = np.stack([ndimage.rotate(lbl, angle, order=0, reshape=False) for lbl in label_1], axis=0)
    label_2 = np.stack([ndimage.rotate(lbl, angle, order=0, reshape=False) for lbl in label_2], axis=0)

    return image_1, image_2, label_1, label_2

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

class WeightCrop(object):
    """
    Crop randomly the image and label in a sample while preserving the channel dimension.

    Args:
        output_size (tuple): Desired output size (C, H, W, D).
    """

    def __init__(self, output_size):
        self.output_size = output_size  # (C, H, W, D)

    def __call__(self, sample):
        image_1, image_2, label_1, label_2 = sample['image_1'], sample['image_2'], sample['label_1'], sample['label_2']

        # Extract dimensions
        C, H, W, D = image_1.shape
        out_C, out_H, out_W, out_D = self.output_size
 
        assert C == out_C, "Channel dimension must remain unchanged."

        # Pad if necessary
        if H < out_H or W < out_W or D < out_D:
            pad_h = max((out_H - H) // 2 + 3, 0)
            pad_w = max((out_W - W) // 2 + 3, 0)
            pad_d = max((out_D - D) // 2 + 3, 0)
            
            pad_width = [(0, 0), (pad_h, pad_h), (pad_w, pad_w), (pad_d, pad_d)]  # Keep C unchanged
            
            image_1 = np.pad(image_1, pad_width, mode='constant', constant_values=0)
            image_2 = np.pad(image_2, pad_width, mode='constant', constant_values=0)
            label_1 = np.pad(label_1, pad_width, mode='constant', constant_values=0)  
            label_2 = np.pad(label_2, pad_width, mode='constant', constant_values=0)

        # Get updated shape after padding
        _, H, W, D = image_1.shape
        
        if label_2.sum() > 0:  # If label_2 contains lesions
            mask = np.nonzero(label_2)  # Find the coordinates of label_2 lesions
            num_label_pixel = mask[1].shape[0]  # Channel-independent nonzero count
            center_index = np.random.randint(0, num_label_pixel)
            center_x, center_y, center_z = mask[1][center_index], mask[2][center_index], mask[3][center_index]

            w1 = np.random.randint(-10, 10) + out_H // 2
            h1 = np.random.randint(-10, 10) + out_W // 2
            d1 = np.random.randint(-10, 10) + out_D // 2

            minx = max(center_x - w1, 0)
            miny = max(center_y - h1, 0)
            minz = max(center_z - d1, 0)
            maxx = min(minx + out_H, H)
            maxy = min(miny + out_W, W)
            maxz = min(minz + out_D, D)

            minx, maxx = maxx - out_H, maxx
            miny, maxy = maxy - out_W, maxy
            minz, maxz = maxz - out_D, maxz

        else:  # If label_2 does not contain lesions, crop around label_1 lesions
            mask = np.nonzero(label_1)  # Find the coordinates of label_1 lesions
            num_label_pixel = mask[1].shape[0]  # Channel-independent nonzero count
            center_index = np.random.randint(0, num_label_pixel)
            center_x, center_y, center_z = mask[1][center_index], mask[2][center_index], mask[3][center_index]

            w1 = np.random.randint(-10, 10) + out_H // 2
            h1 = np.random.randint(-10, 10) + out_W // 2
            d1 = np.random.randint(-10, 10) + out_D // 2

            minx = max(center_x - w1, 0)
            miny = max(center_y - h1, 0)
            minz = max(center_z - d1, 0)
            maxx = min(minx + out_H, H)
            maxy = min(miny + out_W, W)
            maxz = min(minz + out_D, D)

            minx, maxx = maxx - out_H, maxx
            miny, maxy = maxy - out_W, maxy
            minz, maxz = maxz - out_D, maxz

        # Apply cropping
        image_1 = image_1[:, minx:maxx, miny:maxy, minz:maxz]
        image_2 = image_2[:, minx:maxx, miny:maxy, minz:maxz]
        label_1 = label_1[:, minx:maxx, miny:maxy, minz:maxz]
        label_2 = label_2[:, minx:maxx, miny:maxy, minz:maxz]

        # Return the cropped sample
        return {'image_1': image_1, 'image_2': image_2, 'label_1': label_1, 'label_2': label_2}


class RandomRotFlip(object):
    """
    Crop randomly flip the dataset in a sample
    """

    def __call__(self, sample):
        image_1, image_2, label_1, label_2 = sample['image_1'], sample['image_2'], sample['label_1'], sample['label_2']
        image_1, image_2, label_1, label_2 = random_rot_flip(image_1, image_2, label_1, label_2)

        return {'image_1': image_1, 'image_2': image_2, 'label_1': label_1, 'label_2': label_2}

class RandomRot(object):
    """
    Crop randomly flip the dataset in a sample
    """

    def __call__(self, sample):
        image_1, image_2, label_1, label_2 = sample['image_1'], sample['image_2'], sample['label_1'], sample['label_2']
        image_1, image_2, label_1, label_2 = random_rotate(image_1, image_2, label_1, label_2)

        return {'image_1': image_1, 'image_2': image_2, 'label_1': label_1, 'label_2': label_2}

class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        image_1, image_2, label_1, label_2 = sample['image_1'], sample['image_2'], sample['label_1'], sample['label_2']
        
        return {'image_1': torch.from_numpy(image_1).float(), 'image_2': torch.from_numpy(image_2).float(), 'label_1': torch.from_numpy(label_1).long(), 'label_2': torch.from_numpy(label_2).long()}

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


def get_transforms_coact(mode, patch_size):
    if mode == "train":
        transform =transforms.Compose(
            [RandomRotFlip(), RandomRot(), WeightCrop(patch_size), ToTensor()]
        )
    elif mode == "val":
        transform = transforms.Compose(
            [WeightCrop(patch_size)]
        )
    else:
        transform = None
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
        # if label_sum == 0:
        #     print(f"Warning: label_sum is zero for {self.label_key}. Using reduced samples.")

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

def get_task_transformsn(mode):
    # 1. spatial transforms
    if mode == "train":
    
        other_transforms = [
            
            # ConditionalRandCropByPosNegLabeld(
            #     keys=["image", "label"],
            #     label_key='label',
            #     image_key='image',
            #     spatial_size=(96, 96, 96),
            #     pos=1.0,
            #     neg=0.0,
            #     num_samples=4,
            #     reduced_samples_if_empty=1
            # ),
            RandZoomd(
                keys=["image", "label"],
                min_zoom=0.9,
                max_zoom=1.2,
                mode=("trilinear", "nearest"),  # Nearest for segmentation mask
                align_corners=(True, None),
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
            RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.3),
            RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.3),
            ScaleIntensityRanged(keys=["image"], a_min=-1, a_max=1, b_min=0.0, b_max=1.0, clip=True),
            NormalizeIntensityd(keys=["image"], subtrahend=0.5, divisor=0.5),
            RandRotate90d(keys=["image", "label"], prob=0.3, max_k=3),
            CastToTyped(keys=["image", "label"], dtype=(np.float32, np.float32)),
            EnsureTyped(keys=["image", "label"]),
        ]
    elif mode == "val":
        other_transforms = [
            CastToTyped(keys=["image", "label"], dtype=(np.float32, np.float32)),
            EnsureTyped(keys=["image", "label"]),
        ]
    else:
        other_transforms = [
            CastToTyped(keys=["image", "label"], dtype=(np.float32, np.float32)),
            EnsureTyped(keys=["image", "label"]),
        ]

    return Compose(other_transforms)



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
