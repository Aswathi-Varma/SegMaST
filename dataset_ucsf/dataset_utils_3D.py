import os
import pickle
from collections import defaultdict, OrderedDict
from enum import Enum
from glob import glob
import shutil
import nibabel as nib
import numpy as np
from scipy.ndimage import label
import sys
class Modalities(Enum):
    FLAIR = 'flair'
    T1 = 't1'
    T2 = 't2'
    T1CE = 't1ce'


class Phase(Enum):
    TRAIN = 'train'
    VAL = 'val'
    TEST = 'test'


class Views(Enum):
    AXIAL = 0
    SAGITTAL = 1
    CORONAL = 2


class Mode(Enum):
    STATIC = 'static'
    LONGITUDINAL = 'longitudinal'


class Dataset(Enum):
    MSSEG = 'msseg'
    ISBI = 'isbi'
    INHOUSE = 'inhouse'


class Evaluate(Enum):
    TRAINING = 'training'
    TEST = 'test'

def load_preprocessed_files(root_dir, datalist, evaluate, base_path='data'):

    patients = datalist

    empty_slices = []
    non_positive_slices = []

    for patient in patients:
        empty_slices_patient , non_positive_slices_patient = [], []
        print(f'Processing patient {patient}')
        patient_path = os.path.join(root_dir, patient)

        with open(os.path.join(patient_path, 'empty_slices.pckl'), 'rb') as f:
            empty_slices_patient = pickle.load(f)
        with open(os.path.join(patient_path, 'non_positive_slices.pckl'), 'rb') as f:
            non_positive_slices_patient = pickle.load(f)

        empty_slices += empty_slices_patient
        non_positive_slices += non_positive_slices_patient

    return empty_slices, non_positive_slices

def retrieve_data_dir_paths_3D(data_dir, datalist, phase, preprocess, mode, view=None):
    all_zero_list, nonzero_list = [], []
    if preprocess:
        print('Preprocessing files...')
        all_zero_list, nonzero_list = preprocess_files_3D(data_dir, datalist, phase)
        print('Files preprocessed.')
        
        # save all_zero_list and nonzero_list
        if phase in ['train', 'val']:
            with open(os.path.join(data_dir, f'all_zero_list_{phase}.pckl'), 'wb') as f:
                pickle.dump(all_zero_list, f)
            with open(os.path.join(data_dir, f'nonzero_list_{phase}.pckl'), 'wb') as f:
                pickle.dump(nonzero_list, f)
    
    # load all_zero_list and nonzero_list
    if phase in ['train', 'val']:
        with open(os.path.join(data_dir, f'all_zero_list_{phase}.pckl'), 'rb') as f:
            all_zero_list = pickle.load(f)
        with open(os.path.join(data_dir, f'nonzero_list_{phase}.pckl'), 'rb') as f:
            nonzero_list = pickle.load(f)

    data_dir_paths = retrieve_paths_longitudinal3D(
        get_patient_paths3D(data_dir, datalist)
    ).items()
   
    data_dir_paths = OrderedDict(sorted(data_dir_paths))
    _data_dir_paths = []
    _data_dir_zero_paths = []
    _data_dir_nonzero_paths = []
    all_zero_patients = {}
    nonzero_patients = {}

    for key, value in data_dir_paths.items():
        if any(patient in value[1] for patient in all_zero_list):
            all_zero_patients[key] = value
        elif any(patient in value[1] for patient in nonzero_list):
            nonzero_patients[key] = value

    patient_keys = [key for key in data_dir_paths.keys()]
    all_zero_patient_keys = [key for key in all_zero_patients.keys()]
    nonzero_patient_keys = [key for key in nonzero_patients.keys()]

    if mode.value == 'longitudinal':
        # ---- THIS PART CHANGED ----
        if phase == 'val':
            # for validation: keep ONLY non-zero patients
            target_keys = nonzero_patient_keys
        else:
            # for train/test: keep all as before
            target_keys = patient_keys

        for patient in target_keys:
            _data_dir_paths.append(tuple(data_dir_paths[patient]))

        for patient in all_zero_patient_keys:
            _data_dir_zero_paths.append(all_zero_patients[patient])
        for patient in nonzero_patient_keys:
            _data_dir_nonzero_paths.append(nonzero_patients[patient])

    return _data_dir_paths, _data_dir_zero_paths, _data_dir_nonzero_paths


def create_folders(data, label, timestep_path, modality=None):

    if not os.path.exists(timestep_path):
        os.makedirs(timestep_path)

    #save npy files
    if modality is not None:
        np.save(os.path.join(timestep_path, f'img_{modality}.npy'), np.array(data, dtype=np.float32))
    else:
        np.save(os.path.join(timestep_path, 'img.npy'), np.array(data, dtype=np.float32))
    if label is not None:
        np.save(os.path.join(timestep_path, f'lbl_{modality}.npy'), np.array(label))

def postprocessing(mask_np, min_volume=27):
    """
    Removes all connected components from the binary mask with volume (number of voxels) < min_volume.
    
    Args:
        mask_np (numpy array): A 3D binary mask.
        min_volume (int): Minimum voxel count for a component to be retained.
        
    Returns:
        numpy array: Binary mask with small components removed.
    """
    labeled_mask, num_features = label(mask_np)

    for label_id in range(1, num_features + 1):
        if np.sum(labeled_mask == label_id) < min_volume:
            mask_np[labeled_mask == label_id] = 0  # Remove small components

    return mask_np

def  preprocess_files_3D(root_dir, datalist, phase, base_path='data3D'):
    patients = datalist
    all_zero_patients, nonzero_patients = [], []
    for patient in patients:
        print(f'Processing patient {patient}')
        patient_path = os.path.join(root_dir, patient)
        if os.path.exists(os.path.join(patient_path, base_path)):
            #continue
            shutil.rmtree(os.path.join(patient_path, base_path), ignore_errors=True)
        
        timepoints = ['time1', 'time2']

        for timestep in timepoints:
            data = [] 
            for modality in list(Modalities):
                _, value = modality.name, modality.value
                data_path = f'{patient_path}/{patient}_{timestep}_{value}.nii.gz'
                transformed_data = pad_to_largest_dimension(data_path)
                normalized_data = (transformed_data - np.min(transformed_data)) / (np.max(transformed_data) - np.min(transformed_data))

                data.append(normalized_data)
            # create folders and save images and labels
            create_folders(np.array(data), timestep_path = os.path.join(patient_path, base_path, str(timestep)), label = None)
            label_path = f'{patient_path}/{patient}_{timestep}_seg.nii.gz'
            if os.path.exists(label_path):
                transformed_labels = pad_to_largest_dimension(label_path, label=True)
            else:
                raise ValueError(f'Label file not found for {patient}_{timestep}')
            # Save label
            np.save(os.path.join(patient_path, base_path, str(timestep), 'label.npy'), np.array(transformed_labels, dtype=np.float32))

            label_diff_path = f'{patient_path}/{patient}_flair_subtraction_seg.nii.gz'
            if os.path.exists(label_diff_path):
                transformed_labels_diff = pad_to_largest_dimension(label_diff_path, label=True)
            else:
                transformed_labels_diff = np.zeros(transformed_labels.shape)
            # Save label
            np.save(os.path.join(patient_path, base_path, str(timestep), 'label_diff.npy'), np.array(transformed_labels_diff, dtype=np.float32))
            # Check if label_diff is all zeros
            if np.all(transformed_labels_diff == 0):
                all_zero_patients.append(f'{patient}/{base_path}/{timestep}')
            else:
                nonzero_patients.append(f'{patient}/{base_path}/{timestep}')
                
    return all_zero_patients, nonzero_patients


def get_padding(max_dim, dim):
    pad_before = (max_dim - dim) // 2
    pad_after = max_dim - dim - pad_before
    return (pad_before, pad_after)

def pad_to_largest_dimension(data_path, label = False, diff = False):
    # Load the NIfTI file
    data = nib.load(data_path).get_fdata()

    if label:
        data = data.astype(np.int32)  # Convert to int first
        if diff: 
            data = (data > 0).astype(np.int32)
        else:
            data = (data == 2).astype(np.int32)  # Set 2s to 1, rest to 0
    
    # # Get the dimensions of the data
    # x_dim, y_dim, z_dim = data.shape
    
    # # Find the largest dimension
    # max_dim = 240
    
    # # Calculate the padding required for each axis to center the data
    # x_pad_before = (max_dim - x_dim) // 2
    # x_pad_after = max_dim - x_dim - x_pad_before
    
    # y_pad_before = (max_dim - y_dim) // 2
    # y_pad_after = max_dim - y_dim - y_pad_before
    
    # z_pad_before = (max_dim - z_dim) // 2
    # z_pad_after = max_dim - z_dim - z_pad_before
    
    # # Pad the data to the largest dimension
    # padded_data = np.pad(data, 
    #                      ((x_pad_before, x_pad_after), 
    #                       (y_pad_before, y_pad_after), 
    #                       (z_pad_before, z_pad_after)), 
    #                      mode='constant', constant_values=0)
    
    return data

def crop_to_smallest_dimension(data_path):
    # Load the NIfTI file
    data = nib.load(data_path).get_fdata()
    
    # Get the dimensions of the data
    x_dim, y_dim, z_dim = data.shape
    
    # Find the minimum dimension
    #min_dim = min(x_dim, y_dim, z_dim)
    min_dim = 96
    
    # Calculate the cropping coordinates for each axis to center the crop
    x_start = (x_dim - min_dim) // 2
    y_start = (y_dim - min_dim) // 2
    z_start = (z_dim - min_dim) // 2
    
    x_end = x_start + min_dim
    y_end = y_start + min_dim
    z_end = z_start + min_dim
    
    # Crop the data to the smallest dimension
    cropped_data = data[x_start:x_end, y_start:y_end, z_start:z_end]
    
    return cropped_data

def transform_data(data_path):
    data = nib.load(data_path).get_fdata()
    
    x_dim, y_dim, z_dim = data.shape
   # downsampled_data = zoom(data, (0.5, 0.5, 0.5), order=1)
    
    x_dim, y_dim, z_dim = data.shape
    max_dim = max(x_dim, y_dim, z_dim)
    
    x_pad = get_padding(max_dim, x_dim)
    y_pad = get_padding(max_dim, y_dim)
    z_pad = get_padding(max_dim, z_dim)
    
    padded_data = np.pad(data, (x_pad, y_pad, z_pad), 'constant')
    
    return padded_data


def retrieve_paths_static(patient_paths):
    data_dir_paths = defaultdict(list)
    for patient_path in patient_paths:
        if not os.path.isdir(patient_path):
            continue
        patient = patient_path.split(os.sep)[-2]
        for timestep in filter(lambda x: os.path.isdir(os.path.join(patient_path, x)), os.listdir(patient_path)):
            timestep_path = os.path.join(patient_path, timestep)
            for axis in filter(lambda x: os.path.isdir(os.path.join(timestep_path, x)), os.listdir(timestep_path)):
                axis_path = os.path.join(timestep_path, axis)
                slice_paths = filter(lambda x: os.path.isdir(x), map(lambda x: os.path.join(axis_path, x), os.listdir(axis_path)))
                data_dir_paths[patient] += slice_paths

    return data_dir_paths

def retrieve_paths_static3D(patient_paths):
    data_dir_paths = defaultdict(list)
    for patient_path in patient_paths:
        if not os.path.isdir(patient_path):
            continue
        patient = patient_path.split(os.sep)[-2]
        for timestep in filter(lambda x: os.path.isdir(os.path.join(patient_path, x)), os.listdir(patient_path)):
            timestep_path = os.path.join(patient_path, timestep)
            data_dir_paths[patient].append(timestep_path)

    return data_dir_paths

# def retrieve_paths_longitudinal3D(patient_paths):
#     data_dir_paths = defaultdict(list)
    
#     for patient_path in patient_paths:
#         if not os.path.isdir(patient_path):
#             continue
        
#         patient = patient_path.split(os.sep)[-2]
#         timepoints = [tp for tp in os.listdir(patient_path) if os.path.isdir(os.path.join(patient_path, tp)) and tp.startswith('T')]
#         timepoints.sort()  # Ensure timepoints are in order
        
#         full_timepoint_paths = [os.path.join(patient_path, tp) for tp in timepoints]

#         if len(full_timepoint_paths) == 4:
#             data_dir_paths[patient] += full_timepoint_paths 
#         elif len(full_timepoint_paths) == 3:
#             data_dir_paths[patient] += full_timepoint_paths + [full_timepoint_paths[-1]]
#         elif len(full_timepoint_paths) == 2:
#             data_dir_paths[patient] += full_timepoint_paths + [full_timepoint_paths[-1]] * 2
#         elif len(full_timepoint_paths) == 1:
#             data_dir_paths[patient] += full_timepoint_paths * 4

#     return data_dir_paths

def retrieve_paths_longitudinal3D(patient_paths):
    data_dir_paths = {}

    for patient_path in patient_paths:
        if not os.path.isdir(patient_path):
            continue

        patient = patient_path.split(os.sep)[-2]
        # Get sorted list of timepoints
        timepoints = sorted(filter(lambda x: os.path.isdir(os.path.join(patient_path, x)), os.listdir(patient_path)))
        full_timepoint_paths = [os.path.join(patient_path, tp) for tp in timepoints]

        if len(full_timepoint_paths) >= 2:
            for i in range(len(full_timepoint_paths) - 1):  # Only up to the second-to-last timepoint
                pair_key = f"{patient}_T{i+1}_T{i+2}"
                data_dir_paths[pair_key] = (full_timepoint_paths[i], full_timepoint_paths[i+1])

    return data_dir_paths

def retrieve_paths_longitudinal(patient_paths):
    data_dir_paths = defaultdict(list)
    for patient_path in patient_paths:
        if not os.path.isdir(patient_path):
            continue
        patient = patient_path.split(os.sep)[-2]
        baseline_timepoint = ['0']
        follow_up_timepoint = ['1']
        #for timestep_x in sorted(filter(lambda x: os.path.isdir(os.path.join(patient_path, x)), os.listdir(patient_path))):
        for timestep_x in baseline_timepoint:
            x_timestep = defaultdict(list)
            timestep_x_int = int(timestep_x)
            timestep_x_path = os.path.join(patient_path, timestep_x)
            for axis in sorted(filter(lambda x: os.path.isdir(os.path.join(timestep_x_path, x)), os.listdir(timestep_x_path))):
                axis_path = os.path.join(timestep_x_path, axis)
                slice_paths = sorted(filter(lambda x: os.path.isdir(x), map(lambda x: os.path.join(axis_path, x), os.listdir(axis_path))))
                x_timestep[axis] = slice_paths

            #for timestep_x_ref in sorted(filter(lambda x: os.path.isdir(os.path.join(patient_path, x)), os.listdir(patient_path))):
            for timestep_x_ref in follow_up_timepoint:
                x_ref_timestep = defaultdict(list)
                timestep_x_ref_int = int(timestep_x_ref)
                timestep_x_ref_path = os.path.join(patient_path, timestep_x_ref)
                for axis in sorted(filter(lambda x: os.path.isdir(os.path.join(timestep_x_ref_path, x)), os.listdir(timestep_x_ref_path))):
                    axis_path = os.path.join(timestep_x_ref_path, axis)
                    slice_paths = sorted(filter(lambda x: os.path.isdir(x), map(lambda x: os.path.join(axis_path, x), os.listdir(axis_path))))
                    x_ref_timestep[axis] = slice_paths

                    if timestep_x_int != timestep_x_ref_int:
                        data_dir_paths[patient] += zip(x_ref_timestep[axis], x_timestep[axis])

    return data_dir_paths

def get_patient_paths3D(data_dir, datalist):

    patient_paths = list(map(lambda patient: os.path.join(patient, 'data3D'), filter(lambda name: os.path.basename(name) in datalist, glob(os.path.join(data_dir, '*')))))
                        
    return patient_paths


def retrieve_filtered_data_dir_paths(root_dir, phase, data_dir_paths, empty_slices, non_positive_slices, mode, val_patients, view: Views = None):

    data_dir_path = os.path.join(root_dir, f'data_dir_{mode.value}_{phase}_{val_patients}{f"_{view.name}" if view else ""}.pckl')
    print(f'Elements in data_dir_paths before filtering empty slices: {len(data_dir_paths)}')
    if mode == Mode.STATIC:
        data_dir_paths = [x for x in data_dir_paths if x not in set(empty_slices + non_positive_slices)]
    else:
        data_dir_paths = [(x_ref, x) for x_ref, x in data_dir_paths if x not in set(empty_slices + non_positive_slices)]

    print(f'Elements in data_dir_paths after filtering empty slices: {len(data_dir_paths)}')
    pickle.dump(data_dir_paths, open(data_dir_path, 'wb'))

    return data_dir_paths
