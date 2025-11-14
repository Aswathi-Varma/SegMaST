import os
import pickle
from collections import defaultdict, OrderedDict
from enum import Enum
from glob import glob
import shutil
import h5py
import nibabel as nib
import numpy as np
import scipy
import random
import sys
def save_nifti(data, affine, path):
    nib.save(nib.Nifti1Image(data, affine), path)


class Modalities(Enum):
    FLAIR = 'F2'
    T1 = 'T1'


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

def remove_random_samples(non_zero_slices, percentage=5):
    # Calculate the number of items to remove from each list
    num_to_remove_non_positive = max(1, int(len(non_zero_slices) * (percentage / 100)))
    
    # Sample items to remove
    remove_from_non_positive = random.sample(non_zero_slices, num_to_remove_non_positive)
    
    # Remove sampled items from the original lists
    non_zero_slices = [item for item in non_zero_slices if item not in remove_from_non_positive]
    
    return non_zero_slices

def retrieve_data_dir_paths(data_dir, datalist, phase, preprocess, mode = Mode.LONGITUDINAL, view=None, fold=None):
    non_zero_slices = None
    non_zero_diff_slices = None
    zero_data_slices = None
    fully_non_zero_pairs, additional_pairs = None, None
    #get first 5 elements of datalist
    print(f'Length of datalist: {len(datalist)}')
    if preprocess:
        print('Preprocessing files...')
        zero_data_slices, non_zero_slices, non_zero_diff_slices = preprocess_files(data_dir, datalist, phase)
        print('Files preprocessed.')
    if mode == Mode.LONGITUDINAL:
        data_dir_paths = retrieve_paths_longitudinal(get_patient_paths(data_dir, datalist, phase)).items()
    else:
        data_dir_paths = retrieve_paths_static(get_patient_paths(data_dir, datalist, phase)).items()
    data_dir_paths = OrderedDict(sorted(data_dir_paths))
    _data_dir_paths = []
    patient_keys = [key for key in data_dir_paths.keys()]

    for patient in patient_keys:
            _data_dir_paths += data_dir_paths[patient]
    
    if phase == 'train' or phase == 'val':
        _data_dir_paths, fully_non_zero_pairs, additional_pairs = retrieve_filtered_data_dir_paths(data_dir, phase, _data_dir_paths, zero_data_slices, non_zero_slices, non_zero_diff_slices,
                                                           mode, view, fold)

    return _data_dir_paths, fully_non_zero_pairs, additional_pairs

def balance_non_zero_pairs(phase, data_dir_paths, non_zero_xref, non_zero_x, root_dir, fold):
    ratio = 2
    percentage_from_both_zero = 0.05
    additional_pairs = []
    # Step 1: Categorize pairs
    fully_non_zero_pairs = [
        (xref, x) for xref, x in data_dir_paths if xref in non_zero_xref and x in non_zero_x
    ]
    partially_non_zero_xref_pairs = [
        (xref, x) for xref, x in data_dir_paths if xref in non_zero_xref and x not in non_zero_x
    ]
    partially_non_zero_x_pairs = [
        (xref, x) for xref, x in data_dir_paths if x not in non_zero_xref and x in non_zero_x
    ]
    fully_zero_pairs = [
        (xref, x) for xref, x in data_dir_paths if xref not in non_zero_xref and x not in non_zero_x
    ]

    print(f"Fully non-zero pairs: {len(fully_non_zero_pairs)}")
    print(f"Partially non-zero (xref) pairs: {len(partially_non_zero_xref_pairs)}")
    print(f"Partially non-zero (x) pairs: {len(partially_non_zero_x_pairs)}")
    print(f"Fully zero pairs: {len(fully_zero_pairs)}")

    # Adjust counts if phase is 'val'
    if phase == "val":
        fully_non_zero_pairs = fully_non_zero_pairs[: len(fully_non_zero_pairs) // 2]
        partially_non_zero_xref_pairs = partially_non_zero_xref_pairs[: len(partially_non_zero_xref_pairs) // 2]
        partially_non_zero_x_pairs = partially_non_zero_x_pairs[: len(partially_non_zero_x_pairs) // 2]
        fully_zero_pairs = fully_zero_pairs[: len(fully_zero_pairs) // 2]

        print("Validation Phase - Adjusted counts:")
        print(f"Fully non-zero pairs: {len(fully_non_zero_pairs)}")
        print(f"Partially non-zero (xref) pairs: {len(partially_non_zero_xref_pairs)}")
        print(f"Partially non-zero (x) pairs: {len(partially_non_zero_x_pairs)}")
        print(f"Fully zero pairs: {len(fully_zero_pairs)}")

    # Step 2: Include all fully_non_zero_pairs
    selected_pairs = fully_non_zero_pairs[:]

    # Step 3: Calculate target count and add partially_non_zero_xref_pairs
    target_count = ratio * len(selected_pairs)
    print(f"Target count: {target_count}")

    remaining_needed = target_count - len(selected_pairs)

    if remaining_needed > 0:
        # Define a percentage for pairs from fully_zero_pairs
        num_from_fully_zero = int(percentage_from_both_zero * remaining_needed)
        num_from_fully_zero = min(num_from_fully_zero, len(fully_zero_pairs))  # Cap at available fully_zero_pairs

        # Calculate the remaining pairs needed from partially_non_zero_xref_pairs
        num_from_xref = remaining_needed - num_from_fully_zero
        num_from_xref = min(num_from_xref, len(partially_non_zero_xref_pairs))  # Cap at available xref pairs

        # Randomly sample pairs
        additional_xref_pairs = random.sample(partially_non_zero_xref_pairs, num_from_xref)
        additional_zero_pairs = random.sample(fully_zero_pairs, num_from_fully_zero)

        # Extend the remaining with selected pairs
        additional_pairs = additional_xref_pairs + additional_zero_pairs

        print(f"Additional pairs: {len(additional_pairs)}")

    return fully_non_zero_pairs, additional_pairs



def preprocess_files(root_dir, datalist, phase, base_path='data', fold=None):
    patients = datalist
    non_zero_slices = []
    non_zero_diff_slices = []
    zero_data_slices = []
    i_patients = len(patients) + 1
    for patient in patients:
        print(f'Processing patient {patient}')
        patient_path = os.path.join(root_dir, patient)
        if os.path.exists(os.path.join(patient_path, base_path)):
            # delete old data
            #shutil.rmtree(os.path.join(patient_path, base_path), ignore_errors=True)
            #continue
            print(f'Patient {patient} already preprocessed, skipping...')

        timepoints = [tp for tp in os.listdir(patient_path) if os.path.isdir(os.path.join(patient_path, tp)) and tp.startswith('T')]
        timepoints.sort()

        for timestep in timepoints:
            for modality in list(Modalities):
                mod, value = modality.name, modality.value
                data_path = f'{patient_path}/{timestep}/{patient}_{timestep}_{value}.nii.gz'
                if not os.path.exists(data_path):
                    shutil.rmtree(os.path.join(patient_path, base_path), ignore_errors=True)
                    #continue
                transformed_data = pad_to_largest_dimension(data_path)
                transformed_data = (transformed_data - np.min(transformed_data)) / (np.max(transformed_data) - np.min(transformed_data))
                label_path = f'{patient_path}/{timestep}/{patient}_{timestep}_MASK.nii.gz'
                rotated_labels = pad_to_largest_dimension(label_path, label=True)

                label_diff_path = f'{patient_path}/{timestep}/{patient}_{timestep}_MASK-DIFF.nii.gz'
                if os.path.exists(label_diff_path):
                    rotated_labels_diff = pad_to_largest_dimension(label_diff_path, label=True)
                else:
                    rotated_labels_diff = np.zeros(transformed_data.shape)

                # create slices through all views
                temp_zero_data, temp_non_zero_slices, temp_non_zero_diff_slices = create_slices(transformed_data, rotated_labels, rotated_labels_diff,
                                                                                os.path.join(patient_path, base_path, str(timestep)), value)
                
            print(f'Patient {patient} - Timepoint {timestep} - Non-zero slices: {len(temp_non_zero_slices)} - Non-zero diff slices: {len(temp_non_zero_diff_slices)} - Zero data slices: {len(temp_zero_data)}')
            sys.stdout.flush()
            non_zero_slices += temp_non_zero_slices
            non_zero_diff_slices += temp_non_zero_diff_slices
            zero_data_slices += temp_zero_data

        i_patients += 1

    print(f'Non-zero slices: {len(non_zero_slices)} - Non-zero diff slices: {len(non_zero_diff_slices)} - Zero data slices: {len(zero_data_slices)}')
    sys.stdout.flush()

    return zero_data_slices, non_zero_slices, non_zero_diff_slices

def pad_to_largest_dimension(data_path, label=False):
    # Load the NIfTI file
    data = nib.load(data_path).get_fdata()

    #binarize the data
    if label:
        data[data > 0] = 1
        
    # # Get the dimensions of the data
    # x_dim, y_dim, z_dim = data.shape
    
    # # Find the largest dimension
    # # max_dim = max(x_dim, y_dim, z_dim)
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

    rotated_data = scipy.ndimage.rotate(scipy.ndimage.rotate(data, 90, axes=(1, 2), order=0), -90, axes=(0, 1), order=0)
    
    return rotated_data

def resize_image(data_path, target_size=(176, 224, 176)):
    # Load the NIfTI file
    data = nib.load(data_path).get_fdata()
    x_target, y_target, z_target = target_size
    # Pad y dimension to match target size
    x_dim, y_dim, z_dim = data.shape
    pad_y = y_target - y_dim

    data = np.pad(data, ((0, 0), (pad_y//2, pad_y//2), (0, 0)), mode='constant')

    # Crop x and z dimensions to match target size
    x_start = (x_dim - x_target) // 2
    z_start = (z_dim - z_target) // 2

    x_end = x_start + x_target
    z_end = z_start + z_target

    cropped_data = data[x_start:x_end, :, z_start:z_end]

    return cropped_data


def get_padding(max_dim, current_dim):
    diff = max_dim - current_dim
    pad = diff // 2
    if diff % 2 == 0:
        return pad, pad
    else:
        return pad, pad + 1


def create_slices(data, label, label_diff, timestep_path, modality):
    #empty_slices = []
    non_zero_slices = []
    non_zero_diff_slices = []
    zero_data = []
    for view in list(Views):
        name, axis = view.name, view.value
        temp_data = np.moveaxis(data, axis, 0)
        temp_labels = np.moveaxis(label, axis, 0)
        temp_labels_diff = np.moveaxis(label_diff, axis, 0)

        for i, data_slice in enumerate(zip(temp_data)):
            path = os.path.join(timestep_path, str(axis), f'{i:03}')
            full_path = os.path.join(path, f'{modality}.h5')
        
            if i == 0:
                min_val = np.sum(data_slice)
            
            if np.sum(data_slice) <= min_val:
                zero_data.append(path)
            
            label_slice = temp_labels[i]
            if np.sum(label_slice) > 0: 
                non_zero_slices.append(path)

            label_diff_slice = temp_labels_diff[i]
            if np.sum(label_diff_slice) > 0:
                non_zero_diff_slices.append(path)
        
            # while not os.path.exists(full_path):  # sometimes file is not created correctly => Just redo until it exists
            #     if not os.path.exists(path):
            #         os.makedirs(path)
            #     with h5py.File(full_path, 'w') as data_file:
            #         data_file.create_dataset('data', data=data_slice, dtype='f')
            #         data_file.create_dataset('label', data=label_slice, dtype='i')
            #         data_file.create_dataset('label_diff', data=label_diff_slice, dtype='i')

    return zero_data, non_zero_slices, non_zero_diff_slices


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


def retrieve_paths_longitudinal(patient_paths):
    data_dir_paths = defaultdict(list)
    for patient_path in patient_paths:
        if not os.path.isdir(patient_path):
            continue
        patient = patient_path.split(os.sep)[-2]
        # Get sorted list of timepoints
        timepoints = sorted(filter(lambda x: os.path.isdir(os.path.join(patient_path, x)), os.listdir(patient_path)))

        for i, timestep_x in enumerate(timepoints[:-1]):  # Stop at the second-to-last timepoint
            x_timestep = defaultdict(list)
            timestep_x_path = os.path.join(patient_path, timestep_x)
            
            for axis in sorted(filter(lambda x: os.path.isdir(os.path.join(timestep_x_path, x)), os.listdir(timestep_x_path))):
                axis_path = os.path.join(timestep_x_path, axis)
                slice_paths = sorted(filter(lambda x: os.path.isdir(x), map(lambda x: os.path.join(axis_path, x), os.listdir(axis_path))))
                x_timestep[axis] = slice_paths

            # Only consider the next timepoint
            timestep_x_ref = timepoints[i + 1]
            x_ref_timestep = defaultdict(list)
            timestep_x_ref_path = os.path.join(patient_path, timestep_x_ref)
            
            for axis in sorted(filter(lambda x: os.path.isdir(os.path.join(timestep_x_ref_path, x)), os.listdir(timestep_x_ref_path))):
                axis_path = os.path.join(timestep_x_ref_path, axis)
                slice_paths = sorted(filter(lambda x: os.path.isdir(x), map(lambda x: os.path.join(axis_path, x), os.listdir(axis_path))))
                x_ref_timestep[axis] = slice_paths

                # Combine slice paths for the current timepoint pair
                data_dir_paths[patient] += zip(x_timestep[axis], x_ref_timestep[axis])

    return data_dir_paths



def get_patient_paths(data_dir, datalist, phase):
    
    patient_paths = list(map(lambda patient: os.path.join(patient, 'data'), filter(lambda name: os.path.basename(name) in datalist, glob(os.path.join(data_dir, '*')))))
     
    return patient_paths

def retrieve_filtered_data_dir_paths(root_dir, phase, data_dir_paths, zero_data_slices, non_zero_slices, non_zero_diff_slices, mode, view: Views = None, fold=None):
    non_zero_slices_path = os.path.join(root_dir, f'non_zero_slices_{phase}_{fold}.pckl')
    non_zero_diff_slices_path = os.path.join(root_dir, f'non_zero_diff_slices_{phase}_{fold}.pckl')

    fully_non_zero_pairs_path = os.path.join(root_dir, f'fully_non_zero_pairs_{phase}_{fold}.pckl')
    additional_pairs_path = os.path.join(root_dir, f'additional_pairs_{phase}_{fold}.pckl')

    if non_zero_slices:
        pickle.dump(non_zero_slices, open(non_zero_slices_path, 'wb'))

    if non_zero_diff_slices:
        pickle.dump(non_zero_diff_slices, open(non_zero_diff_slices_path, 'wb'))

    data_dir_path = os.path.join(root_dir, f'data_dir_{mode.value}_{phase}_{f"_{view.name}" if view else ""}_{fold}.pckl')
    if os.path.exists(fully_non_zero_pairs_path) and os.path.exists(additional_pairs_path):
        # means it has been preprocessed before -> directly load data_dir_paths
        fully_non_zero_pairs = pickle.load(open(fully_non_zero_pairs_path, 'rb'))
        additional_pairs = pickle.load(open(additional_pairs_path, 'rb'))
        if phase == "val":
                data_dir_paths = fully_non_zero_pairs
        else:
                data_dir_paths = fully_non_zero_pairs + additional_pairs

        print(f'Elements in data_dir_paths: {len(data_dir_paths)}')
    else:
        if not non_zero_slices:
            non_zero_slices = pickle.load(open(non_zero_slices_path, 'rb'))
        if not non_zero_diff_slices:
            non_zero_diff_slices = pickle.load(open(non_zero_diff_slices_path, 'rb'))
        print(f'Elements in data_dir_paths before filtering empty slices: {len(data_dir_paths)}')
        if mode == Mode.STATIC:
            data_dir_paths = [x for x in data_dir_paths if x not in set( non_zero_slices)]
        else:
            fully_non_zero_pairs, additional_pairs = balance_non_zero_pairs(phase, data_dir_paths, non_zero_slices, non_zero_diff_slices, root_dir, fold)
            if phase == "val":
                data_dir_paths = fully_non_zero_pairs
            else:
                data_dir_paths = fully_non_zero_pairs + additional_pairs

        
        print(f'Elements in data_dir_paths after filtering empty slices: {len(data_dir_paths)}')
        pickle.dump(data_dir_paths, open(data_dir_path, 'wb'))
        pickle.dump(fully_non_zero_pairs, open(fully_non_zero_pairs_path, 'wb'))
        pickle.dump(additional_pairs, open(additional_pairs_path, 'wb'))

    return data_dir_paths, fully_non_zero_pairs, additional_pairs
