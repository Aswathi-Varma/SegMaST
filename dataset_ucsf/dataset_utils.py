import os
import pickle
from collections import defaultdict, OrderedDict
from enum import Enum
from glob import glob
import shutil
import h5py
import nibabel as nib
import numpy as np
import sys
import random
import scipy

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
    UCSF = 'isbi'


class Evaluate(Enum):
    TRAINING = 'training'
    TEST = 'test'


def retrieve_data_dir_paths(data_dir, datalist, phase, preprocess, mode = Mode.LONGITUDINAL, view=None, fold=0):
    non_zero_slices = None
    non_zero_diff_slices = None
    fully_non_zero_pairs, additional_pairs = None, None
    #get first 5 elements of datalist
    print(f'Length of datalist: {len(datalist)}')
    if preprocess:
        print('Preprocessing files...')
        non_zero_slices, non_zero_diff_slices = preprocess_files(data_dir, datalist, phase)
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
    print(f'Phase: {phase} - Total number of data paths before filtering: {len(_data_dir_paths)}')
    if phase == 'train' or phase == 'val':
        _data_dir_paths, fully_non_zero_pairs, additional_pairs = retrieve_filtered_data_dir_paths(data_dir, phase, _data_dir_paths, non_zero_slices, non_zero_diff_slices,
                                                           mode, view, fold)

    return _data_dir_paths, fully_non_zero_pairs, additional_pairs


def safe_minmax_norm(vol):
    """Safe min-max normalization to [0, 1] that never produces NaNs."""
    vmin = np.min(vol)
    vmax = np.max(vol)
    if vmax == vmin:
        # constant volume → return zeros
        return np.zeros_like(vol, dtype=np.float32)
    return (vol - vmin) / (vmax - vmin)


def preprocess_files(root_dir, datalist, phase, base_path='data'):
    patients = datalist
    non_zero_slices = []
    non_zero_diff_slices = []
    zero_data_slices = []
    i_patients = len(patients) + 1

    for patient in patients:
        print(f'Processing patient {patient}')
        patient_path = os.path.join(root_dir, patient)
        
        if os.path.exists(os.path.join(patient_path, base_path)):
            # If you really want to skip already processed patients, uncomment:
            shutil.rmtree(os.path.join(patient_path, base_path))
            print(f'Re-processing patient {patient}, cleaning existing data folder.')
            
        for modality in list(Modalities):
            _, mod = modality.name, modality.value
            timepoints = ['time1', 'time2']

            for timestep in timepoints:
                data_path = f'{patient_path}/{patient}_{timestep}_{mod}.nii.gz'

                if not os.path.exists(data_path):
                    # If one modality/timepoint is missing, clean its data folder and skip
                    shutil.rmtree(os.path.join(patient_path, base_path), ignore_errors=True)
                    print(f'  Missing data for {data_path}, skipping this timepoint/modality.')
                    
                    continue

                # Load and pad image
                transformed_data = pad_to_largest_dimension(data_path, label=False)

                # 🔹 Safe normalization here (no NaNs, no div-by-zero)
                normalized_data = safe_minmax_norm(transformed_data)

                # Labels for this timepoint
                label_path = f'{patient_path}/{patient}_{timestep}_seg.nii.gz'
                if os.path.exists(label_path):
                    rotated_labels = pad_to_largest_dimension(label_path, label=True)
                else:
                    rotated_labels = np.zeros(normalized_data.shape, dtype=np.uint8)

                label_diff_path = f'{patient_path}/{patient}_flair_subtraction_seg.nii.gz'
                if os.path.exists(label_diff_path):
                    rotated_labels_diff = pad_to_largest_dimension(label_diff_path, label=True, diff=True)
                else:
                    rotated_labels_diff = np.zeros(transformed_data.shape, dtype=np.uint8)

                # Create slices through all views for this modality & timepoint
                temp_zero_data, temp_non_zero_slices, temp_non_zero_diff_slices = create_slices(
                    normalized_data,
                    rotated_labels,
                    rotated_labels_diff,
                    os.path.join(patient_path, base_path, str(timestep)),
                    mod
                )

                print(
                    f'Patient {patient} - Timepoint {timestep} - Mod {mod} - '
                    f'Non-zero slices: {len(temp_non_zero_slices)} - '
                    f'Non-zero diff slices: {len(temp_non_zero_diff_slices)} - '
                    f'Zero data slices: {len(temp_zero_data)}'
                )

                sys.stdout.flush()

                # Accumulate all slice paths
                non_zero_slices += temp_non_zero_slices
                non_zero_diff_slices += temp_non_zero_diff_slices
                zero_data_slices += temp_zero_data

        i_patients += 1

    # GLOBAL CLEANUP ACROSS MODALITIES
    # Any slice that was ever "zero/invalid" in ANY modality
    # should not be considered non-zero or diff-non-zero.
    zero_set = set(zero_data_slices)

    # Remove any zero/invalid slice from non-zero lists
    non_zero_slices = [p for p in non_zero_slices if p not in zero_set]
    non_zero_diff_slices = [p for p in non_zero_diff_slices if p not in zero_set]

    print(
        f'Final counts -> '
        f'Non-zero slices: {len(non_zero_slices)} - '
        f'Non-zero diff slices: {len(non_zero_diff_slices)} - '
        f'Zero data slices: {len(zero_data_slices)}'
    )
    sys.stdout.flush()

    return non_zero_slices, non_zero_diff_slices

def pad_to_largest_dimension(data_path, label = False, diff = False):
    # Load the NIfTI file
    data = nib.load(data_path).get_fdata()

    if label:
        data = (data > 0).astype(np.float32)
        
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
    non_zero_slices = []
    non_zero_diff_slices = []
    zero_data = []

    eps = 1e-6
    min_val_thresh = 1e-5   # updated threshold

    for view in list(Views):
        name, axis = view.name, view.value

        temp_data = np.moveaxis(data, axis, 0)
        temp_labels = np.moveaxis(label, axis, 0)
        temp_labels_diff = np.moveaxis(label_diff, axis, 0)

        for i, (data_slice, label_slice, label_diff_slice) in enumerate(
            zip(temp_data, temp_labels, temp_labels_diff)
        ):

            path = os.path.join(timestep_path, str(axis), f'{i:03}')
            full_path = os.path.join(path, f'{modality}.h5')
            # -----------------------------
            # DEBUG: print slice min and max
            max_val = data_slice.max()
            min_val = data_slice.min()
            #print(f"[DEBUG] Slice {path} → min: {min_val}, max: {max_val}")
            # -----------------------------

            # ---- 1. Invalid (NaN, Inf) slices → zero list ----
            if not np.isfinite(data_slice).all():
                #print(f"[DEBUG] Slice {path} contains NaN or Inf values.")
                zero_data.append(path)
                continue

            # ---- 2. Constant slices (max == min) → zero list ----
            if abs(max_val - min_val) < eps:
                #print(f"[DEBUG] Slice {path} is constant.")
                zero_data.append(path)
                continue

            # ---- 3. Very low-intensity slices → zero list ----
            if np.sum(data_slice) <= min_val_thresh:
                #print(f"[DEBUG] Slice {path} has very low intensity.")
                zero_data.append(path)
                continue

            # ---- 4. Valid slices: add to label lists ----
            if np.sum(label_slice) > 0:
                non_zero_slices.append(path)

            if np.sum(label_diff_slice) > 0:
                non_zero_diff_slices.append(path)

            while not os.path.exists(full_path):  # sometimes file is not created correctly => Just redo until it exists
                if not os.path.exists(path):
                    os.makedirs(path)
                with h5py.File(full_path, 'w') as data_file:
                    data_file.create_dataset('data', data=data_slice, dtype='f')
                    data_file.create_dataset('label', data=label_slice, dtype='i')
                    data_file.create_dataset('label_diff', data=label_diff_slice, dtype='i')
        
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

        for i, timestep_x in enumerate(timepoints):
            x_timestep = defaultdict(list)
            timestep_x_path = os.path.join(patient_path, timestep_x)
            
            for axis in sorted(filter(lambda x: os.path.isdir(os.path.join(timestep_x_path, x)), os.listdir(timestep_x_path))):
                axis_path = os.path.join(timestep_x_path, axis)
                slice_paths = sorted(filter(lambda x: os.path.isdir(x), map(lambda x: os.path.join(axis_path, x), os.listdir(axis_path))))
                x_timestep[axis] = slice_paths

            # Iterate over subsequent timepoints
            for j in range(i + 1, len(timepoints)):
                timestep_x_ref = timepoints[j]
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

def retrieve_filtered_data_dir_paths(
    root_dir,
    phase,
    data_dir_paths,
    non_zero_slices,
    non_zero_diff_slices,
    mode,
    view: Views = None,
    fold=None
):
    non_zero_slices_path = os.path.join(root_dir, f'non_zero_slices_{phase}_{fold}.pckl')
    non_zero_diff_slices_path = os.path.join(root_dir, f'non_zero_diff_slices_{phase}_{fold}.pckl')

    fully_non_zero_pairs_path = os.path.join(root_dir, f'fully_non_zero_pairs_{phase}_{fold}.pckl')
    additional_pairs_path = os.path.join(root_dir, f'additional_pairs_{phase}_{fold}.pckl')

    # 🔹 Save non_zero lists if given
    if non_zero_slices:
        pickle.dump(non_zero_slices, open(non_zero_slices_path, 'wb'))

    if non_zero_diff_slices:
        pickle.dump(non_zero_diff_slices, open(non_zero_diff_slices_path, 'wb'))

    data_dir_path = os.path.join(
        root_dir,
        f'data_dir_{mode.value}_{phase}_{f"_{view.name}" if view else ""}_{fold}.pckl'
    )

    if os.path.exists(fully_non_zero_pairs_path) and os.path.exists(additional_pairs_path):
        # already preprocessed -> load directly
        fully_non_zero_pairs = pickle.load(open(fully_non_zero_pairs_path, 'rb'))
        additional_pairs = pickle.load(open(additional_pairs_path, 'rb'))
        data_dir_paths = fully_non_zero_pairs + additional_pairs
        print(f'Elements in data_dir_paths: {len(data_dir_paths)}')

    else:
        if not non_zero_slices:
            non_zero_slices = pickle.load(open(non_zero_slices_path, 'rb'))
        if not non_zero_diff_slices:
            non_zero_diff_slices = pickle.load(open(non_zero_diff_slices_path, 'rb'))

        print(f'Elements in data_dir_paths before filtering empty slices: {len(data_dir_paths)}')

        # Now `data_dir_paths` only contains slices that were valid in all modalities

        if mode == Mode.STATIC:
            # (existing behavior, but now working on already-clean list)
            data_dir_paths = [x for x in data_dir_paths if x not in set(non_zero_slices)]
        else:
            fully_non_zero_pairs, additional_pairs = balance_non_zero_pairs(
                phase,
                data_dir_paths,
                non_zero_slices,
                non_zero_diff_slices,
                root_dir,
                fold
            )
            data_dir_paths = fully_non_zero_pairs + additional_pairs

        print(f'Elements in data_dir_paths after filtering empty slices: {len(data_dir_paths)}')

        pickle.dump(data_dir_paths, open(data_dir_path, 'wb'))
        pickle.dump(fully_non_zero_pairs, open(fully_non_zero_pairs_path, 'wb'))
        pickle.dump(additional_pairs, open(additional_pairs_path, 'wb'))

    return data_dir_paths, fully_non_zero_pairs, additional_pairs


def balance_non_zero_pairs(phase, data_dir_paths, non_zero_xref, non_zero_x, root_dir, fold):
    ratio = 2 / 3  # Downsampling ratio
    percentage_from_both_zero = 0.005  # Small fraction of fully zero pairs to retain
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

    # Step 2: Downsample all categories to 2/3
    def downsample(lst, ratio):
        return random.sample(lst, int(len(lst) * ratio)) if len(lst) > 0 else []

    fully_non_zero_pairs = downsample(fully_non_zero_pairs, ratio)
    partially_non_zero_xref_pairs = downsample(partially_non_zero_xref_pairs, ratio)
    partially_non_zero_x_pairs = downsample(partially_non_zero_x_pairs, ratio)

    # Step 3: Select all fully non-zero, some partially non-zero, and a small percentage of fully zero pairs
    num_fully_zero_selected = max(1, int(len(fully_zero_pairs) * percentage_from_both_zero))
    fully_zero_pairs = random.sample(fully_zero_pairs, num_fully_zero_selected) if len(fully_zero_pairs) > 0 else []

    # Combine selected pairs
    additional_pairs.extend(partially_non_zero_xref_pairs)
    additional_pairs.extend(partially_non_zero_x_pairs)
    additional_pairs.extend(fully_zero_pairs)

    return fully_non_zero_pairs, additional_pairs