import os
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from skimage.measure import label
from medpy import metric
def _bin_bool(x):
    x = np.asarray(x)
    if x.dtype != np.bool_:
        x = (x > 0) if not np.issubdtype(x.dtype, np.floating) else (x > 0.5)
    return x.astype(np.bool_)

def safe_hd95(pred, gt, spacing=None):
    p = _bin_bool(pred)
    g = _bin_bool(gt)
    if p.sum() == 0 and g.sum() == 0:
        return 0.0
    if p.sum() == 0 or g.sum() == 0:
        return float('nan')  # use np.nanmean when aggregating
    return metric.binary.hd95(p, g, voxelspacing=spacing)

def safe_asd(pred, gt, spacing=None):
    p = _bin_bool(pred)
    g = _bin_bool(gt)
    if p.sum() == 0 and g.sum() == 0:
        return 0.0
    if p.sum() == 0 or g.sum() == 0:
        return float('nan')  # use np.nanmean when aggregating
    return metric.binary.asd(p, g, voxelspacing=spacing)
def calculate_metric_percase(pred, gt, min_size=11):
    # pred, gt expected as binary masks (0/1 or 0/255; we binarize before calling)

    pred = (pred > 0).astype(np.uint8)
    gt   = (gt > 0).astype(np.uint8)

    # Global voxel-wise Dice (for the given gt/pred, e.g. bin-wise)
    if pred.sum() == 0 and gt.sum() == 0:
        dice_all, jc, hd, asd, precision, se, sp = 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0
    else:
        dice_all   = metric.binary.dc(pred, gt)
        jc         = metric.binary.jc(pred, gt)
        hd         = safe_hd95(pred, gt, spacing=None)
        asd        = safe_asd(pred, gt, spacing=None)
        precision  = metric.binary.precision(pred, gt)
        se         = metric.binary.sensitivity(pred, gt)
        sp         = metric.binary.specificity(pred, gt)

    # Connected components
    label_gt   = label(gt)
    label_gts  = np.bincount(label_gt.flat)
    label_pred = label(pred)
    label_preds = np.bincount(label_pred.flat)
    M, N = label_gts.shape[0], label_preds.shape[0]

    # ----------------------------------------------------------
    # Remove small GT lesions (< min_size voxels) by relabeling
    # ----------------------------------------------------------
    if M > 1:
        idxs = np.where((label_gts < min_size) & (np.arange(M) > 0))[0]
        idx_offset = 0
        for idx in idxs:
            mask = label_gt == (idx - idx_offset)
            label_gt[mask] = 0
            label_gt[label_gt > (idx - idx_offset)] -= 1
            idx_offset += 1
            M -= 1

    # ----------------------------------------------------------
    # Remove small predicted lesions (< min_size voxels)
    # ----------------------------------------------------------
    if N > 1:
        idxs = np.where((label_preds < min_size) & (np.arange(N) > 0))[0]
        idx_offset = 0
        for idx in idxs:
            mask = label_pred == (idx - idx_offset)
            label_pred[mask] = 0
            label_pred[label_pred > (idx - idx_offset)] -= 1
            idx_offset += 1
            N -= 1

    # Overlap matrix H_ij
    H_ij = np.zeros((M, N), dtype=np.float64)
    for i in range(M):
        for j in range(N):
            H_ij[i, j] = ((label_gt == i) & (label_pred == j)).sum()

    # GT-based detection (TPg)
    TPg = 0
    detected_gt_lesions = []

    for i in range(1, M):
        denom_i = H_ij[i, :].sum() + 1e-18
        alpha = H_ij[i, 1:].sum() / denom_i
        if alpha > 0.1:
            wsum, k, vaccept = 0.0, 0, True
            # safety: at most N-1 iterations (non-background labels)
            while wsum < 0.65 and k < (N - 1):
                pk = np.argsort(-H_ij[i, 1:])[k] + 1
                denom_pk = H_ij[:, pk].sum() + 1e-18
                tk = H_ij[0, pk] / denom_pk
                if tk > 0.7:
                    vaccept = False
                    break
                wsum += H_ij[i, pk] / (H_ij[i, 1:].sum() + 1e-18)
                k += 1
            if vaccept:
                TPg += 1
                detected_gt_lesions.append(i)

    # Pred-based accept (not strictly needed for detection ratio,
    # but we keep it for FN/FP accounting/debug)
    TPa = 0
    H_ji = H_ij.T
    for j in range(1, N):
        denom_j = H_ji[j, :].sum() + 1e-18
        alpha = H_ji[j, 1:].sum() / denom_j
        if alpha > 0.1:
            wsum, k, vaccept = 0.0, 0, True
            while wsum < 0.65 and k < (M - 1):
                pk = np.argsort(-H_ji[j, 1:])[k] + 1
                denom_pk = H_ji[:, pk].sum() + 1e-18
                tk = H_ji[0, pk] / denom_pk
                if tk > 0.7:
                    vaccept = False
                    break
                wsum += H_ji[j, pk] / (H_ji[j, 1:].sum() + 1e-18)
                k += 1
            if vaccept:
                TPa += 1

    # GT lesions and predicted lesions (after min_size filtering)
    Ntotal = max(0, M - 1)
    total_pred_lesions = max(0, N - 1)

    if Ntotal == 0:
        Ndetected = 0
        detection_ratio = 0.0
        TP = 0
        FN = 0
        FP = total_pred_lesions
    else:
        Ndetected = TPg
        detection_ratio = TPg / float(Ntotal)
        TP = TPg
        FN = Ntotal - TPg
        FP = total_pred_lesions - TPa

    # Dice only on detected lesions (≥ min_size)
    if len(detected_gt_lesions) == 0:
        dice_detected = 0.0
    else:
        gt_det_mask = np.isin(label_gt, detected_gt_lesions).astype(np.uint8)

        detected_pred_labels = set()
        for i in detected_gt_lesions:
            for j in range(1, N):
                if H_ij[i, j] > 0:
                    detected_pred_labels.add(j)

        if len(detected_pred_labels) == 0:
            pred_det_mask = np.zeros_like(gt_det_mask, dtype=np.uint8)
        else:
            pred_det_mask = np.isin(label_pred, list(detected_pred_labels)).astype(np.uint8)

        dice_detected = metric.binary.dc(pred_det_mask, gt_det_mask)

    print("Ntotal (>= {} vox): {}, Ndetected: {}, ratio: {:.4f}".format(
        min_size, Ntotal, Ndetected, detection_ratio
    ))
    print("dice_all: {}, dice_detected: {}".format(dice_all, dice_detected))

    metrics = [dice_all, jc, hd, asd, precision, se, sp, dice_detected]

    lesion_counts = {
        'Ndetected': Ndetected,
        'Ntotal': Ntotal,
        'detection_ratio': detection_ratio,
        'TP': TP,
        'FN': FN,
        'FP': FP,
        'dice_detected': dice_detected
    }

    return metrics, lesion_counts


# -------------------------------------------------------------------
# MAIN: size-binned metrics using > 11 vox lesions only
# -------------------------------------------------------------------

base_dir = "/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/segformer/test/fold_0"
min_size = 11
print(f"base_dir: {base_dir}")
# ---------- FIRST PASS: collect lesion sizes >= min_size for thresholds ----------

all_lesion_sizes = []

for k in range(1, 46):
    target_path = os.path.join(base_dir, f"patient_{k}_target.nii.gz")
    if not os.path.exists(target_path):
        print(f"[DEBUG] patient {k}: {target_path} not found, skipping.")
        continue

    target_nii = nib.load(target_path)
    target_data = target_nii.get_fdata()
    gt_mask = target_data > 0

    if not np.any(gt_mask):
        print(f"[DEBUG] patient {k}: no GT lesions.")
        continue

    structure = np.ones((3, 3, 3), dtype=int)
    labeled_gt, num_gt = ndi.label(gt_mask, structure=structure)

    if num_gt == 0:
        print(f"[DEBUG] patient {k}: 0 CC.")
        continue

    component_sizes = ndi.sum(gt_mask, labeled_gt, index=range(1, num_gt + 1))
    component_sizes = np.asarray(component_sizes, dtype=int)

    # Use only lesions >= min_size for defining thresholds
    valid_sizes = component_sizes[component_sizes >= min_size]
    if valid_sizes.size == 0:
        print(f"[DEBUG] patient {k}: all lesions < {min_size} vox, skip for thresholds.")
        continue

    all_lesion_sizes.extend(valid_sizes.tolist())
    print(f"[DEBUG] patient {k}: {len(valid_sizes)} lesions >= {min_size}, first 10: {valid_sizes[:10]}")

all_lesion_sizes = np.array(all_lesion_sizes, dtype=int)
print(f"\n[DEBUG] Total lesions >= {min_size} vox across all patients: {len(all_lesion_sizes)}")

if len(all_lesion_sizes) == 0:
    raise RuntimeError(f"No lesions >= {min_size} vox found in any GT mask.")

all_lesion_sizes_sorted = np.sort(all_lesion_sizes)

# thresholds to split into ~3 equal-count bins
if len(all_lesion_sizes_sorted) < 3:
    print("[WARNING] Fewer than 3 lesions >= min_size. Bins will be degenerate.")
    if len(all_lesion_sizes_sorted) == 1:
        q1 = q2 = int(all_lesion_sizes_sorted[0])
    else:  # 2 lesions
        q1 = int(all_lesion_sizes_sorted[0])
        q2 = int(all_lesion_sizes_sorted[1])
else:
    try:
        q1, q2 = np.quantile(all_lesion_sizes_sorted, [1/3, 2/3], method="nearest")
    except TypeError:
        q1, q2 = np.quantile(all_lesion_sizes_sorted, [1/3, 2/3], interpolation="nearest")
    q1, q2 = int(q1), int(q2)

print(f"\nGlobal bin thresholds (using lesions >= {min_size} vox):")
print(f"  small  : {min_size} <= size <= {q1}")
print(f"  medium : {q1+1} <= size <= {q2}")
print(f"  large  : size > {q2}")

# ---------- SECOND PASS: per-bin metrics with > 11 logic ----------

bin_names = ["small", "medium", "large"]

# per bin: lists over patients
bin_detection_ratio = {b: [] for b in bin_names}
bin_dice_detected   = {b: [] for b in bin_names}
bin_Ntotal          = {b: [] for b in bin_names}
bin_Ndetected       = {b: [] for b in bin_names}

for k in range(1, 46):
    target_path = os.path.join(base_dir, f"patient_{k}_target.nii.gz")
    pred_path   = os.path.join(base_dir, f"patient_{k}_seg.nii")

    if not os.path.exists(target_path):
        print(f"[DEBUG] patient {k}: {target_path} not found, skipping.")
        continue
    if not os.path.exists(pred_path):
        print(f"[DEBUG] patient {k}: {pred_path} not found, skipping.")
        continue

    target_nii = nib.load(target_path)
    pred_nii   = nib.load(pred_path)

    gt_data   = target_nii.get_fdata()
    pred_data = pred_nii.get_fdata()

    gt_mask   = (gt_data > 0).astype(np.uint8)
    pred_mask = (pred_data > 0).astype(np.uint8)

    if not np.any(gt_mask):
        print(f"[DEBUG] patient {k}: no GT lesions, skip.")
        continue

    structure = np.ones((3, 3, 3), dtype=int)
    labeled_gt, num_gt = ndi.label(gt_mask, structure=structure)

    if num_gt == 0:
        print(f"[DEBUG] patient {k}: 0 CC, skip.")
        continue

    component_sizes = ndi.sum(gt_mask, labeled_gt, index=range(1, num_gt + 1))
    component_sizes = np.asarray(component_sizes, dtype=int)

    # Only lesions >= min_size are considered at all
    label_to_size = {
        lab: sz for lab, sz in enumerate(component_sizes, start=1) if sz >= min_size
    }

    if len(label_to_size) == 0:
        print(f"[DEBUG] patient {k}: no lesions >= {min_size} vox, skip.")
        continue

    # Assign lesions to bins
    bin_label_indices = {"small": [], "medium": [], "large": []}
    for lab, size in label_to_size.items():
        if size <= q1:
            bin_label_indices["small"].append(lab)
        elif size <= q2:
            bin_label_indices["medium"].append(lab)
        else:
            bin_label_indices["large"].append(lab)

    for bname in bin_names:
        labels_in_bin = bin_label_indices[bname]
        if len(labels_in_bin) == 0:
            continue

        gt_bin_mask = np.isin(labeled_gt, labels_in_bin).astype(np.uint8)

        metrics, lesion_counts = calculate_metric_percase(
            pred_mask.copy(), gt_bin_mask.copy(), min_size=min_size
        )

        Ndet = lesion_counts['Ndetected']
        Ntot = lesion_counts['Ntotal']
        ratio = lesion_counts['detection_ratio']
        dice_det = lesion_counts['dice_detected']

        bin_Ndetected[bname].append(Ndet)
        bin_Ntotal[bname].append(Ntot)
        bin_detection_ratio[bname].append(ratio)
        bin_dice_detected[bname].append(dice_det)

        print(
            f"Patient {k:02d}, bin {bname}: "
            f"Ndetected={Ndet}, Ntotal={Ntot}, ratio={ratio:.4f}, dice_detected={dice_det:.4f}"
        )

# ---------- FINAL SUMMARY ----------

print("\n===== Per-bin aggregated detection metrics (>= {} vox) =====".format(min_size))
for bname in bin_names:
    ratios = bin_detection_ratio[bname]
    dices  = bin_dice_detected[bname]
    Ntots  = bin_Ntotal[bname]
    Ndets  = bin_Ndetected[bname]

    if len(ratios) == 0:
        print(f"{bname.capitalize()} bin: no lesions (>= {min_size} vox) in dataset.")
        continue

    mean_ratio = float(np.mean(ratios))
    std_ratio  = float(np.std(ratios))
    mean_dice_det = float(np.mean(dices))
    std_dice_det  = float(np.std(dices))

    total_Ndet = int(np.sum(Ndets))
    total_Ntot = int(np.sum(Ntots))
    global_ratio = total_Ndet / float(total_Ntot) if total_Ntot > 0 else 0.0

    print(f"\n{bname.capitalize()} bin:")
    print(f"  Per-patient detection ratio: mean={mean_ratio:.4f}, std={std_ratio:.4f}, n={len(ratios)}")
    print(f"  Per-patient dice_detected  : mean={mean_dice_det:.4f}, std={std_dice_det:.4f}, n={len(dices)}")
    print(f"  Global Ndetected/Ntotal    : {total_Ndet}/{total_Ntot} = {global_ratio:.4f}")
