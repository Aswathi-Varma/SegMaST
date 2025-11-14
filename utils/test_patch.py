import sys
import h5py
import math
import nibabel as nib
import numpy as np
from medpy import metric
import torch
import torch.nn.functional as F
from tqdm import tqdm
from skimage.measure import label
import numpy as np
import wandb

def normalize_slice(slice_np):
    min_val = slice_np.min()
    max_val = slice_np.max()
    if max_val > min_val:
        slice_np = (slice_np - min_val) / (max_val - min_val)
    else:
        slice_np = np.zeros_like(slice_np)
    return slice_np

def log_predictions_to_wandb(patch_1, patch_2):

        logs = {}

        # Pick informative slice: prefer label if non-empty, else fallback to middle slice
        z = patch_1.shape[-1] // 2
        logs[f"sample"] = [
            wandb.Image(normalize_slice(patch_1[:, :, z]), caption="Image BL"),
            wandb.Image(normalize_slice(patch_2[:, :, z]), caption="Image PR"),
        ]
        wandb.log(logs)

def getLargestCC(segmentation):
    labels = label(segmentation)
    assert( labels.max() != 0 ) # assume at least 1 CC
    largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
    return largestCC

def var_all_case_coact(model, loader, num_classes, patch_size=(112, 112, 80), stride_xy=18, stride_z=4, device='cuda'):

    total_dice = 0.0
    for batch in loader:
        image_1, image_2, label = batch
        image_1, image_2 = image_1.squeeze(), image_2.squeeze()
        label = torch.argmax(label, dim=1).squeeze(0).numpy()

        _, _, prediction, _, _, _ = test_single_case_coact(model, image_1, image_2, stride_xy, stride_z, patch_size, num_classes=num_classes)

        if np.sum(prediction)==0:
            dice = 0
        else:
            dice = metric.binary.dc(prediction, label)
            total_dice += dice
    avg_dice = total_dice / len(loader)
    return avg_dice

def var_all_case_mms(
    model,
    loader,
    num_classes,
    patch_size=(128, 128, 128),
    stride_xy=18,
    stride_z=4,
    device='cuda',
    batch_size=2,
):
    """
    3D evaluation over all cases with sliding-window inference.

    Assumes:
      - images: (B, 2, C, D, H, W)  or  (B, 2C, D, H, W)
      - labels: one-hot, (B, C, D, H, W)
      - predictions from test_single_case_mms are binary masks (D, H, W) or (1, D, H, W)
    """
    eps = 1e-6
    total_dice = 0.0
    total_dice_diff = 0.0

    model = model.to(device)
    model.eval()

    with torch.no_grad():
        for i, batch in enumerate(loader):
            images, label, label_diff = batch

            images = images.to(device)

            # --------- Handle 3D input formats ---------
            if images.ndim == 6:
                # (B, 2, C, D, H, W), usually B=1
                # split along time dimension
                # squeeze batch so we unbind time dimension
                image_1, image_2 = images.squeeze(0).unbind(dim=0)  # each: (C, D, H, W)

            elif images.ndim == 5:
                # (B, 2C, D, H, W), usually B=1
                b, ch, D, H, W = images.shape
                assert ch % 2 == 0, "Expected even #channels for (B, 2C, D, H, W) format"
                c = ch // 2
                # take first (and only) batch element
                image_1 = images[0, :c, ...]  # (C, D, H, W)
                image_2 = images[0, c:, ...]  # (C, D, H, W)

            else:
                raise ValueError(f"Unexpected images shape: {images.shape}")

            # --------- Convert labels from one-hot to index masks ---------
            # label: (B, C, D, H, W) -> (D, H, W)
            label = torch.argmax(label.to(device), dim=1).squeeze(0)
            label_diff = torch.argmax(label_diff.to(device), dim=1).squeeze(0)

            # --------- Sliding-window inference in 3D ---------
            prediction, prediction_diff, _, _ = test_single_case_mms(
                model,
                image_1,
                image_2,
                stride_xy,
                stride_z,
                patch_size,
                num_classes=num_classes,
            )

            # prediction / prediction_diff expected as (D, H, W) or (1, D, H, W)
            if prediction.ndim == 4:
                prediction = prediction.squeeze(0)
            if prediction_diff.ndim == 4:
                prediction_diff = prediction_diff.squeeze(0)
                
            prediction = torch.from_numpy(prediction).to(label.device).float()
            prediction_diff = torch.from_numpy(prediction_diff).to(label_diff.device).float()
            
            # print(f"Prediction shape: {prediction.shape}, Label shape: {label.shape}")
            # print(f"Prediction diff shape: {prediction_diff.shape}, Label diff shape: {label_diff.shape}")
            # sys.stdout.flush()

            # --------- Dice computation (3D, but same formula) ---------
            pred_f = prediction.float()
            gt_f = label.float()
            inter = (pred_f * gt_f).sum()
            denom = pred_f.sum() + gt_f.sum()
            dice = ((2.0 * inter + eps) / (denom + eps)).item() if denom > 0 else 0.0

            pred_diff_f = prediction_diff.float()
            gt_diff_f = label_diff.float()
            inter_diff = (pred_diff_f * gt_diff_f).sum()
            denom_diff = pred_diff_f.sum() + gt_diff_f.sum()
            dice_diff = ((2.0 * inter_diff + eps) / (denom_diff + eps)).item() if denom_diff > 0 else 0.0

            total_dice += dice
            total_dice_diff += dice_diff

    avg_dice = total_dice / len(loader)
    avg_dice_diff = total_dice_diff / len(loader)
    return avg_dice, avg_dice_diff


def var_all_case(model, loader, num_classes, patch_size=(112, 112, 80), stride_xy=18, stride_z=4, device='cuda'):

    total_dice = 0.0
    for batch in loader:
        images, label = batch
        image_1, image_2 = images.squeeze(0).unbind(dim=0)
        label = torch.argmax(label, dim=1).squeeze(0).numpy()

        prediction, _ = test_single_case_all(model, image_1, image_2, stride_xy, stride_z, patch_size, num_classes=num_classes)
                
        if np.sum(prediction)==0:
            dice = 0
        else:
            dice = metric.binary.dc(prediction, label)
            total_dice += dice
    avg_dice = total_dice / len(loader)
    return avg_dice

def test_all_case(model_name, num_outputs, model, image_list, num_classes, patch_size=(112, 112, 80), stride_xy=18, stride_z=4, save_result=True, test_save_path=None, preproc_fn=None, metric_detail=1, nms=0):

    loader = tqdm(image_list) if not metric_detail else image_list
    ith = 0
    total_metric1 = 0.0
    total_metric2 = 0.0
    for image_path in loader:
        if "MSSEG2" in image_path:
            h5f = h5py.File(image_path, 'r')
            image_1 = h5f['image_1'][:]
            image_2 = h5f['image_2'][:]
            label = h5f['label'][:]
            if preproc_fn is not None:
                image = preproc_fn(image)
            prediction_1, _, prediction_sub, _, _, _ = test_single_case_all(model, image_1, image_2, stride_xy, stride_z, patch_size, num_classes=num_classes)
            _, prediction_2, _, _, _, _ = test_single_case_all(model, image_2, image_2, stride_xy, stride_z, patch_size, num_classes=num_classes)
            prediction = prediction_sub
            if nms:
                    prediction = getLargestCC(prediction)
            if np.sum(prediction)==0:
                single_metric = (0,0,0,0)
            else:
                single_metric = calculate_metric_percase(prediction, label[:])
            total_metric1 += np.asarray(single_metric)
        else:
            h5f = h5py.File(image_path, 'r')
            image_1 = h5f['image'][:]
            image_2 = h5f['image'][:]
            label = h5f['label'][:]
            if preproc_fn is not None:
                image = preproc_fn(image)
            prediction_1, prediction_2, prediction_sub, score_map_1, score_map_2, score_map_sub = test_single_case_all(model, image_1, image_2, stride_xy, stride_z, patch_size, num_classes=num_classes)
            prediction = prediction_1
            if nms:
                    prediction = getLargestCC(prediction)
            if np.sum(prediction)==0:
                single_metric = (0,0,0,0)
            else:
                single_metric = calculate_metric_percase(prediction, label[:])
            total_metric2 += np.asarray(single_metric)

        if save_result:
            nib.save(nib.Nifti1Image(prediction_1.astype(np.float32), np.eye(4)), test_save_path +  "%02d_pred_1.nii.gz" % ith)
            nib.save(nib.Nifti1Image(prediction_2.astype(np.float32), np.eye(4)), test_save_path +  "%02d_pred_2.nii.gz" % ith)
            nib.save(nib.Nifti1Image(prediction_sub.astype(np.float32), np.eye(4)), test_save_path +  "%02d_pred_sub.nii.gz" % ith)
            nib.save(nib.Nifti1Image(image_1[:].astype(np.float32), np.eye(4)), test_save_path +  "%02d_img_1.nii.gz" % ith)
            nib.save(nib.Nifti1Image(image_2[:].astype(np.float32), np.eye(4)), test_save_path +  "%02d_img_2.nii.gz" % ith)
            nib.save(nib.Nifti1Image((image_2-image_1).astype(np.float32), np.eye(4)), test_save_path +  "%02d_img_sub.nii.gz" % ith)
            nib.save(nib.Nifti1Image(label[:].astype(np.float32), np.eye(4)), test_save_path +  "%02d_gt.nii.gz" % ith)

        ith += 1

    avg_metric1 = total_metric1 / 8
    avg_metric2 = total_metric2 / 8
    print('average metric_public_(dice, jc, hd, asd, precision, se, sp, F1): {}'.format(avg_metric1))
    print('average metric_inhouse_(dice, jc, hd, asd, precision, se, sp, F1): {}'.format(avg_metric2))
    with open(test_save_path+'../{}_performance.txt'.format(model_name), 'w') as f:
        f.writelines('average metric_public_(dice, jc, hd, asd, precision, se, sp, F1): {}'.format(avg_metric1))
        f.writelines('average metric_inhouse_(dice, jc, hd, asd, precision, se, sp, F1): {}'.format(avg_metric2))
    return avg_metric1

def test_single_case_coact(model, image_1, image_2, stride_xy, stride_z, patch_size, num_classes=1):
    w, h, d = image_1.shape

    # if the size of image is less than patch_size, then padding it
    add_pad = False
    if w < patch_size[0]:
        w_pad = patch_size[0]-w
        add_pad = True
    else:
        w_pad = 0
    if h < patch_size[1]:
        h_pad = patch_size[1]-h
        add_pad = True
    else:
        h_pad = 0
    if d < patch_size[2]:
        d_pad = patch_size[2]-d
        add_pad = True
    else:
        d_pad = 0
    wl_pad, wr_pad = w_pad//2,w_pad-w_pad//2
    hl_pad, hr_pad = h_pad//2,h_pad-h_pad//2
    dl_pad, dr_pad = d_pad//2,d_pad-d_pad//2
    if add_pad:
        image_1 = np.pad(image_1, [(wl_pad,wr_pad),(hl_pad,hr_pad), (dl_pad, dr_pad)], mode='constant', constant_values=0)
        image_2 = np.pad(image_2, [(wl_pad,wr_pad),(hl_pad,hr_pad), (dl_pad, dr_pad)], mode='constant', constant_values=0)
    ww,hh,dd = image_1.shape

    sx = math.ceil((ww - patch_size[0]) / stride_xy) + 1
    sy = math.ceil((hh - patch_size[1]) / stride_xy) + 1
    sz = math.ceil((dd - patch_size[2]) / stride_z) + 1
    # print("{}, {}, {}".format(sx, sy, sz))
    score_map_1 = np.zeros((num_classes, ) + image_1.shape).astype(np.float32)
    score_map_2 = np.zeros((num_classes, ) + image_1.shape).astype(np.float32)
    score_map_sub = np.zeros((num_classes, ) + image_1.shape).astype(np.float32)
    cnt = np.zeros(image_1.shape).astype(np.float32)

    for x in range(0, sx):
        xs = min(stride_xy*x, ww-patch_size[0])
        for y in range(0, sy):
            ys = min(stride_xy * y,hh-patch_size[1])
            for z in range(0, sz):
                zs = min(stride_z * z, dd-patch_size[2])
                test_patch_1 = image_1[xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]]
                test_patch_1 = np.expand_dims(np.expand_dims(test_patch_1,axis=0),axis=0).astype(np.float32)
                test_patch_1 = torch.from_numpy(test_patch_1).cuda()
                test_patch_2 = image_2[xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]]
                test_patch_2 = np.expand_dims(np.expand_dims(test_patch_2,axis=0),axis=0).astype(np.float32)
                test_patch_2 = torch.from_numpy(test_patch_2).cuda()
                test_sub = test_patch_2-test_patch_1
                test_patch = torch.cat([test_patch_1, test_patch_2, test_sub], dim=1)
                
                with torch.no_grad():
                    y1, y2, y3 = model(test_patch)
                    y1, y2, y3 = F.softmax(y1, dim=1), F.softmax(y2, dim=1), F.softmax(y3, dim=1)
                y1, y2, y3 = y1.cpu().data.numpy(), y2.cpu().data.numpy(), y3.cpu().data.numpy()
                y1, y2, y3 = y1[0,1,:,:,:], y2[0,1,:,:,:], y3[0,1,:,:,:]
                score_map_1[:, xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] \
                  = score_map_1[:, xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] + y1
                score_map_2[:, xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] \
                  = score_map_2[:, xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] + y2
                score_map_sub[:, xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] \
                  = score_map_sub[:, xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] + y3
                cnt[xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] \
                  = cnt[xs:xs+patch_size[0], ys:ys+patch_size[1], zs:zs+patch_size[2]] + 1

    score_map_1 = score_map_1/np.expand_dims(cnt,axis=0)
    score_map_2 = score_map_2/np.expand_dims(cnt,axis=0)
    score_map_sub = score_map_sub/np.expand_dims(cnt,axis=0)

    label_map_1 = (score_map_1[0]>0.5).astype(np.uint8)
    label_map_2 = (score_map_2[0]>0.5).astype(np.uint8)
    label_map_sub = (score_map_sub[0]>0.5).astype(np.uint8)
    if add_pad:
        label_map_1 = label_map_1[wl_pad:wl_pad+w,hl_pad:hl_pad+h,dl_pad:dl_pad+d]
        label_map_2 = label_map_2[wl_pad:wl_pad+w,hl_pad:hl_pad+h,dl_pad:dl_pad+d]
        label_map_sub = label_map_sub[wl_pad:wl_pad+w,hl_pad:hl_pad+h,dl_pad:dl_pad+d]
        score_map_1 = score_map_1[:,wl_pad:wl_pad+w,hl_pad:hl_pad+h,dl_pad:dl_pad+d]
        score_map_2 = score_map_2[:,wl_pad:wl_pad+w,hl_pad:hl_pad+h,dl_pad:dl_pad+d]
        score_map_sub = score_map_sub[:,wl_pad:wl_pad+w,hl_pad:hl_pad+h,dl_pad:dl_pad+d]

    return label_map_1, label_map_2, label_map_sub, score_map_1, score_map_2, score_map_sub

def test_single_case_all(model, image_1, image_2, stride_x, stride_y, patch_size, num_classes=1):
    w, h = image_1.shape
    # if the size of image is less than patch_size, then padding it
    add_pad = False
    if w < patch_size[0]:
        w_pad = patch_size[0]-w
        add_pad = True
    else:
        w_pad = 0
    if h < patch_size[1]:
        h_pad = patch_size[1]-h
        add_pad = True
    else:
        h_pad = 0

    wl_pad, wr_pad = w_pad//2,w_pad-w_pad//2
    hl_pad, hr_pad = h_pad//2,h_pad-h_pad//2

    if add_pad:
        pad_dims = (hl_pad, hr_pad, wl_pad, wr_pad)
        image_1 = F.pad(image_1, pad_dims, "constant", 0)
        image_2 = F.pad(image_2, pad_dims, "constant", 0)
    ww, hh = image_1.shape

    sx = math.ceil((ww - patch_size[0]) / stride_x) + 1
    sy = math.ceil((hh - patch_size[1]) / stride_y) + 1

    # print("{}, {}, {}".format(sx, sy, sz))
    score_map = torch.zeros((num_classes, ) + image_1.shape, dtype=torch.float32)
    cnt = torch.zeros(image_1.shape, dtype=torch.float32)

    for x in range(0, sx):
        xs = min(stride_x*x, ww-patch_size[0])
        for y in range(0, sy):
                ys = min(stride_y * y,hh-patch_size[1])
                test_patch_1 = image_1[xs:xs+patch_size[0], ys:ys+patch_size[1]]
                test_patch_1 = test_patch_1.unsqueeze(0).unsqueeze(0).float()
                test_patch_2 = image_2[xs:xs+patch_size[0], ys:ys+patch_size[1]]
                test_patch_2 = test_patch_2.unsqueeze(0).unsqueeze(0).float()
                test_patch = torch.cat([test_patch_1, test_patch_2], dim=1)

                with torch.no_grad():
                    y = model(test_patch)
                    y = F.softmax(y, dim=1)
                y = y.cpu().data.numpy()
                y = y[0,1,:,:]
                score_map[:, xs:xs+patch_size[0], ys:ys+patch_size[1]] \
                  = score_map[:, xs:xs+patch_size[0], ys:ys+patch_size[1]] + y
                cnt[xs:xs+patch_size[0], ys:ys+patch_size[1]] \
                  = cnt[xs:xs+patch_size[0], ys:ys+patch_size[1]] + 1

    score_map = score_map/cnt.unsqueeze(0)
    label_map = (score_map[0]>0.5).to(torch.uint8)
    if add_pad:
        label_map = label_map[wl_pad:wl_pad+w,hl_pad:hl_pad+h]
        score_map = score_map[:,wl_pad:wl_pad+w,hl_pad:hl_pad+h]
    return label_map, score_map

def test_single_case_mms(
    model,
    image_1,         # np.ndarray, shape (C, H, W, D)
    image_2,         # np.ndarray, shape (C, H, W, D)
    stride_xy,
    stride_z,
    patch_size,      # (ph, pw, pd)
    num_classes=1,
    device="cuda",
):
    """
    Sliding-window inference for longitudinal case with channels.

    image_1, image_2: (C, H, W, D)
    patch_size: (ph, pw, pd) in spatial dims
    Returns:
        label_map        : (H, W, D) binary map for baseline/pred head
        score_map        : (num_classes, H, W, D) prob map
        label_map_diff   : (H, W, D) binary map for diff head
        score_map_diff   : (num_classes, H, W, D) prob map
    """
    assert image_1.shape == image_2.shape, "image_1 and image_2 must have same shape"
    C, H, W, D = image_1.shape

    # Save original spatial size (before padding)
    H0, W0, D0 = H, W, D

    ph, pw, pd = patch_size

    # ---------------- PADDING (only spatial dims) ----------------
    add_pad = False

    if H < ph:
        h_pad = ph - H
        add_pad = True
    else:
        h_pad = 0

    if W < pw:
        w_pad = pw - W
        add_pad = True
    else:
        w_pad = 0

    if D < pd:
        d_pad = pd - D
        add_pad = True
    else:
        d_pad = 0

    hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
    wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
    dl_pad, dr_pad = d_pad // 2, d_pad - d_pad // 2

    if add_pad:
        pad_cfg = (
            (0, 0),             # no pad on channels
            (hl_pad, hr_pad),   # H
            (wl_pad, wr_pad),   # W
            (dl_pad, dr_pad),   # D
        )
        image_1 = np.pad(image_1, pad_cfg, mode="constant", constant_values=0)
        image_2 = np.pad(image_2, pad_cfg, mode="constant", constant_values=0)

    # Updated spatial size after padding
    _, H_p, W_p, D_p = image_1.shape

    # ---------------- SLIDING WINDOW GRID ----------------
    sx = math.ceil((H_p - ph) / stride_xy) + 1
    sy = math.ceil((W_p - pw) / stride_xy) + 1
    sz = math.ceil((D_p - pd) / stride_z) + 1

    # Score maps over spatial dims only (no channel here)
    score_map = np.zeros((num_classes, H_p, W_p, D_p), dtype=np.float32)
    cnt = np.zeros((H_p, W_p, D_p), dtype=np.float32)

    score_map_diff = np.zeros((num_classes, H_p, W_p, D_p), dtype=np.float32)
    cnt_diff = np.zeros((H_p, W_p, D_p), dtype=np.float32)

    # ---------------- MAIN LOOP ----------------
    model.eval()
    with torch.no_grad():
        for x in range(sx):
            xs = min(stride_xy * x, H_p - ph)
            for y in range(sy):
                ys = min(stride_xy * y, W_p - pw)
                for z in range(sz):
                    zs = min(stride_z * z, D_p - pd)

                    # Extract patch (keep channels)
                    patch_1 = image_1[:, xs:xs + ph, ys:ys + pw, zs:zs + pd]  # (C, ph, pw, pd)
                    patch_2 = image_2[:, xs:xs + ph, ys:ys + pw, zs:zs + pd]  # (C, ph, pw, pd)

                    # (1, C, ph, pw, pd)
                    patch_1 = patch_1.unsqueeze(0).float().to(device)
                    patch_2 = patch_2.unsqueeze(0).float().to(device)

                    # Concatenate along channel dim: (1, 2C, ph, pw, pd)
                    test_patch = torch.cat([patch_1, patch_2], dim=1)

                    # Model forward
                    y, y_diff = model(test_patch)          # (1, num_classes, ph, pw, pd) each
                    y = F.softmax(y, dim=1)
                    y_diff = F.softmax(y_diff, dim=1)

                    # Take positive class (index 1) as prob map
                    y_pos = y[:, 1]        # (1, ph, pw, pd) -> (ph, pw, pd)
                    y_diff_pos = y_diff[:, 1]

                    y_pos = y_pos.squeeze(0).cpu().numpy()
                    y_diff_pos = y_diff_pos.squeeze(0).cpu().numpy()

                    # Accumulate
                    score_map[:, xs:xs + ph, ys:ys + pw, zs:zs + pd] += y_pos
                    cnt[xs:xs + ph, ys:ys + pw, zs:zs + pd] += 1

                    score_map_diff[:, xs:xs + ph, ys:ys + pw, zs:zs + pd] += y_diff_pos
                    cnt_diff[xs:xs + ph, ys:ys + pw, zs:zs + pd] += 1

    # ---------------- AVERAGE OVER OVERLAPS ----------------
    # Avoid division by zero (shouldn't happen in practice)
    cnt[cnt == 0] = 1
    cnt_diff[cnt_diff == 0] = 1

    score_map = score_map / cnt[None, ...]
    score_map_diff = score_map_diff / cnt_diff[None, ...]

    # Binary labels (threshold 0.5 on class 0 since we stored y_pos into score_map[0])
    label_map = (score_map[0] > 0.5).astype(np.uint8)
    label_map_diff = (score_map_diff[0] > 0.5).astype(np.uint8)

    # ---------------- REMOVE PADDING ----------------
    if add_pad:
        h_start = hl_pad
        h_end = hl_pad + H0
        w_start = wl_pad
        w_end = wl_pad + W0
        d_start = dl_pad
        d_end = dl_pad + D0

        label_map = label_map[h_start:h_end, w_start:w_end, d_start:d_end]
        score_map = score_map[:, h_start:h_end, w_start:w_end, d_start:d_end]

        label_map_diff = label_map_diff[h_start:h_end, w_start:w_end, d_start:d_end]
        score_map_diff = score_map_diff[:, h_start:h_end, w_start:w_end, d_start:d_end]

    return label_map, label_map_diff, score_map, score_map_diff


def calculate_metric_percase(pred, gt):
    dice = metric.binary.dc(pred, gt)
    jc = metric.binary.jc(pred, gt)
    hd = metric.binary.hd95(pred, gt)
    asd = metric.binary.asd(pred, gt)
    precision = metric.binary.precision(pred, gt)
    se = metric.binary.sensitivity(pred, gt)
    sp = metric.binary.specificity(pred, gt)
    label_gt = label(gt)
    label_gts = np.bincount(label_gt.flat)
    label_pred = label(pred)
    label_preds = np.bincount(label_pred.flat)
    M, N = label_gts.shape[0], label_preds.shape[0]
    index = np.where(label_gts<11)
    idx_offset = 0
    if index[0].size !=0:
        for idx in range(index[0].shape[0]):
            mask = label_gt==index[0][idx]-idx_offset
            label_gt[mask]=0
            # we need to close the gap after removing the label
            label_gt[label_gt>index[0][idx]-idx_offset] -=1
            idx_offset += 1
            M=M-1
    index = np.where(label_preds<11)
    idx_offset = 0
    if index[0].size !=0:
        for idx in range(index[0].shape[0]):
            mask = label_pred==index[0][idx]-idx_offset
            label_pred[mask]=0
            # we need to close the gap after removing the label
            label_pred[label_pred>index[0][idx]-idx_offset] -=1
            idx_offset += 1
            N=N-1
    H_ij = np.zeros((M, N))
    for i in range(M):
        for j in range(N):
            H_ij[i, j] = ((label_gt==i) * (label_pred==j)).sum()
    TPg=0
    for i in range(1, M):
        alpha = H_ij[i, 1:].sum() / (H_ij[i, :].sum() + 1e-18)
        if alpha > 0.1:
            wsum, k, vaccept=0, 0, True
            while wsum < 0.65:
                pk = np.argsort(-H_ij[i, 1:])[k]+1#np.argwhere(np.argsort(H_ij[i])==k)[0][0]
                tk = H_ij[0, pk] / H_ij[:, pk].sum()
                if tk >0.7:
                    vaccept = False
                    break
                wsum += H_ij[i, pk] / H_ij[i, 1:].sum()
                k +=1
            if vaccept == True:
                TPg +=1
    TPa=0
    H_ji = H_ij.T
    for j in range(1, N):
        alpha = H_ji[j, 1:].sum() / (H_ji[j, :].sum()+ 1e-18)
        if alpha > 0.1:
            wsum, k, vaccept=0, 0, True
            while wsum < 0.65:
                pk = np.argsort(-H_ji[j, 1:])[k]+1#np.argwhere(np.argsort(H_ji[j])==k)[0][0]
                tk = H_ji[0, pk] / H_ji[:, pk].sum()
                if tk >0.7:
                    vaccept = False
                    break
                wsum += H_ji[j, pk] / H_ji[j, 1:].sum()
                k +=1
            if vaccept == True:
                TPa +=1
    sel, pl = TPg/(M-1),TPa/(N-1)
    if sel == 0 or pl == 0:
        F1 = 0
    else:
        F1 = (2 * sel * pl) / (sel+pl)
    print("TPg:{}, M:{}, TPa:{}, N:{}".format(TPg, M-1, TPa, N-1))
    print("sel:{}, pl:{}, f1:{}".format(sel, pl, F1))
    print("dice:{}, jc:{}, 95hd:{}, asd:{}, pr:{}, se:{}, sp:{}".format(dice, jc, hd, asd, precision, se, sp))
    return dice, jc, hd, asd, precision, se, sp, F1