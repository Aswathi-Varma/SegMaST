import math
import numpy as np
from medpy import metric
import torch
import torch.nn.functional as F
from skimage.measure import label
import wandb
import io
import matplotlib.pyplot as plt
import wandb
import sys
from torch.cuda.amp import autocast

def normalize_slice(slice_np):
    min_val = slice_np.min()
    max_val = slice_np.max()
    if max_val > min_val:
        slice_np = (slice_np - min_val) / (max_val - min_val)
    else:
        slice_np = np.zeros_like(slice_np)
    return slice_np

def log_predictions_to_wandb(image_1, image_2, pred, pred_diff, label, label_diff, epoch, step):
    with torch.no_grad():
        logs = {}
        
        # Select first channel from 2-channel images: (C, H, W) -> select C=0
        img_1 = image_1[0].cpu().squeeze().numpy()  # First channel of timepoint 1
        img_2 = image_2[0].cpu().squeeze().numpy()  # First channel of timepoint 2
        
        lbl = label.cpu().squeeze().numpy()
        lbl_diff = label_diff.cpu().squeeze().numpy()
        
        prd = pred.cpu().squeeze().numpy()
        prd_diff = pred_diff.cpu().squeeze().numpy()

        # ---- overlay LABEL ----
        fig, ax = plt.subplots()
        ax.imshow(img_2, cmap="gray")
        ax.imshow(lbl, cmap="Reds", alpha=0.4)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        buf.seek(0)
        overlay_lbl = plt.imread(buf)
        plt.close(fig)

        # ---- overlay PRED ----
        fig, ax = plt.subplots()
        ax.imshow(img_2, cmap="gray")
        ax.imshow(prd, cmap="Blues", alpha=0.4)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        buf.seek(0)
        overlay_prd = plt.imread(buf)
        plt.close(fig)

        # ---- overlay LABEL_DIFF ----
        fig, ax = plt.subplots()
        ax.imshow(img_2, cmap="gray")
        ax.imshow(lbl_diff, cmap="Greens", alpha=0.4)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        buf.seek(0)
        overlay_lbl_diff = plt.imread(buf)
        plt.close(fig)

        # ---- overlay PRED_DIFF ----
        fig, ax = plt.subplots()
        ax.imshow(img_2, cmap="gray")
        ax.imshow(prd_diff, cmap="Purples", alpha=0.4)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        buf.seek(0)
        overlay_prd_diff = plt.imread(buf)
        plt.close(fig)

        # ---- log all images ----
        logs[f"test_patch/epoch_{epoch}/sample_{step}"] = [
            wandb.Image(img_1, caption="Image BL (Ch0)"),
            wandb.Image(img_2, caption="Image PR (Ch0)"),
            wandb.Image(overlay_lbl, caption="Label Overlay (Red)"),
            wandb.Image(overlay_prd, caption="Pred Overlay (Blue)"),
            wandb.Image(overlay_lbl_diff, caption="Label Diff Overlay (Green)"),
            wandb.Image(overlay_prd_diff, caption="Pred Diff Overlay (Purple)"),
        ]
        wandb.log(logs, step=step)


# def test_single_case_mms(model, image_1, image_2, stride_x, stride_y, patch_size, 
#                                num_classes=1, batch_size=32, separate_timepoints=True):
#     """Fast version with batched inference"""
#     c, w, h = image_1.shape
    
#     # Padding logic (unchanged)
#     add_pad = False
#     w_pad = max(0, patch_size[0] - w)
#     h_pad = max(0, patch_size[1] - h)
#     add_pad = (w_pad > 0 or h_pad > 0)
    
#     if add_pad:
#         wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
#         hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
#         pad_dims = (hl_pad, hr_pad, wl_pad, wr_pad)
#         image_1 = F.pad(image_1, pad_dims, "constant", 0)
#         image_2 = F.pad(image_2, pad_dims, "constant", 0)
#     else:
#         wl_pad, wr_pad, hl_pad, hr_pad = 0, 0, 0, 0
    
#     c, ww, hh = image_1.shape
#     sx = math.ceil((ww - patch_size[0]) / stride_x) + 1
#     sy = math.ceil((hh - patch_size[1]) / stride_y) + 1
    
#     # Initialize on GPU directly
#     device = image_1.device
#     score_map = torch.zeros((num_classes, ww, hh), dtype=torch.float32, device=device)
#     score_map_diff = torch.zeros((num_classes, ww, hh), dtype=torch.float32, device=device)
#     cnt = torch.zeros((ww, hh), dtype=torch.float32, device=device)
    
#     # Collect all patch coordinates
#     patches_1 = []
#     patches_2 = []
#     locations = []
    
#     for x in range(sx):
#         xs = min(stride_x * x, ww - patch_size[0])
#         for y in range(sy):
#             ys = min(stride_y * y, hh - patch_size[1])
            
#             patch_1 = image_1[:, xs:xs+patch_size[0], ys:ys+patch_size[1]]
#             patch_2 = image_2[:, xs:xs+patch_size[0], ys:ys+patch_size[1]]
            
#             patches_1.append(patch_1)
#             patches_2.append(patch_2)
#             locations.append((xs, ys))
    
#     # Stack all patches
#     patches_1 = torch.stack(patches_1, dim=0)  # (N, C, H, W)
#     patches_2 = torch.stack(patches_2, dim=0)  # (N, C, H, W)
    
#     # Batch processing
#     num_patches = len(patches_1)
    
#     with torch.inference_mode():  # Faster than no_grad()
#         for i in range(0, num_patches, batch_size):
#             end_idx = min(i + batch_size, num_patches)
            
#             batch_patches_1 = patches_1[i:end_idx]
#             batch_patches_2 = patches_2[i:end_idx]
            
#             # Stack timepoints: (B, 2, C, H, W)
#             if separate_timepoints:
#                 batch_input = torch.stack([batch_patches_1, batch_patches_2], dim=1)
#             else:
#                 batch_input = torch.cat([batch_patches_1, batch_patches_2], dim=1)
            
#             # Model inference
#             with torch.cuda.amp.autocast():
#                 y, y_diff = model(batch_input)
#             y = F.softmax(y, dim=1)[:, 1:2, :, :]  # (B, 1, H, W)
#             y_diff = F.softmax(y_diff, dim=1)[:, 1:2, :, :]  # (B, 1, H, W)
            
#             # Accumulate predictions (keep on GPU)
#             for j, (xs, ys) in enumerate(locations[i:end_idx]):
#                 score_map[:, xs:xs+patch_size[0], ys:ys+patch_size[1]] += y[j]
#                 score_map_diff[:, xs:xs+patch_size[0], ys:ys+patch_size[1]] += y_diff[j]
#                 cnt[xs:xs+patch_size[0], ys:ys+patch_size[1]] += 1
    
#     # Average and threshold (all on GPU)
#     score_map = score_map / cnt.unsqueeze(0)
#     score_map_diff = score_map_diff / cnt.unsqueeze(0)
    
#     label_map = (score_map[0] > 0.5).to(torch.uint8)
#     label_map_diff = (score_map_diff[0] > 0.5).to(torch.uint8)
    
#     # Remove padding
#     if add_pad:
#         label_map = label_map[wl_pad:wl_pad+w, hl_pad:hl_pad+h]
#         label_map_diff = label_map_diff[wl_pad:wl_pad+w, hl_pad:hl_pad+h]
#         score_map = score_map[:, wl_pad:wl_pad+w, hl_pad:hl_pad+h]
#         score_map_diff = score_map_diff[:, wl_pad:wl_pad+w, hl_pad:hl_pad+h]
    
#     return label_map, label_map_diff, score_map, score_map_diff

@torch.no_grad()
def test_single_case_mms(
    model,
    image_1,
    image_2,
    stride_x,
    stride_y,
    patch_size,
    num_classes=1,        # ignored for score_map shape, kept for compatibility
    batch_size=32,
    separate_timepoints=True,
):
    """Fast version with batched inference, returning lesion prob maps."""
    c, w, h = image_1.shape
    
    # ----- padding -----
    add_pad = False
    w_pad = max(0, patch_size[0] - w)
    h_pad = max(0, patch_size[1] - h)
    add_pad = (w_pad > 0 or h_pad > 0)
    
    if add_pad:
        wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
        hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2
        pad_dims = (hl_pad, hr_pad, wl_pad, wr_pad)
        image_1 = F.pad(image_1, pad_dims, "constant", 0)
        image_2 = F.pad(image_2, pad_dims, "constant", 0)
    else:
        wl_pad = wr_pad = hl_pad = hr_pad = 0
    
    c, ww, hh = image_1.shape
    sx = math.ceil((ww - patch_size[0]) / stride_x) + 1
    sy = math.ceil((hh - patch_size[1]) / stride_y) + 1
    
    device = image_1.device
    
    # Single-channel lesion probability maps: [1, ww, hh]
    score_map = torch.zeros((1, ww, hh), dtype=torch.float32, device=device)
    score_map_diff = torch.zeros((1, ww, hh), dtype=torch.float32, device=device)
    cnt = torch.zeros((ww, hh), dtype=torch.float32, device=device)
    
    patches_1, patches_2, locations = [], [], []
    
    for x in range(sx):
        xs = min(stride_x * x, ww - patch_size[0])
        for y in range(sy):
            ys = min(stride_y * y, hh - patch_size[1])
            
            patch_1 = image_1[:, xs:xs + patch_size[0], ys:ys + patch_size[1]]
            patch_2 = image_2[:, xs:xs + patch_size[0], ys:ys + patch_size[1]]
            
            patches_1.append(patch_1)
            patches_2.append(patch_2)
            locations.append((xs, ys))
    
    patches_1 = torch.stack(patches_1, dim=0)  # (N, C, H, W)
    patches_2 = torch.stack(patches_2, dim=0)  # (N, C, H, W)
    num_patches = len(patches_1)
    
    with torch.inference_mode():
        for i in range(0, num_patches, batch_size):
            end_idx = min(i + batch_size, num_patches)
            batch_patches_1 = patches_1[i:end_idx].to(device)
            batch_patches_2 = patches_2[i:end_idx].to(device)
            
            # (B, 2, C, H, W) or (B, 2C, H, W)
            if separate_timepoints:
                batch_input = torch.stack([batch_patches_1, batch_patches_2], dim=1)
            else:
                batch_input = torch.cat([batch_patches_1, batch_patches_2], dim=1)
            
            with torch.cuda.amp.autocast():
                y_main, y_diff = model(batch_input)       # both [B, C, H, W]
            y_main = F.softmax(y_main, dim=1)[:, 1:2, :, :]   # lesion proba: [B,1,H,W]
            y_diff = F.softmax(y_diff, dim=1)[:, 1:2, :, :]   # [B,1,H,W]
            
            for j, (xs, ys) in enumerate(locations[i:end_idx]):
                score_map[0, xs:xs+patch_size[0], ys:ys+patch_size[1]] += y_main[j, 0]
                score_map_diff[0, xs:xs+patch_size[0], ys:ys+patch_size[1]] += y_diff[j, 0]
                cnt[xs:xs+patch_size[0], ys:ys+patch_size[1]] += 1
    
    score_map = score_map / cnt.unsqueeze(0)        # [1, ww, hh]
    score_map_diff = score_map_diff / cnt.unsqueeze(0)
    
    # Simple label maps if you still need them elsewhere
    label_map = (score_map[0] > 0.5).to(torch.uint8)
    label_map_diff = (score_map_diff[0] > 0.5).to(torch.uint8)
    
    if add_pad:
        label_map = label_map[wl_pad:wl_pad + w, hl_pad:hl_pad + h]
        label_map_diff = label_map_diff[wl_pad:wl_pad + w, hl_pad:hl_pad + h]
        score_map = score_map[:, wl_pad:wl_pad + w, hl_pad:hl_pad + h]
        score_map_diff = score_map_diff[:, wl_pad:wl_pad + w, hl_pad:hl_pad + h]
    
    return label_map, label_map_diff, score_map, score_map_diff  # score_*: [1,H,W]


def var_all_case_mms(model, loader, num_classes, epoch, patch_size=(80, 80), 
                     stride_xy=18, stride_z=4, device='cuda', batch_size=32):
    eps = 1e-6
    total_dice = 0.0
    total_dice_diff = 0.0
    
    # Move model once
    model = model.to(device)
    model.eval()
    
    for i, batch in enumerate(loader):
        images, label, label_diff = batch
        images = images.to(device)  
        if images.ndim == 5:
            # (b, 2, c, H, W)
            # split along the time dimension
            image_1, image_2 = images.squeeze(0).unbind(dim=0)

        elif images.ndim == 4:
            # (b, 2c, H, W)
            b, ch, H, W = images.shape
            assert ch % 2 == 0, "Expected even #channels for (b, 2c, H, W) format"
            c = ch // 2
            image_1 = images[0, :c, :, :]            # (b, c, H, W)
            image_2 = images[0, c:, :, :]            # (b, c, H, W)

        else:
            raise ValueError(f"Unexpected images shape: {images.shape}")

        label = torch.argmax(label, dim=1).squeeze(0).to(device)
        label_diff = torch.argmax(label_diff, dim=1).squeeze(0).to(device)
        
        # segform change
        prediction, prediction_diff, _, _ = test_single_case_mms(
            model, image_1, image_2, stride_xy, stride_xy, patch_size, 
            num_classes=num_classes, batch_size=batch_size, separate_timepoints=False
        )
        
        # if i % 100 == 0:
        #     log_predictions_to_wandb(image_1, image_2, prediction, prediction_diff, 
        #                             label, label_diff, epoch, i)
        
        # Compute Dice (vectorized on GPU)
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

def var_all_case(model, loader, num_classes, epoch, patch_size=(80, 80), stride_xy=18, stride_z=4, device='cuda'):

    eps = 1e-6
    total_dice = 0.0
    for i, batch in enumerate(loader):
        images, label = batch
        image_1, image_2 = images.squeeze(0).unbind(dim=0)
        image_1, image_2 = image_1.to(device), image_2.to(device)
        label = torch.argmax(label, dim=1).squeeze(0).to(device)
        model = model.to(device)

        prediction, _ = test_single_case_all(model, image_1, image_2, stride_xy, stride_z, patch_size, num_classes=num_classes)
        prediction = prediction.to(device)

        # if i%100 == 0:
        #     log_predictions_to_wandb(image_1, image_2, prediction, label, epoch, i)

        if prediction.sum().item() == 0:
            dice = 0.0
        else:
            # compute Dice on GPU
            pred_f = prediction.float()
            gt_f   = label.float()
            inter  = (pred_f * gt_f).sum()
            denom  = pred_f.sum() + gt_f.sum()
            dice_t = (2.0 * inter + eps) / (denom + eps)
            dice   = float(dice_t)
            
        total_dice += dice
    avg_dice = total_dice / len(loader)
    return avg_dice

# def test_single_case_all(model, image_1, image_2, stride_x, stride_y, patch_size, num_classes=1):
#     w, h = image_1.shape
#     # if the size of image is less than patch_size, then padding it
#     add_pad = False
#     if w < patch_size[0]:
#         w_pad = patch_size[0]-w
#         add_pad = True
#     else:
#         w_pad = 0
#     if h < patch_size[1]:
#         h_pad = patch_size[1]-h
#         add_pad = True
#     else:
#         h_pad = 0

#     wl_pad, wr_pad = w_pad//2,w_pad-w_pad//2
#     hl_pad, hr_pad = h_pad//2,h_pad-h_pad//2

#     if add_pad:
#         pad_dims = (hl_pad, hr_pad, wl_pad, wr_pad)
#         image_1 = F.pad(image_1, pad_dims, "constant", 0)
#         image_2 = F.pad(image_2, pad_dims, "constant", 0)
#     ww, hh = image_1.shape

#     sx = math.ceil((ww - patch_size[0]) / stride_x) + 1
#     sy = math.ceil((hh - patch_size[1]) / stride_y) + 1

#     # print("{}, {}, {}".format(sx, sy, sz))
#     score_map = torch.zeros((num_classes, ) + image_1.shape, dtype=torch.float32)
#     cnt = torch.zeros(image_1.shape, dtype=torch.float32)

#     for x in range(0, sx):
#         xs = min(stride_x*x, ww-patch_size[0])
#         for y in range(0, sy):
#                 ys = min(stride_y * y,hh-patch_size[1])
#                 test_patch_1 = image_1[xs:xs+patch_size[0], ys:ys+patch_size[1]]
#                 test_patch_1 = test_patch_1.unsqueeze(0).unsqueeze(0).float()
#                 test_patch_2 = image_2[xs:xs+patch_size[0], ys:ys+patch_size[1]]
#                 test_patch_2 = test_patch_2.unsqueeze(0).unsqueeze(0).float()
#                 test_patch = torch.cat([test_patch_1, test_patch_2], dim=1)

#                 with torch.no_grad():
#                     y = model(test_patch)
#                     y = F.softmax(y, dim=1)
#                 y = y.cpu().data.numpy()
#                 y = y[0,1,:,:]
#                 score_map[:, xs:xs+patch_size[0], ys:ys+patch_size[1]] \
#                   = score_map[:, xs:xs+patch_size[0], ys:ys+patch_size[1]] + y
#                 cnt[xs:xs+patch_size[0], ys:ys+patch_size[1]] \
#                   = cnt[xs:xs+patch_size[0], ys:ys+patch_size[1]] + 1

#     score_map = score_map/cnt.unsqueeze(0)
#     label_map = (score_map[0]>0.5).to(torch.uint8)
#     if add_pad:
#         label_map = label_map[wl_pad:wl_pad+w,hl_pad:hl_pad+h]
#         score_map = score_map[:,wl_pad:wl_pad+w,hl_pad:hl_pad+h]
#     return label_map, score_map

def test_single_case_all(
    model, image_1, image_2,
    stride_x, stride_y,
    patch_size,
    num_classes=1
):
    w, h = image_1.shape
    add_pad = False

    if w < patch_size[0]:
        w_pad = patch_size[0] - w
        add_pad = True
    else:
        w_pad = 0

    if h < patch_size[1]:
        h_pad = patch_size[1] - h
        add_pad = True
    else:
        h_pad = 0

    wl_pad, wr_pad = w_pad // 2, w_pad - w_pad // 2
    hl_pad, hr_pad = h_pad // 2, h_pad - h_pad // 2

    if add_pad:
        pad_dims = (hl_pad, hr_pad, wl_pad, wr_pad)
        image_1 = F.pad(image_1, pad_dims, "constant", 0)
        image_2 = F.pad(image_2, pad_dims, "constant", 0)

    ww, hh = image_1.shape

    sx = math.ceil((ww - patch_size[0]) / stride_x) + 1
    sy = math.ceil((hh - patch_size[1]) / stride_y) + 1

    # score_map: [1, H, W] – single-channel lesion probability
    score_map = torch.zeros((1,) + image_1.shape, dtype=torch.float32)
    cnt = torch.zeros(image_1.shape, dtype=torch.float32)

    device = next(model.parameters()).device

    for x in range(sx):
        xs = min(stride_x * x, ww - patch_size[0])
        for y in range(sy):
            ys = min(stride_y * y, hh - patch_size[1])

            test_patch_1 = image_1[xs:xs + patch_size[0], ys:ys + patch_size[1]]
            test_patch_1 = test_patch_1.unsqueeze(0).unsqueeze(0).float()  # [1,1,H,W]

            test_patch_2 = image_2[xs:xs + patch_size[0], ys:ys + patch_size[1]]
            test_patch_2 = test_patch_2.unsqueeze(0).unsqueeze(0).float()  # [1,1,H,W]

            test_patch = torch.cat([test_patch_1, test_patch_2], dim=1).to(device)  # [1,2,H,W]

            with torch.no_grad():
                y = model(test_patch)         # [1, C, H, W]
                y = F.softmax(y, dim=1)       # probs

            y = y.cpu().data.numpy()         # [1, C, H, W]
            # take lesion class channel 1
            y_lesion = y[0, 1, :, :]         # [H, W]

            # accumulate into single-channel score map
            score_map[0, xs:xs + patch_size[0], ys:ys + patch_size[1]] += torch.from_numpy(y_lesion)
            cnt[xs:xs + patch_size[0], ys:ys + patch_size[1]] += 1

    score_map = score_map / cnt.unsqueeze(0)  # [1, H, W] probs in [0,1]
    label_map = (score_map[0] > 0.5).to(torch.uint8)  # basic binarization

    if add_pad:
        label_map = label_map[wl_pad:wl_pad + w, hl_pad:hl_pad + h]
        score_map = score_map[:, wl_pad:wl_pad + w, hl_pad:hl_pad + h]

    return label_map, score_map  # score_map: [1,H,W]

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