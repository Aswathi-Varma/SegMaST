import torch
import torch.nn.functional as F
from torch import nn
from monai.losses import DiceFocalLoss

import torch
import torch.nn as nn
import torch.nn.functional as F

class CustomDiceFocalLoss3D(nn.Module):
    """
    Dual-head Dice-Focal loss for 3D segmentation, with num_zero sampling on the diff head.
    
    - Head 1: baseline mask        -> loss_base
    - Head 2: progression (diff)   -> loss_diff (with num_zero logic)

    This allows training with datasets containing many zero-progression samples.
    """
    def __init__(self, include_background=True, softmax=True, reduction='none',
                 device='cuda:0', num_zero=2):
        super().__init__()
        self.device = device
        self.num_zero = num_zero

        self.dice_loss = DiceFocalLoss(
            include_background=include_background,
            softmax=softmax,
            reduction=reduction,
            to_onehot_y=False,
            batch=False,
            lambda_dice=1.0,
            lambda_focal=0.5,
            gamma=2.0,
            smooth_nr=0.0,
            smooth_dr=1e-5,
        ).to(device)

    def forward(self, output_base, output_diff, target_base, target_diff):
        """
        output_base / target_base: [B, C, D, H, W]
        output_diff / target_diff: [B, C, D, H, W]
        """

        # -------------------------
        # Base head loss
        # -------------------------
        loss_base = self.dice_loss(output_base, target_base)
        if loss_base.ndim > 1:
            loss_base = loss_base.mean(dim=1)  # [B]

        # -------------------------
        # Diff head loss (with empty-mask logic)
        # -------------------------
        loss_diff = self.dice_loss(output_diff, target_diff)
        if loss_diff.ndim > 1:
            loss_diff = loss_diff.mean(dim=1)  # [B]

        # Detect samples with foreground in target_diff
        # Assumes channel 0 = background
        has_fg = (target_diff[:, 1:].sum(dim=(1, 2, 3, 4)) > 0)  # [B]
        loss_nonzero = loss_diff[has_fg]
        loss_zero    = loss_diff[~has_fg]

        # Keep up to K zero-progression samples
        if loss_zero.numel() > 0:
            k = min(self.num_zero, loss_zero.shape[0])
            idx = torch.randperm(loss_zero.shape[0], device=loss_diff.device)[:k]
            loss_zero = loss_zero[idx]

        # Merge losses
        if loss_nonzero.numel() and loss_zero.numel():
            loss_diff_final = torch.cat([loss_nonzero, loss_zero], dim=0).mean()
        elif loss_nonzero.numel():
            loss_diff_final = loss_nonzero.mean()
        elif loss_zero.numel():
            loss_diff_final = loss_zero.mean()
        else:
            loss_diff_final = loss_diff.mean()  # fallback

        # -------------------------
        # Total loss
        # -------------------------
        total = loss_base.mean() + loss_diff_final

        return total, loss_base.mean(), loss_diff_final


class CustomDiceLoss3D(nn.Module):
    def __init__(self, include_background=True, softmax=True, reduction='none', device='cuda:0'):
        """
        Custom Dice Loss for models with two output heads.
        
        Args:
            include_background (bool): Whether to include background class in loss computation.
            softmax (bool): Whether to apply softmax.
            reduction (str): Reduction type ('none' for sample-wise computation).
            device (str): Device to run the loss function on.
        """
        super(CustomDiceLoss3D, self).__init__()
        self.device = device
        self.num_zero = 2
        self.dice_loss = DiceFocalLoss(
                        include_background=include_background,
                        softmax=softmax,
                        reduction=reduction,
                        to_onehot_y=False,
                        batch=False,
                        lambda_dice=1.0,
                        lambda_focal=0.5,
                        gamma=2.0,
                        smooth_nr=1e-5,
                        smooth_dr=1e-5,
                        ).to(device)

    def forward(self, output_diff, target_diff):
        # loss: shape [B, C] (common) or [B]; make it [B]
        loss = self.dice_loss(output_diff, target_diff)
        if loss.ndim > 1:
            loss = loss.mean(dim=1)  # average over classes -> [B]

        # has any non-background? (use one-hot directly, faster than argmax)
        # assumes target_diff shape [B, C, H, W, D], background=channel 0
        has_fg = target_diff[:, 1:].sum(dim=(1, 2, 3, 4)) > 0  # [B]

        # separate
        loss_nonzero = loss[has_fg]
        loss_zero    = loss[~has_fg]

        # keep up to K zero cases (random or hardest; choose one)
        if loss_zero.numel():
            k = min(self.num_zero, loss_zero.shape[0])
            # Option A: random zeros
            idx = torch.randperm(loss_zero.shape[0], device=loss.device)[:k]
            loss_zero = loss_zero[idx]

        if loss_nonzero.numel() and loss_zero.numel():
            return torch.cat([loss_nonzero, loss_zero], dim=0).mean()
        if loss_nonzero.numel():
            return loss_nonzero.mean()
        # only zeros this step
        return loss_zero.mean() if loss_zero.numel() else loss.mean()

class CustomDiceFocalLoss(nn.Module):
    def __init__(self, include_background=True, softmax=True, reduction='none', device='cuda:0', num_zero=16):
        """
        Custom Dice-Focal Loss for models with two output heads.
        
        Args:
            include_background (bool): Whether to include background class in loss computation.
            softmax (bool): Whether to apply softmax.
            reduction (str): Reduction type ('none' for sample-wise computation).
            device (str): Device to run the loss function on.
            num_zero (int): Number of zero-loss elements to retain in loss2.
        """
        super(CustomDiceFocalLoss, self).__init__()
        self.dice_focal_loss = DiceFocalLoss(include_background=include_background, softmax=softmax, reduction='none').to(device)
        self.num_zero = num_zero

    def forward(self, output, output_diff, target, target_diff):
        output = output.squeeze()
        output_diff = output_diff.squeeze()
        target = target.squeeze()
        target_diff = target_diff.squeeze()

        loss1 = self.dice_focal_loss(output, target)  # Shape: [batch_size, ...]
        loss2 = self.dice_focal_loss(output_diff, target_diff)  # Shape: [batch_size, ...]

        # Convert one-hot target_diff to class indices
        target_diff_indices = torch.argmax(target_diff, dim=1, keepdim=True)  # Shape: [batch_size, 1, h, w]

        # Compute sample-wise mask (True if target_diff has any nonzero value, else False)
        mask = (target_diff_indices.sum(dim=(1, 2, 3)) > 0)  # Shape: [batch_size]

        # Separate nonzero and zero elements
        loss2_nonzero = loss2[mask]  # Loss values where target_diff has nonzero elements
        loss2_zero = loss2[~mask]  # Loss values where target_diff is all zeros

        # Retain `num_zero` elements from zero-loss samples (randomly selected)
        if loss2_zero.numel() > self.num_zero:
            zero_indices = torch.randperm(loss2_zero.shape[0])[:self.num_zero]
            loss2_zero = loss2_zero[zero_indices]

        # Combine filtered loss2 values
        loss2_filtered = torch.cat([loss2_nonzero, loss2_zero], dim=0) if loss2_zero.numel() > 0 else loss2_nonzero

        # Aggregate losses properly
        total_loss = loss1.mean() + (loss2_filtered.mean() if loss2_filtered.numel() > 0 else 0)

        return total_loss, loss1.mean(), loss2_filtered.mean() if loss2_filtered.numel() > 0 else 0

class CustomDiceLoss(nn.Module):
    def __init__(self, include_background=True, softmax=True, reduction='none', device='cuda:0'):
        """
        Custom Dice Loss for 2D models with two output heads.

        Args:
            include_background (bool): Whether to include background class in loss computation.
            softmax (bool): Whether to apply softmax.
            reduction (str): Reduction type ('none' for sample-wise computation).
            device (str): Device to run the loss function on.
        """
        super(CustomDiceLoss, self).__init__()
        self.device = device
        self.num_zero = 8
        self.dice_loss = DiceFocalLoss(
            include_background=include_background,
            softmax=softmax,
            reduction=reduction,
            to_onehot_y=False,
            batch=False,
            lambda_dice=1.0,
            lambda_focal=0.5,
            gamma=2.0,
            smooth_nr=0.0,
            smooth_dr=1e-5,
        ).to(device)

    def forward(self, output_diff, target_diff):

        loss = self.dice_loss(output_diff, target_diff)
        if loss.ndim > 1:
            loss = loss.mean(dim=1)  # average over classes -> [B]

        # assumes target_diff shape [B, C, H, W], background=channel 0
        has_fg = target_diff[:, 1:].sum(dim=(1, 2, 3)) > 0  # [B]

        # separate
        loss_nonzero = loss[has_fg]
        loss_zero    = loss[~has_fg]

        # keep up to K zero cases
        if loss_zero.numel():
            k = min(self.num_zero, loss_zero.shape[0])
            idx = torch.randperm(loss_zero.shape[0], device=loss.device)[:k]
            loss_zero = loss_zero[idx]

        if loss_nonzero.numel() and loss_zero.numel():
            return torch.cat([loss_nonzero, loss_zero], dim=0).mean()
        if loss_nonzero.numel():
            return loss_nonzero.mean()
        return loss_zero.mean() if loss_zero.numel() else loss.mean()

class SimpleDiceFocalLoss(nn.Module):
    def __init__(self, include_background=True, softmax=True, reduction='none', device='cuda:0'):
        """
        Custom Dice-Focal Loss for models with two output heads.
        
        Args:
            include_background (bool): Whether to include background class in loss computation.
            softmax (bool): Whether to apply softmax.
            reduction (str): Reduction type ('none' for sample-wise computation).
            device (str): Device to run the loss function on.
        """
        super(SimpleDiceFocalLoss, self).__init__()
        self.dice_focal_loss = DiceFocalLoss(include_background=include_background, softmax=softmax, reduction='mean').to(device)

    def forward(self, output, output_diff, target, target_diff):
        if output.dim() == 4:
            output, output_diff = output.squeeze(), output_diff.squeeze()
            target, target_diff = target.squeeze(), target_diff.squeeze()

        loss1 = self.dice_focal_loss(output, target)
        loss2 = self.dice_focal_loss(output_diff, target_diff)
        
        total_loss = loss1 + loss2
        return total_loss, loss1, loss2

# class CustomDiceFocalLoss(nn.Module):
#     def __init__(self, include_background=True, softmax=True, reduction='none', device='cuda:0', num_zero=10):
#         """
#         Custom Dice-Focal Loss for models with two output heads.
        
#         Args:
#             include_background (bool): Whether to include background class in loss computation.
#             softmax (bool): Whether to apply softmax.
#             reduction (str): Reduction type ('none' for sample-wise computation).
#             device (str): Device to run the loss function on.
#             num_zero (int): Number of zero-loss elements to retain in loss2.
#         """
#         super(CustomDiceFocalLoss, self).__init__()
#         self.dice_focal_loss = DiceFocalLoss(include_background=include_background, softmax=softmax, reduction='none').to(device)
#         self.num_zero = num_zero

#     def forward(self, output, output_diff, target, target_diff):
#         output = output.squeeze()
#         output_diff = output_diff.squeeze()
#         target = target.squeeze()
#         target_diff = target_diff.squeeze()

#         loss1 = self.dice_focal_loss(output, target)  # Shape: [batch_size, ...]
#         loss2 = self.dice_focal_loss(output_diff, target_diff)  # Shape: [batch_size, ...]

#         # assuming channel 1 is lesion / progression
#         fg = target_diff[:, 1, ...]                      # [B, H, W] or [B, D, H, W]
#         mask = (fg.sum(dim=tuple(range(1, fg.ndim))) > 0)  # [B], True if any lesion

#         # Separate nonzero and zero elements
#         loss2_nonzero = loss2[mask]  # Loss values where target_diff has nonzero elements
#         loss2_zero = loss2[~mask]  # Loss values where target_diff is all zeros

#         # Retain `num_zero` elements from zero-loss samples (randomly selected)
#         if loss2_zero.numel() > self.num_zero:
#             zero_indices = torch.randperm(loss2_zero.shape[0])[:self.num_zero]
#             loss2_zero = loss2_zero[zero_indices]

#         # Combine filtered loss2 values
#         loss2_filtered = torch.cat([loss2_nonzero, loss2_zero], dim=0) if loss2_zero.numel() > 0 else loss2_nonzero

#         # Aggregate losses properly
#         total_loss = loss1.mean() + (loss2_filtered.mean() if loss2_filtered.numel() > 0 else 0)

#         return total_loss, loss1.mean(), loss2_filtered.mean() if loss2_filtered.numel() > 0 else 0


    
class DualLoss(nn.Module):
    def __init__(self, epsilon=1e-6, min_size=4, kernel_size=3, alpha=0.7, beta=0.3, tversky_weight=0.5):
        super(DualLoss, self).__init__()
        self.epsilon = epsilon
        self.min_size = min_size
        self.kernel_size = kernel_size
        self.alpha = alpha  # Weight for false positives in Tversky loss
        self.beta = beta    # Weight for false negatives in Tversky loss
        self.tversky_weight = tversky_weight  # Weight for Tversky loss in compound loss
        self.bce_weight = 1 - tversky_weight  # Weight for BCE loss in compound loss

    def dicebceloss(self, pred, mask, epsilon=1e-6):
        """
        Compute the weighted Dice BCE loss for a given prediction and mask.
        """
        mask = mask.squeeze(1).float()
        pred = pred.squeeze(1).float()

        # Compute the weighted mask using average pooling
        weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
        
        # Binary cross-entropy with logits, weighted by weit
        wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
        wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

        return wbce.mean()

    def tverskyloss(self, pred, mask, epsilon=1e-6):
        """
        Compute the Tversky loss for a given prediction and mask.
        """
        pred = torch.sigmoid(pred).squeeze(1).float()
        mask = mask.squeeze(1).float()

        # True positives, false positives, and false negatives
        tp = (pred * mask).sum(dim=(2,3))
        fp = ((1 - mask) * pred).sum(dim=(2,3))
        fn = (mask * (1 - pred)).sum(dim=(2,3))

        # Tversky index
        tversky = (tp + epsilon) / (tp + self.alpha * fp + self.beta * fn + epsilon)

        # Tversky loss
        return (1 - tversky).mean()

    def compound_loss(self, pred, mask):
        """
        Combine Tversky loss and BCE loss into a compound loss.
        """
        bce = self.dicebceloss(pred, mask)
        tversky = self.tverskyloss(pred, mask)
        return self.bce_weight * bce + self.tversky_weight * tversky

    def forward(self, outputs, outputs_diff, targets, targets_diff):
        """
        Compute the combined loss for the first timepoint (tp1) and change segmentation masks (diff).
        """
        # Compound loss for each output
        loss1 = self.compound_loss(outputs, targets)
        loss2 = self.compound_loss(outputs_diff, targets_diff)

        # Total loss
        loss = loss1 + loss2

        return loss, loss1, loss2


class FocalLoss(nn.Module):
    def __init__(self, epsilon=1e-6, min_size=4, kernel_size=3):
        super(FocalLoss, self).__init__()
        self.epsilon = epsilon
        self.min_size = min_size
        self.kernel_size = kernel_size
        self.a = 0
        self.alpha = 1
        self.gamma = 1

    def focalloss(self, pred, mask):
        """
        Compute the weighted Dice BCE loss for a given prediction and mask.
        """
        mask = mask.squeeze(1).float()
        pred = pred.squeeze(1).float()

        weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)

        bce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none', pos_weight=weit)

        pt = torch.exp(-bce) # prevents nans when probability 0
        F_loss = self.alpha * (1-pt)**self.gamma * bce

        return F_loss.mean()

    def forward(self, outputs, outputs_diff, targets, targets_diff):
        """
        Compute the combined loss for the first timepoint (tp1) and change segmentation masks (diff).
        """

        loss1 = self.focalloss(outputs, targets)
        loss2 = self.focalloss(outputs_diff, targets_diff)

        loss = loss1 + loss2

        return loss, loss1, loss2


class StructureLoss(nn.Module):
    def __init__(self, epsilon=1e-6, min_size=4, kernel_size=3):
        super(StructureLoss, self).__init__()
        self.epsilon = epsilon
        self.min_size = min_size
        self.kernel_size = kernel_size
        self.a = 0.5

    def dicebceloss(self, pred, mask, epsilon=1e-6):
        """
        Compute the weighted Dice BCE loss for a given prediction and mask.
        """
        mask = mask.squeeze(1).float()
        pred = pred.squeeze(1).float()

        # Compute the weighted mask using average pooling
        weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
        
        # Binary cross-entropy with logits, weighted by weit
        wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
        wbce = (weit * wbce).sum(dim=(2,3)) / weit.sum(dim=(2,3))

        # Sigmoid activation to get predicted probabilities
        pred = torch.softmax(pred, dim=1)
        
        # Compute intersection and union for dice calculation
        inter = ((pred * mask) * weit).sum(dim=(2,3))
        union = ((pred + mask) * weit).sum(dim=(2,3))
        
        # Calculate weighted Dice coefficient
        dice = 1 - (2 * inter + epsilon) / (union + inter + epsilon)

        #Return the combined loss
        return (dice + wbce).mean()
    def forward(self, outputs, outputs_diff, targets, targets_diff):
        """
        Compute the combined loss for the first timepoint (tp1) and change segmentation masks (diff).
        """

        loss1 = self.dicebceloss(outputs, targets)
        loss2 = self.dicebceloss(outputs_diff, targets_diff)

        loss = loss1 + loss2

        return loss, loss1, loss2        
        

class StructureLoss3D(nn.Module):
    def __init__(self, epsilon=1e-6, min_size=4, kernel_size=3):
        super(StructureLoss3D, self).__init__()
        self.epsilon = epsilon
        self.min_size = min_size
        self.kernel_size = kernel_size
        self.a = 0.5

    def dicebceloss(self, pred, mask, epsilon=1e-6):
        """
        Compute the weighted Dice BCE loss for a given prediction and mask.
        """
        mask = mask.float()
        pred = pred.float()

        # Compute the weighted mask using average pooling
        weit = 1 + 5 * torch.abs(F.avg_pool3d(mask, kernel_size=31, stride=1, padding=15) - mask)
        
        # Binary cross-entropy with logits, weighted by weit
        wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
        #wbce = (weit * wbce).sum(dim=(2,3,4)) / weit.sum(dim=(2,3,4))

        # # Sigmoid activation to get predicted probabilities
        # pred = torch.sigmoid(pred)
        
        # # Compute intersection and union for dice calculation
        # inter = ((pred * mask) * weit).sum(dim=(2,3,4))
        # union = ((pred + mask) * weit).sum(dim=(2,3,4))
        
        # # Calculate weighted Dice coefficient
        # dice = 1 - (2 * inter + epsilon) / (union + inter + epsilon)

        # Return the combined loss
        return (wbce).mean()

    def forward(self, outputs, targets):
        """
        Compute the combined loss for the first timepoint (tp1) and change segmentation masks (diff).
        """

        loss1 = self.dicebceloss(outputs, targets)
        #loss2 = self.dicebceloss(outputs_diff, targets_diff)

        #loss = self.a*loss1 + (1-self.a)*loss2

        return loss1

def mask_iou(pred, target, averaged=True):
    """
    param: pred of size [N x H x W]
    param: target of size [N x H x W]
    """

    assert len(pred.shape) == 3 and pred.shape == target.shape

    N = pred.size(0)

    inter = torch.min(pred, target).sum(2).sum(1)
    union = torch.max(pred, target).sum(2).sum(1)

    iou = inter / union

    if averaged:
        iou = torch.mean(iou)

    return iou

def binary_entropy_loss(pred, target, num_object, eps=0.001, ref=None):

    ce = - 1.0 * target * torch.log(pred + eps) - (1 - target) * torch.log(1 - pred + eps)

    loss = torch.mean(ce)

    # TODO: training with bootstrapping

    return loss

def cross_entropy_loss(pred, mask, num_object, bootstrap=0.4, ref=None):

    # pred: [N x K x H x W]
    # mask: [N x K x H x W] one-hot encoded
    N, _, H, W = mask.shape

    pred = -1 * torch.log(pred)
    # loss = torch.sum(pred[:, :num_object+1] * mask[:, :num_object+1])
    # loss = loss / (H * W * N)

    # bootstrap
    num = int(H * W * bootstrap)
    ce = pred[:, :num_object+1] * mask[:, :num_object+1]
    if ref is not None:
        valid = torch.sum(ref.view(ref.shape[0], ref.shape[1], -1), dim=-1) > 0
        valid = valid.float().unsqueeze(2).unsqueeze(3)
        ce *= valid

    loss = torch.sum(ce, dim=1).view(N, -1)
    mloss, _ = torch.sort(loss, dim=-1, descending=True)
    loss = torch.mean(mloss[:, :num])

    return loss

def mask_iou_loss(pred, mask, num_object, ref=None):

    N, K, H, W = mask.shape
    loss = torch.zeros(1).to(pred.device)
    start = 0 if K == num_object else 1

    if ref is not None:
        valid = torch.sum(ref.view(ref.shape[0], ref.shape[1], -1), dim=-1) > 0

    for i in range(N):
        obj_loss = (1.0 - mask_iou(pred[i, start:num_object+start], mask[i, start:num_object+start], averaged=False))
        if ref is not None:
            obj_loss = obj_loss[valid[i, start:]]

        loss += torch.mean(obj_loss)

    loss = loss / N
    return loss

def smooth_l1_loss(pred, target, gamma=0.075):

    diff = torch.abs(pred-target)
    diff[diff>gamma] -= gamma / 2
    diff[diff<=gamma] *= diff[diff<=gamma] / (2 * gamma)

    return torch.mean(diff)





