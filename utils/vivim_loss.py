import torch
import torch.nn.functional as F
from torch import nn
from scipy.ndimage import gaussian_filter
from skimage import measure, morphology
import numpy as np

class StructureLoss(nn.Module):
    def __init__(self, epsilon=1e-6, min_size=4, kernel_size=3):
        super(StructureLoss, self).__init__()
        self.epsilon = epsilon
        self.min_size = min_size
        self.kernel_size = kernel_size

    def dicebceloss(self, pred, mask, epsilon=1e-6):
        """
        Compute the weighted Dice BCE loss for a given prediction and mask.
        """
        # Compute the weighted mask using average pooling
        weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
        
        # Binary cross-entropy with logits, weighted by weit
        wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
        wbce = (weit * wbce).sum(dim=(2,3)) / weit.sum(dim=(2,3))

        # Sigmoid activation to get predicted probabilities
        pred = torch.sigmoid(pred)
        
        # Compute intersection and union for IoU calculation
        inter = ((pred * mask) * weit).sum(dim=(2,3))
        union = ((pred + mask) * weit).sum(dim=(2,3))
        
        # Calculate weighted Dice coefficient
        dice = 1 - (2 * inter + epsilon) / (union + inter + epsilon)

        # Return the combined loss
        return (wbce + dice).mean()

    def gaussian_blur(self, inputs):
        """
        Apply Gaussian blur using a dynamically created kernel.

        Parameters:
        inputs (torch.Tensor): Tensor of shape (B, 1, H, W).

        Returns:
        torch.Tensor: Blurred tensor of shape (B, 1, H, W).
        """
        B, C, H, W = inputs.shape
        # Create a 2D Gaussian kernel
        sigma = self.kernel_size / 3
        kernel_radius = self.kernel_size // 2
        x = torch.arange(-kernel_radius, kernel_radius + 1, device=inputs.device, dtype=torch.float32)
        gauss_kernel_1d = torch.exp(-0.5 * (x / sigma) ** 2)
        gauss_kernel_1d /= gauss_kernel_1d.sum()

        # Create 2D Gaussian kernel by outer product
        gauss_kernel_2d = torch.outer(gauss_kernel_1d, gauss_kernel_1d)
        gauss_kernel_2d = gauss_kernel_2d.expand(C, 1, self.kernel_size, self.kernel_size).to(inputs)

        # Apply the Gaussian kernel using depthwise convolution
        inputs_padded = F.pad(inputs, (kernel_radius, kernel_radius, kernel_radius, kernel_radius), mode='reflect')
        blurred = F.conv2d(inputs_padded, gauss_kernel_2d, groups=C)
        return blurred

    
    def threshold(self, diff, threshold=0.5):
        """
        Threshold the difference mask to obtain binary predictions.

        Parameters:
        diff (torch.Tensor): Difference mask of shape (batch, 1, H, W).

        Returns:
        torch.Tensor: Binary predictions obtained by thresholding the difference mask.
        """
        diff = torch.sigmoid(diff)
        return (diff > threshold).float()


    def forward(self, outputs, targets):
        """
        Compute the combined loss for the first timepoint (tp1), second timepoint (tp2),
        and the difference (tp1 - tp2) with postprocessing applied to the difference masks.
        """
        # Split the outputs and targets into the first and second timepoints
        outputs_1, outputs_2 = outputs[:, 0], outputs[:, 1]
        targets_1, targets_2 = targets[:, 0], targets[:, 1]

        # Calculate the loss for the first timepoint (tp1)
        loss_1 = self.dicebceloss(outputs_1, targets_1)

        # Calculate the loss for the second timepoint (tp2)
        loss_2 = self.dicebceloss(outputs_2, targets_2)

        # Calculate the difference mask (absolute difference between tp1 and tp2)
        diff_target = torch.abs(targets_1 - targets_2)
        diff_outputs = torch.abs(outputs_1 - outputs_2)

        # Apply postprocessing to the difference masks
        diff_outputs = self.gaussian_blur(diff_outputs)

        # Calculate the loss for the difference mask (diff)
        loss_diff = self.dicebceloss(diff_outputs, diff_target)

        # Combine the three losses (tp1, tp2, and diff)
        total_loss = (loss_1 + loss_2 + loss_diff)/3

        diff_outputs = self.threshold(diff_outputs, 0.6)

        return total_loss, diff_outputs, diff_target


# class StructureLoss(nn.Module):
#     def __init__(self, epsilon=1e-6):
#         super(StructureLoss, self).__init__()
#         self.epsilon = epsilon

#     def dicebceloss(self, pred, mask, epsilon=1e-6):
#         # Compute weighted loss using average pool and absolute difference
#         weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
        
#         # Binary cross-entropy with logits, weighted by weit
#         wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
#         wbce = (weit * wbce).sum(dim=(2,3)) / weit.sum(dim=(2,3))

#         # Sigmoid activation to get predicted probabilities
#         pred = torch.sigmoid(pred)
        
#         # Compute intersection and union for IoU calculation
#         inter = ((pred * mask) * weit).sum(dim=(2,3))
#         union = ((pred + mask) * weit).sum(dim=(2,3))
        
#         # Calculate weighted Dice coefficient
#         dice = 1 - (2 * inter + epsilon) / (union + inter + epsilon)

#         # Return the combined loss
#         return (wbce + dice).mean()

#     def forward(self, outputs_1, targets_1, outputs_diff, targets_diff):
#         # Compute the loss for the first timepoint
#         loss_1 = self.dicebceloss(outputs_1, targets_1)
        
#         # Compute the loss for the difference mask
#         loss_diff = self.dicebceloss(outputs_diff, targets_diff)
        
#         # Return the combined loss
#         return (loss_1 + loss_diff) / 2

        
        

class StructureLoss3D(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(StructureLoss3D, self).__init__()
        self.epsilon = epsilon

    def forward(self, pred, mask):
        # Apply average pooling in 3D and compute the weight map
        weit = 1 + 5 * torch.abs(F.avg_pool3d(mask, kernel_size=31, stride=1, padding=15) - mask)
        
        # Binary cross-entropy with logits, weighted by weit
        wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
        wbce = (weit * wbce).sum(dim=(2, 3, 4)) / weit.sum(dim=(2, 3, 4))

        # Sigmoid activation to get predicted probabilities
        pred = torch.sigmoid(pred)
        
        # Compute intersection and union for IoU calculation in 3D
        inter = ((pred * mask) * weit).sum(dim=(2, 3, 4))
        union = ((pred + mask) * weit).sum(dim=(2, 3, 4))
        
        # Calculate weighted Dice coefficient
        dice = 1 - (2 * inter + self.epsilon) / (union + inter + self.epsilon)

        # Return the combined loss
        return (wbce + dice).mean()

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





