import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
from PIL import Image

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
        pred = torch.sigmoid(pred)
        
        # Compute intersection and union for dice calculation
        inter = ((pred * mask) * weit).sum(dim=(2,3))
        union = ((pred + mask) * weit).sum(dim=(2,3))
        
        # Calculate weighted Dice coefficient
        dice = 1 - (2 * inter + epsilon) / (union + inter + epsilon)

        # Return the combined loss
        return (wbce + dice).mean()

    def forward(self, outputs, outputs_diff, targets, targets_diff):
        """
        Compute the combined loss for the first timepoint (tp1) and change segmentation masks (diff).
        """

        loss1 = self.dicebceloss(outputs, targets)
        loss2 = self.dicebceloss(outputs_diff, targets_diff)

        loss = self.a*loss1 + (1-self.a)*loss2

        return loss, loss1, loss2


class DiceBCELoss(nn.Module):
    def __init__(self, epsilon=1e-6, kernel_size=31, stride=1, padding=15):
        """
        Initializes the DiceBCELoss class.
        Parameters:
            epsilon (float): A small value to prevent division by zero.
            kernel_size (int): The kernel size for average pooling.
            stride (int): The stride for average pooling.
            padding (int): The padding for average pooling.
        """
        super(DiceBCELoss, self).__init__()
        self.epsilon = epsilon
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, pred, mask):
        """
        Compute the weighted Dice BCE loss for a given prediction and mask.
        Parameters:
            pred (torch.Tensor): Predicted logits with shape (batch_size, channels, height, width).
            mask (torch.Tensor): Ground truth mask with shape (batch_size, channels, height, width).
        Returns:
            torch.Tensor: The computed loss value.
        """
        mask = mask.squeeze(2).float()
        pred = pred.squeeze(2).float()

        # Compute the weighted mask using average pooling
        weit = 1 + 5 * torch.abs(
            F.avg_pool2d(mask, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding) - mask
        )

        # Binary cross-entropy with logits, weighted by weit
        wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
        wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

        # Sigmoid activation to get predicted probabilities
        pred = torch.sigmoid(pred)

        # Compute intersection and union for IoU calculation
        inter = ((pred * mask) * weit).sum(dim=(2, 3))
        union = ((pred + mask) * weit).sum(dim=(2, 3))

        # Calculate weighted Dice coefficient
        dice = 1 - (2 * inter + self.epsilon) / (union + inter + self.epsilon)

        # Return the combined loss
        return (wbce + dice).mean()

        
        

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





