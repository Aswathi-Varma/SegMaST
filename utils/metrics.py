from scipy.ndimage import label
import torch.nn as nn
import torch
from sklearn.metrics import f1_score
import numpy as np

class EvalDiceScore(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(EvalDiceScore, self).__init__()
        self.epsilon = epsilon  # Small value to avoid division by zero
    
    def forward(self, preds, targets):
        """
        Compute the Dice Similarity Coefficient (DSC).
        
        Args:
            preds (Tensor): Predicted binary mask of shape (N, H, W, D).
            targets (Tensor): Ground truth binary mask of shape (N, H, W, D).
        
        Returns:
            Tensor: Average Dice score across the batch.
        """

        if (targets == 0).all():
            print("Target is empty")

        intersection = (preds * targets).sum(dim=(1, 2, 3))  # Sum over spatial dimensions
        union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))

        dice = (2 * intersection + self.epsilon) / (union + self.epsilon)
        return dice.mean()


class EvalPPV(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(EvalPPV, self).__init__()
        self.epsilon = epsilon

    def forward(self, preds, targets):
        """
        Compute Positive Predictive Value (PPV).
        
        Args:
            preds (Tensor): Predicted binary mask (N, H, W, D).
            targets (Tensor): Ground truth binary mask (N, H, W, D).
        
        Returns:
            Tensor: Average PPV across the batch.
        """
        TP = (preds * targets).sum(dim=(1, 2, 3))
        FP = (preds * (1 - targets)).sum(dim=(1, 2, 3))

        ppv = TP / (TP + FP + self.epsilon)
        return ppv.mean()


class EvalLTPR(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(EvalLTPR, self).__init__()
        self.epsilon = epsilon

    def forward(self, preds, targets):
        """
        Compute Lesion True Positive Rate (LTPR).
        
        Args:
            preds (Tensor): Predicted binary mask (N, H, W, D).
            targets (Tensor): Ground truth binary mask (N, H, W, D).
        
        Returns:
            Tensor: Average LTPR across the batch.
        """
        batch_size = preds.shape[0]
        ltpr_list = []

        for i in range(batch_size):
            pred_np = preds[i].cpu().numpy()
            target_np = targets[i].cpu().numpy()

            labeled_gt, num_gt = label(target_np)
            labeled_pred, _ = label(pred_np)

            detected_lesions = sum(
                1 for j in range(1, num_gt + 1) if (labeled_pred[labeled_gt == j] > 0).any()
            )

            ltpr = detected_lesions / (num_gt + self.epsilon)
            ltpr_list.append(ltpr)

        return torch.tensor(ltpr_list).mean()


class EvalLFPR(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(EvalLFPR, self).__init__()
        self.epsilon = epsilon

    def forward(self, preds, targets):
        """
        Compute Lesion False Positive Rate (LFPR).
        
        Args:
            preds (Tensor): Predicted binary mask (N, H, W, D).
            targets (Tensor): Ground truth binary mask (N, H, W, D).
        
        Returns:
            Tensor: Average LFPR across the batch.
        """
        batch_size = preds.shape[0]
        lfpr_list = []

        for i in range(batch_size):
            pred_np = preds[i].cpu().numpy()
            target_np = targets[i].cpu().numpy()

            labeled_gt, _ = label(target_np)
            labeled_pred, num_pred = label(pred_np)

            false_positive_lesions = sum(
                1 for j in range(1, num_pred + 1) if not (labeled_gt[labeled_pred == j] > 0).any()
            )

            lfpr = false_positive_lesions / (num_pred + self.epsilon)
            lfpr_list.append(lfpr)

        return torch.tensor(lfpr_list).mean()


class EvalVolumeDifference(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(EvalVolumeDifference, self).__init__()
        self.epsilon = epsilon

    def forward(self, preds, targets):
        """
        Compute Volume Difference (VD).
        
        Args:
            preds (Tensor): Predicted binary mask (N, H, W, D).
            targets (Tensor): Ground truth binary mask (N, H, W, D).
        
        Returns:
            Tensor: Average VD across the batch.
        """
        v_pred = preds.sum(dim=(1, 2, 3))
        v_gt = targets.sum(dim=(1, 2, 3))

        vd = torch.abs(v_pred - v_gt) / (v_gt + self.epsilon)
        return vd.mean()

class RootMeanSquaredError(nn.Module):
    def __init__(self):
        super(RootMeanSquaredError, self).__init__()
    
    def forward(self, predictions, targets):
        """
        Compute Mean Squared Error.

        Args:
            predictions (torch.Tensor): Model output tensor of shape (b, h, w, d).
            targets (torch.Tensor): Ground truth tensor of shape (b, h, w, d).
        
        Returns:
            torch.Tensor: Scalar tensor representing the mean squared error.
        """
        if predictions.shape != targets.shape:
            raise ValueError(f"Shape mismatch: predictions shape {predictions.shape}, targets shape {targets.shape}")
        
        # Convert to float for computation
        predictions = predictions.float()
        targets = targets.float()
        
        # Compute Mean Squared Error
        mse = torch.mean((predictions - targets) ** 2)
        
        # Compute RMSE
        rmse = torch.sqrt(mse)
        
        return rmse

class DiceScore3D(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(DiceScore3D, self).__init__()
        self.epsilon = epsilon

    def forward(self, preds, targets):
        
        preds = preds.float()
        targets = targets.float()

        intersection = (preds * targets).sum(dim=(2, 3, 4))
        union = preds.sum(dim=(2, 3, 4)) + targets.sum(dim=(2, 3, 4))

        dice = (2 * intersection + self.epsilon) / (union + self.epsilon)
        dice_score = dice.mean()

        return dice_score

class DiceScore(nn.Module):
    def __init__(self, epsilon=1e-6):
        super(DiceScore, self).__init__()
        self.epsilon = epsilon

    def forward(self, preds, targets):
        preds = preds.squeeze(1).float()
        targets = targets.squeeze(1).float()

        # count non-zero elements
        count_preds = torch.count_nonzero(preds)
        count_targets = torch.count_nonzero(targets)
        
        intersection = (preds * targets).sum(dim=(2, 3))
        union = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))

        dice = (2 * intersection + self.epsilon) / (union + self.epsilon)
        dice_score = dice.mean()

        return dice_score

class LesionF1ScoreCalculator(nn.Module):
    def __init__(self, batchwise=False, empty_value=1.0):
        super(LesionF1ScoreCalculator, self).__init__()
        """
        Initializes the F1 score calculator with an optional empty value.

        Parameters
        ----------
        empty_value : float
            Value to return if there are no lesions. Default is 1.0.
        """
        self.empty_value = empty_value
        self.batchwise = batchwise

    def _lesion_f1_score(self, prediction, truth):
        """
        Computes the lesion-wise F1-score between two masks.

        Parameters
        ----------
        truth : torch.Tensor, bool
            3D tensor representing ground truth lesions.
        prediction : torch.Tensor, bool
            3D tensor representing predicted lesions.

        Returns
        -------
        f1_score : float
            Lesion-wise F1-score.
        """
        tp, fp, fn = 0, 0, 0

        # Label connected components (lesions) in the ground truth
        labeled_ground_truth, num_lesions = label(truth.cpu().numpy().astype(bool))

        # For each true lesion, check if there is at least one overlapping voxel. This determines true positives and
        # false negatives (unpredicted lesions)
        for idx_lesion in range(1, num_lesions + 1):
            lesion = torch.tensor(labeled_ground_truth == idx_lesion, dtype=torch.bool, device=truth.device)
            lesion_pred_sum = lesion + prediction
            if torch.max(lesion_pred_sum).item() > 1:
                tp += 1
            else:
                fn += 1

        # Label connected components (lesions) in the prediction
        labeled_prediction, num_pred_lesions = label(prediction.cpu().numpy().astype(bool))
        for idx_lesion in range(1, num_pred_lesions + 1):
            lesion = torch.tensor(labeled_prediction == idx_lesion, dtype=torch.bool, device=truth.device)
            lesion_pred_sum = lesion + truth
            if torch.max(lesion_pred_sum).item() <= 1:  # No overlap
                fp += 1

        # Compute F1-score
        denom = tp + (fp + fn) / 2
        if denom != 0:
            f1_score = tp / denom
        else:
            f1_score = 0.0

        return f1_score

    def compute(self, prediction, truth, batchwise=False):
        """
        Computes the F1 score lesionwise.

        Parameters
        ----------
        truth : array-like, bool
            Array containing ground truth lesions.
            Shape should be (channel, x, y, z) or (batch, channel, x, y, z) if batchwise=True.
        
        prediction : array-like, bool
            Array containing predicted lesions; shape should match `truth`.
        
        batchwise : bool
            If True, computes the F1 score for each sample in the batch.

        Returns
        -------
        float or list of floats
            Lesion-wise F1-score. If batchwise=True, returns a list of scores for each sample.
        """
        
        if not batchwise:
            num_channel = truth.shape[0]
            f1_score = self._lesion_f1_score(prediction[0, ...], truth[0, ...])
            for i in range(1, num_channel):
                f1_score += self._lesion_f1_score(prediction[i, ...], truth[i, ...])
            return f1_score / num_channel
        else:
            f1_list = []
            num_batch = truth.shape[0]
            for idx_batch in range(num_batch):
                f1_list.append(self.compute(prediction[idx_batch, ...], truth[idx_batch, ...], batchwise=False))
            return f1_list
        
    def __call__(self, prediction, truth):
        """
        Allows the instance to be called like a function to compute F1 score.

        Parameters are identical to those in compute method.
        
        Returns the same result as compute.
        """
        return self.compute(prediction, truth, batchwise=self.batchwise)