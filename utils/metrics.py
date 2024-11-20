import numpy as np
from scipy.ndimage import label
import torch.nn as nn
import torch

class LesionwiseF1Score(nn.Module):
    """Measures the consistency of lesion detection across two timepoints using lesion-wise F1 score."""
    
    def __call__(self, pred_masks, gt_masks):
        """
        Calculate the lesion detection consistency using lesion-wise F1 score between predicted and ground truth masks.
        
        Args:
            pred_masks (torch.Tensor): Predicted masks with shape [2, 224, 224, 224].
            gt_masks (torch.Tensor): Ground truth masks with shape [2, 224, 224, 224].
        
        Returns:
            float: Lesion-wise F1 score for new or growing lesions.
        """
        #squeeze the channel dimension
        pred_masks = pred_masks.squeeze(0)
        gt_masks = gt_masks.squeeze(0)

        # Extract timepoints from predicted and GT masks
        pred_tp1, pred_tp2 = pred_masks[0], pred_masks[1]
        gt_tp1, gt_tp2 = gt_masks[0], gt_masks[1]

        # Calculate positive changes (new/growing lesions) in predictions and GT
        diff_pred = torch.abs(pred_tp1 - pred_tp2)
        diff_gt = torch.abs(gt_tp1 - gt_tp2)
        positive_change_pred = (diff_pred * (pred_tp2 > pred_tp1)).cpu().numpy().astype(bool)
        positive_change_gt = (diff_gt * (gt_tp2 > gt_tp1)).cpu().numpy().astype(bool)

        # Label connected components for lesions in predicted and ground truth positive changes
        pred_labels, num_pred_lesions = label(positive_change_pred)
        gt_labels, num_gt_lesions = label(positive_change_gt)

        tp, fn, fp = 0, 0, 0

        # Count true positives and false negatives
        for idx_lesion in range(1, num_gt_lesions + 1):
            current_lesion = (gt_labels == idx_lesion)
            overlap_with_pred = current_lesion & (pred_labels > 0)
            if overlap_with_pred.any():  # Lesion detected in predictions
                tp += 1
            else:  # Lesion missed in predictions
                fn += 1

        # Count false positives
        for idx_lesion in range(1, num_pred_lesions + 1):
            current_lesion = (pred_labels == idx_lesion)
            overlap_with_gt = current_lesion & (gt_labels > 0)
            if not overlap_with_gt.any():  # No overlap with ground truth lesion
                fp += 1

        # Calculate lesion-wise F1 score
        denom = tp + 0.5 * (fp + fn)
        f1_score = tp / denom if denom != 0 else 0.0

        return f1_score


class LesionVolumeChange(nn.Module):
    """Calculates the volume change for positive lesions (new and growing) across timepoints."""
    
    def __call__(self, pred_masks, gt_masks):
        """
        Calculate the volume change rate for new and growing lesions across timepoints 
        between predicted and ground truth masks.
        
        Args:
            pred_masks (torch.Tensor): Predicted masks with shape [2, 224, 224, 224].
            gt_masks (torch.Tensor): Ground truth masks with shape [2, 224, 224, 224].
        
        Returns:
            float: Volume change rate for predicted lesions relative to ground truth.
        """
                
        #squeeze the channel dimension
        pred_masks = pred_masks.squeeze(0)
        gt_masks = gt_masks.squeeze(0)

        # Extract timepoints from predicted and GT masks
        pred_tp1, pred_tp2 = pred_masks[0], pred_masks[1]
        gt_tp1, gt_tp2 = gt_masks[0], gt_masks[1]

        # Compute the absolute difference between timepoints for predicted and GT masks
        diff_pred = torch.abs(pred_tp1 - pred_tp2)  # Change in predicted masks
        diff_gt = torch.abs(gt_tp1 - gt_tp2)  # Change in GT

        # Focus only on new or growing lesions (positive changes in tp2 compared to tp1)
        positive_change_pred = diff_pred * (pred_tp2 > pred_tp1)  # Only changes in tp2 (appeared or grew)
        positive_change_gt = diff_gt * (gt_tp2 > gt_tp1)  # Only changes in tp2 (appeared or grew)

        # Calculate volume
        pred_volume = torch.sum(positive_change_pred)
        gt_volume = torch.sum(positive_change_gt)

        # Calculate volume change
        volume_change = torch.abs(pred_volume - gt_volume) / gt_volume if gt_volume > 0 else 0

        return volume_change


class LesionChangeDetectionDice(nn.Module):
    """Calculates Dice for only the positive changes (new, growing) between timepoints."""
    
    def __call__(self, pred_masks, gt_masks):
        """
        Calculate the Dice score for the positive changes (new and growing lesions) between 
        predicted and ground truth masks across timepoints.
        
        Args:
            pred_masks (torch.Tensor): Predicted masks with shape [2, 224, 224, 224].
            gt_masks (torch.Tensor): Ground truth masks with shape [2, 224, 224, 224].
        
        Returns:
            float: Dice coefficient for positive changes.
        """
        #squeeze the channel dimension
        pred_masks = pred_masks.squeeze(0)
        gt_masks = gt_masks.squeeze(0)

        # Extract timepoints from predicted and GT masks
        pred_tp1, pred_tp2 = pred_masks[0], pred_masks[1]
        gt_tp1, gt_tp2 = gt_masks[0], gt_masks[1]

        # Compute the absolute difference between timepoints for predicted and GT masks
        diff_pred = torch.abs(pred_tp1 - pred_tp2)  # Change in predicted masks
        diff_gt = torch.abs(gt_tp1 - gt_tp2)  # Change in GT

        # Focus only on new or growing lesions (positive changes in tp2 compared to tp1)
        positive_change_pred = diff_pred * (pred_tp2 > pred_tp1)  # Only changes in tp2 (appeared or grew)
        positive_change_gt = diff_gt * (gt_tp2 > gt_tp1)  # Only changes in tp2 (appeared or grew)

        # Calculate the Dice coefficient between the positive change masks of predicted and GT masks
        intersection = torch.sum(positive_change_pred * positive_change_gt)
        union = torch.sum(positive_change_pred) + torch.sum(positive_change_gt)
        
        # Dice coefficient calculation
        dice = 2 * intersection / union if union > 0 else 1  # Avoid division by zero
        return dice


class LesionTrackingPrecisionRecall(nn.Module):
    """Tracks precision and recall for lesion consistency between timepoints for positive changes."""
    
    def __call__(self, pred_masks, gt_masks):
        """
        Calculate precision and recall for the positive changes (new and growing lesions) 
        between predicted and ground truth masks across timepoints.
        
        Args:
            pred_masks (torch.Tensor): Predicted masks with shape [2, 224, 224, 224].
            gt_masks (torch.Tensor): Ground truth masks with shape [2, 224, 224, 224].
        
        Returns:
            tuple: Precision, Recall for positive changes.
        """
        #squeeze the channel dimension
        pred_masks = pred_masks.squeeze(0)
        gt_masks = gt_masks.squeeze(0)
        
        # Extract timepoints from predicted and GT masks
        pred_tp1, pred_tp2 = pred_masks[0], pred_masks[1]
        gt_tp1, gt_tp2 = gt_masks[0], gt_masks[1]

        # Compute the absolute difference between timepoints for predicted and GT masks
        diff_pred = torch.abs(pred_tp1 - pred_tp2)  # Change in predicted masks
        diff_gt = torch.abs(gt_tp1 - gt_tp2)  # Change in GT

        # Focus only on new or growing lesions (positive changes in tp2 compared to tp1)
        positive_change_pred = diff_pred * (pred_tp2 > pred_tp1)  # Only changes in tp2 (appeared or grew)
        positive_change_gt = diff_gt * (gt_tp2 > gt_tp1)  # Only changes in tp2 (appeared or grew)

        # Calculate True Positives, False Positives, and False Negatives
        true_positives = torch.sum(positive_change_pred * positive_change_gt)  # Overlap between Pred and GT
        false_positives = torch.sum(positive_change_pred * (1 - positive_change_gt))  # Predicted but not GT
        false_negatives = torch.sum(positive_change_gt * (1 - positive_change_pred))  # GT but not predicted

        # Precision: How many predicted positive changes overlap with the ground truth positive changes
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 1
        
        # Recall: How many ground truth positive changes are correctly predicted
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 1

        return (precision, recall)


class VolumetricDifference(nn.Module):
    def __init__(self, batchwise=False):
        super(VolumetricDifference, self).__init__()
        self.batchwise = batchwise

    def volume_difference(self, prediction, truth, batchwise=False):
        '''
        Computes the total volume difference between the prediction and ground truth.
        Parameters
        ----------
        prediction : np.array
            Array containing the prediction.
        truth : np.array
            Array containing the ground truth.
        batchwise : bool
            Optional. Indicate whether the computation should be done batchwise, assuming that the first dimension of the
            data is the batch. Default: False.
        Returns
        -------
        float or tuple
        '''
        if not batchwise:
                pred_vol = torch.sum(prediction).item()
                truth_vol = torch.sum(truth).item()
                return abs(pred_vol - truth_vol)
        else:
                pred_shape = prediction.shape
                truth_shape = truth.shape
                
                prediction = prediction.view(pred_shape[0], -1)  # Shape: [batch_size, -1]
                truth = truth.view(truth_shape[0], -1)  # Shape: [batch_size, -1]
                prediction_vols = torch.sum(prediction, dim=1)  # Shape: [batch_size]
                truth_vols = torch.sum(truth, dim=1)  # Shape: [batch_size]
                volume_diffs = torch.abs(prediction_vols - truth_vols)

                return tuple(volume_diffs.tolist())
    
    def __call__(self, prediction, truth):
        return self.volume_difference(prediction, truth, batchwise=self.batchwise)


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