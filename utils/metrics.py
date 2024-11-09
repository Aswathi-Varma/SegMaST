import numpy as np
from scipy.ndimage import label
import torch.nn as nn
import torch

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