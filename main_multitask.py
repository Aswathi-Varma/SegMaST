import datetime
import json
import math
import os
import pickle
import random
import sys
import time
import nibabel
import numpy as np
import torch
import argparse
from scipy.ndimage import rotate
from torch.utils.tensorboard import SummaryWriter
import wandb
from dataset.DatasetSeg import DatasetSeg
from utils.transforms import get_task_transforms
from torch.utils.data import DataLoader, Sampler
from model.SegMaST import SegMaST
from model.SegFormer import SegFormer
from torchmetrics.classification import BinaryPrecision, BinaryRecall
import utils.misc as misc
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
import utils.lr_sched as lr_sched
from utils.vivim_loss import SimpleDiceFocalLoss, CustomDiceFocalLoss
from utils.metrics import LesionF1ScoreCalculator, EvalDiceScore, EvalPPV, EvalVolumeDifference, EvalLFPR, EvalLTPR
from utils.processing import postprocessing
from monai.networks.nets import UNet
from timm.optim import optim_factory
from torch.nn import CrossEntropyLoss
from monai.metrics import DiceMetric, ConfusionMatrixMetric
import torchvision.transforms as T
from model_multitask.FCDenseNet import FCDenseNet
sys.stdout = open("output.log", "w")


def get_args_parser():
    parser = argparse.ArgumentParser("MSLesSeg training", add_help=False)

    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations (for increasing the effective batch size under memory constraints)",
    )
    # Model parameters
    parser.add_argument(
        "--model",
        default="SegFormer3D",
        type=str,
        metavar="MODEL",
        help="Name of model to train",
    )
    parser.add_argument("--image_dim", default="2", type=int, help="Image dimension")
    parser.add_argument(
        "--num_frames", default=2, type=int, help="Number of frames in the input"
    )
    parser.add_argument(
        "--in_channels", default=4, type=int, help="Number of channels in the input"
    )
    parser.add_argument(
        "--out_channels", default=2, type=int, help="Number of channels in the output"
    )
    parser.add_argument(
        "--batch_size", default=32, type=int, help="Batch size for training"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        metavar="LR",
        help="learning rate (absolute lr)",
    )
    parser.add_argument("--lr_decay", action="store_true", help="enable lr decay")
    parser.add_argument(
        "--min_lr",
        type=float,
        default=0,
        metavar="LR",  # earlier 0
        help="lower lr bound for cyclic schedulers that hit 0",
    )
    parser.add_argument(
        "--epochs", default=100, type=int, help="Number of epochs to train"
    )
    parser.add_argument(
        "--warmup_epochs", default=40, type=int, help="Number of warmup epochs"
    )

    parser.add_argument(
        "--device", default="cuda:0", help="device to use for training / testing"
    )
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument(
        "--clip_grad",
        type=float,
        default=None,
        metavar="NORM",
        help="Clip gradient norm (default: None, no clipping)",
    )
    parser.add_argument("--k_folds", default=5, type=int, help="number of folds")
    parser.add_argument(
        "--indices_path",
        default="/root/seg_framework/SpatioTemporalLesionSeg/mms/k_fold/indices_file",
        type=str,
        help="path to indices",
    )

    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument(
        "--pin_mem",
        action="store_true",
        help="Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.",
    )
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)
    parser.add_argument("--resume", default="", help="resume from checkpoint")
    parser.add_argument("--mask_mode", default="concatenate to image", help="mask mode")
    parser.add_argument(
        "--output_dir",
        default="/root/seg_framework/SpatioTemporalLesionSeg/output_dir",
        help="path where to save",
    )
    parser.add_argument(
        "--log_dir",
        default="/root/seg_framework/SpatioTemporalLesionSeg/output_dir",
        help="path where to save",
    )
    parser.add_argument(
        "--weight_decay",
        default=0.05,
        type=float,
        help="weight decay (default: 1e-4)",
    )

    # Distributed
    parser.add_argument(
        "--world_size", default=1, type=int, help="number of distributed processes"
    )
    parser.add_argument("--embed_dim", default=1, type=int, help="number of embeddings")
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument(
        "--dist_url", default="env://", help="url used to set up distributed training"
    )

    # Dataset parameters
    parser.add_argument(
        "--nb_classes", default=2, type=int, help="number of the classification types"
    )
    parser.add_argument(
        "--data_dir",
        default="/root/MSLesSeg24/mms_data",
        type=str,
        help="path to dataset",
    )
    parser.add_argument("--datalist", default=None, type=list, help="datalist")
    parser.add_argument("--preprocess", default=False, type=bool, help="preprocess")
    parser.add_argument("--dim", default=2, type=int, help="dimension of the data")
    parser.add_argument(
        "--loss", default="tripleloss", type=str, help="resume from checkpoint"
    )
    parser.add_argument("--model_type", default="", type=str, help="model type")

    return parser


class CustomBatchSampler(Sampler):
    def __init__(self, dataset, phase, batch_size):
        """
        Custom Batch Sampler to ensure a balanced ratio of non-zero `x` and zero `x` samples.

        Args:
            fully_non_zero_pairs (list): List of indices for samples with non-zero `x`.
            extra_from_xref (list): List of indices for samples with zero `x`.
            batch_size (int): Number of samples per batch.
            phase (str): Mode of operation ('train' or 'val'). Defaults to 'train'.
        """
        self.fully_non_zero_pairs = dataset.fully_non_zero_pairs
        self.additional_pairs = dataset.additional_pairs
        self.batch_size = batch_size
        self.phase = phase

        # Compute the ratio of non-zero samples
        total_pairs = len(self.fully_non_zero_pairs) + len(self.additional_pairs)
        self.non_zero_ratio = (
            len(self.fully_non_zero_pairs) / total_pairs if total_pairs > 0 else 0
        )

        self.batches = []

    def shuffle_batches(self):
        """Create and shuffle batches."""
        if self.phase == "train":
            np.random.shuffle(self.fully_non_zero_pairs)
            np.random.shuffle(self.additional_pairs)

        non_zero_idx = 0
        zero_idx = 0

        self.batches = []

        # Calculate number of non-zero and zero samples to include
        num_non_zero = int(round(self.non_zero_ratio * self.batch_size))
        num_zero = self.batch_size - num_non_zero

        # Create batches based on the computed ratio
        while non_zero_idx < len(self.fully_non_zero_pairs) or zero_idx < len(
            self.additional_pairs
        ):
            batch = []

            # Add non-zero samples to the batch
            for _ in range(num_non_zero):
                if non_zero_idx < len(self.fully_non_zero_pairs):
                    batch.append(self.fully_non_zero_pairs[non_zero_idx])
                    non_zero_idx += 1

            # Add zero samples to the batch
            for _ in range(num_zero):
                if zero_idx < len(self.additional_pairs):
                    batch.append(self.additional_pairs[zero_idx])
                    zero_idx += 1

            if len(batch) == self.batch_size:
                self.batches.append(batch)

        if self.phase == "train":
            # Shuffle the batches
            np.random.shuffle(self.batches)

    def __iter__(self):
        self.shuffle_batches()
        for batch in self.batches:
            yield batch

    def __len__(self):
        return len(self.batches)


def get_crop_size(original_size, max_dim):
    x_dim, y_dim, z_dim = original_size

    # Calculate the padding required for each axis to center the data
    x_pad_before = (max_dim - x_dim) // 2
    x_pad_after = max_dim - x_dim - x_pad_before

    y_pad_before = (max_dim - y_dim) // 2
    y_pad_after = max_dim - y_dim - y_pad_before

    z_pad_before = (max_dim - z_dim) // 2
    z_pad_after = max_dim - z_dim - z_pad_before

    return (
        (x_pad_before, x_pad_after),
        (y_pad_before, y_pad_after),
        (z_pad_before, z_pad_after),
    )


# Initialize MONAI UNet model
def get_network(args):

    model = FCDenseNet(
        in_channels=args.in_channels,
        n_classes=args.out_channels,
    )

    return model.to(args.device)


def train_one_epoch(
    model,
    criterion,
    data_loader,
    optimizer,
    device,
    epoch,
    loss_scaler,
    max_norm=0,
    log_writer=None,
    args=None,
    mix_up_fn=None,
):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print("log_dir: {}".format(log_writer.log_dir))

    # for i, (samples, targets, targets_diff) in enumerate(data_loader):
    #     print('Batch: ', i)  
        
    #     # Convert one-hot encoded targets to class indices
    #     targets = torch.argmax(targets, dim=2)  # Shape: (b, n, h, w)
    #     targets_diff = torch.argmax(targets_diff, dim=2)  # Shape: (b, n, h, w)

    #     # Compute sum over spatial dimensions (h, w) and timepoints (n)
    #     targets_per_sample = torch.sum(targets, dim=(1, 2, 3))  # Shape: (b,)
    #     targets_diff_per_sample = torch.sum(targets_diff, dim=(1, 2, 3))  # Shape: (b,)

    #     # Count number of zero-target samples
    #     count_zero_targets = (targets_per_sample == 0).sum().item()
    #     count_zero_targets_diff = (targets_diff_per_sample == 0).sum().item()
        
    #     # Compute percentages within the current batch
    #     batch_size = targets.shape[0]
    #     perc_target = count_zero_targets / batch_size
    #     perc_target_diff = count_zero_targets_diff / batch_size
        
    #     print(f'Batch {i}: zero perc_target = {perc_target:.2%}, zero perc_target_diff = {perc_target_diff:.2%}')



    # Transformation to convert tensors to images (normalize if required)
    to_pil = T.ToPILImage()

    for data_iter_step, (samples, targets, targets_diff) in enumerate(
            metric_logger.log_every(data_loader, print_freq, header)
        ):
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args
            )

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        targets_diff = targets_diff.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=False):
            outputs, outputs_diff = model(samples)
            loss, loss1, loss2 = criterion(outputs, outputs_diff, targets, targets_diff)

        loss_value = loss.item()
        loss1_value = loss1.item()
        loss2_value = loss2.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(
            loss,
            optimizer,
            clip_grad=max_norm,
            parameters=model.parameters(),
            create_graph=False,
            update_grad=(data_iter_step + 1) % accum_iter == 0,
        )
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()
        
        metric_logger.update(loss=loss_value, loss1=loss1_value, loss2=loss2_value)
        
        # Log min and max learning rate
        min_lr = 10.0
        max_lr = 0.0
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])
        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        loss1_value_reduce = misc.all_reduce_mean(loss1_value)
        loss2_value_reduce = misc.all_reduce_mean(loss2_value)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar("loss", loss_value_reduce, epoch_1000x)
            log_writer.add_scalar("loss1", loss1_value_reduce, epoch_1000x)
            log_writer.add_scalar("loss2", loss2_value_reduce, epoch_1000x)
            log_writer.add_scalar("lr", max_lr, epoch_1000x)

        # # === Select a random sample from the batch and log it to wandb ===
        # batch_idx = random.randint(0, samples.shape[0] - 1)  # Select random index

        # # Convert tensors to CPU and NumPy
        # sample_img = samples[batch_idx, 0, 0].cpu().detach().numpy()  # First channel
        # target_img = torch.argmax(targets[batch_idx, 0], dim=0).cpu().detach().numpy()
        # target_diff_img = torch.argmax(targets_diff[batch_idx, 0], dim=0).cpu().detach().numpy()
        
        # # Log images to wandb
        # wandb.log({
        #     "Sample Image": wandb.Image(sample_img, caption=f"Sample {batch_idx}"),
        #     "Target Mask": wandb.Image(target_img, caption=f"Target {batch_idx}"),
        #     "Target Diff Mask": wandb.Image(target_diff_img, caption=f"Target Diff {batch_idx}")
        # })

        del samples, targets, targets_diff
        sys.stdout.flush()
        torch.cuda.empty_cache()

    # Synchronize metrics between processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

@torch.no_grad()
def evaluate(data_loader, model, device, model_type):
    """
    Evaluate the model and calculate metrics using MONAI metrics.
    """
    # Initialize MONAI metrics
    precision_metric = ConfusionMatrixMetric(metric_name="precision", include_background=True)
    recall_metric = ConfusionMatrixMetric(metric_name="recall", include_background=True)
    dice_metric = DiceMetric(include_background=True, reduction="mean", ignore_empty=False)

    # Loss function
    criterion = SimpleDiceFocalLoss(include_background=True, reduction="mean", softmax=True, device=device).to(device)

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = "Test:"

    # Switch to evaluation mode
    model.eval()

    # Initialize tensors for accumulated outputs (move to CPU after the loop)
    outGT = torch.FloatTensor().to(device)
    outPRED = torch.FloatTensor().to(device)
    outGT_diff = torch.FloatTensor().to(device)
    outPRED_diff = torch.FloatTensor().to(device)

    for batch in metric_logger.log_every(data_loader, 10, header):
        images, target, target_diff = batch
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        target_diff = target_diff.to(device, non_blocking=True)

        # Compute output with mixed precision
        with torch.cuda.amp.autocast():
            output, output_diff = model(images)
            loss, loss1, loss2 = criterion(output, output_diff, target, target_diff)
        
        # Compute output to binary mask
        output = torch.argmax(output, dim=2)
        output_diff = torch.argmax(output_diff, dim=2)
        target = torch.argmax(target, dim=2)
        target_diff = torch.argmax(target_diff, dim=2)

        # Append results for metrics calculation later
        outPRED = torch.cat((outPRED, output), 0)
        outGT = torch.cat((outGT, target), 0)
        outPRED_diff = torch.cat((outPRED_diff, output_diff), 0)
        outGT_diff = torch.cat((outGT_diff, target_diff), 0)

        # Update loss logger
        metric_logger.update(loss=loss.item(), loss1=loss1.item(), loss2=loss2.item())
        sys.stdout.flush()

    # Compute metrics on the accumulated predictions and targets
    dice_score = dice_metric(outPRED, outGT)
    precision = precision_metric(outPRED, outGT)
    recall = recall_metric(outPRED, outGT)
    dice_score_diff = dice_metric(outPRED_diff, outGT_diff)

    # Log metrics
    metric_logger.update(dice=dice_score.mean().item())
    metric_logger.update(prec=precision.mean().item())
    metric_logger.update(rec=recall.mean().item())
    metric_logger.update(dice_diff=dice_score_diff.mean().item())

    # Synchronize metrics across processes if using distributed training
    metric_logger.synchronize_between_processes()

    del outGT, outPRED, outGT_diff, outPRED_diff

    # Return a dictionary of average metrics
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# Evaluate the model on the test set
@torch.no_grad()
def evaluate_test(data_loader, model, device, model_type):
    metrics = []
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = "Test:"

    metric_fns = [EvalDiceScore().to(device), LesionF1ScoreCalculator().to(device), EvalPPV().to(device), EvalVolumeDifference().to(device), EvalLFPR().to(device), EvalLTPR().to(device)]
    res = 240  # Resolution of the 3D volume
    orig_res = (193, 229, 193)  # Original resolution of the 3D volume
    x_pad, y_pad, z_pad = get_crop_size(orig_res, res)

    total_metrics = torch.zeros(len(metric_fns) * 2).to(device)
    all_patient_metrics = []  # To store metrics for each patient
    empty_total_metrics = torch.zeros(len(metric_fns)).to(device)
    nonempty_total_metrics = torch.zeros(len(metric_fns)).to(device)
    empty_count = 0
    nonempty_count = 0
    empty_patient_metrics = []
    nonempty_patient_metrics = []


    # switch to evaluation mode
    model.eval()

    with torch.no_grad():
        # setup
        n_samples = 0
        axis = 0
        c = 0
        data_shape = [res, res, res]

        output_agg = torch.zeros([3, *data_shape]).to(device)
        output_diff_agg = torch.zeros([3, *data_shape]).to(device)
        avg_seg_volume = None
        target_agg = torch.zeros(data_shape).to(device)
        target_diff_agg = torch.zeros(data_shape).to(device)

        for batch in metric_logger.log_every(data_loader, 10, header):
            data, target, target_diff = batch
            data, target, target_diff = (
                data.to(device),
                target.to(device),
                target_diff.to(device),
            )
            if model_type == "SegMaST":
                output, output_diff = model(data)
            else:
                output = model(data)
                output, output_diff = output[:, 0], output[:, 1]
                output, output_diff = (
                    output.unsqueeze(1).unsqueeze(1),
                    output_diff.unsqueeze(1).unsqueeze(1),
                )
                target, target_diff = target.unsqueeze(1), target_diff.unsqueeze(1)

            # output to probability
            output = torch.argmax(output, dim=2, keepdim=True)
            output_diff = torch.argmax(output_diff, dim=2, keepdim=True)
            target = torch.argmax(target, dim=2, keepdim=True)
            target_diff = torch.argmax(target_diff, dim=2, keepdim=True)

            for slice_output, slice_output_diff, slice_target, slice_target_diff in zip(
                output, output_diff, target, target_diff
            ):
                output_agg[axis][c % res] = torch.unsqueeze(slice_output.float(), dim=0)
                output_diff_agg[axis][c % res] = torch.unsqueeze(
                    slice_output_diff.float(), dim=0
                )

                if axis == 0:
                    target_agg[c % res] = slice_target.float()
                    target_diff_agg[c % res] = slice_target_diff.float()

                c += 1

                if not c % res and c > 0:
                    axis += 1
                    if not axis % 3 and axis > 0:
                        path = os.path.join(args.output_dir, "test")
                        os.makedirs(path, exist_ok=True)
                        patient_metrics = torch.zeros(len(metric_fns) * 2).to(device)

                        if avg_seg_volume is None:
                            avg_seg_volume = get_avg_seg_volume(output_agg, data_shape)
                            avg_seg_volume_diff = get_avg_seg_volume(
                                output_diff_agg, data_shape
                            )
                        else:
                            avg_seg_volume = torch.cat(
                                [
                                    avg_seg_volume,
                                    get_avg_seg_volume(output_agg, data_shape),
                                ],
                                dim=0,
                            )
                            avg_seg_volume_diff = torch.cat(
                                [
                                    avg_seg_volume_diff,
                                    get_avg_seg_volume(output_diff_agg, data_shape),
                                ],
                                dim=0,
                            )

                        axis = 0
                        avg_seg_volume = avg_seg_volume.mean(dim=0)
                        avg_seg_volume_diff = avg_seg_volume_diff.mean(dim=0)
                        n_samples += 1

                        # Evaluate 3D volume for the patient
                        evaluate_3D(
                            avg_seg_volume,
                            avg_seg_volume_diff,
                            target_agg,
                            target_diff_agg,
                            metric_fns,
                            path,
                            n_samples,
                            patient_metrics,
                            total_metrics,
                            device,
                            x_pad,
                            y_pad,
                            z_pad,
                        )

                        # Store patient metrics
                        all_patient_metrics.append(patient_metrics.clone())

                        if torch.sum(target_diff_agg) == 0:  # Empty target difference
                            empty_patient_metrics.append(patient_metrics.clone())
                            empty_total_metrics += patient_metrics[len(metric_fns):]  # Only add difference component
                            empty_count += 1
                        else:  # Non-empty target difference
                            nonempty_patient_metrics.append(patient_metrics.clone())
                            nonempty_total_metrics += patient_metrics[len(metric_fns):]  # Only add difference component
                            nonempty_count += 1


                        # Logging patient metrics
                        print("---------------------------------")
                        print(f"Patient {int(n_samples)}:")
                        num_metrics = len(
                            metric_fns
                        )  # Number of metrics per component (main/diff)
                        for i, met in enumerate(metric_fns):
                            # Main segmentation metrics
                            print(f"      {met} (main): {patient_metrics[i].item()}")
                            # Difference component metrics
                            print(
                                f"      {met} (diff): {patient_metrics[i + num_metrics].item()}"
                            )

                            sys.stdout.flush()

                        avg_seg_volume = None

    print("================================")
    print("Averaged over all patients:")

    for i, met in enumerate(metric_fns):
        # Main segmentation metrics (unchanged)
        mean_metric_main = total_metrics[i].item() / n_samples
        patient_metrics_np_main = np.array(
            [patient[i].item() for patient in all_patient_metrics]
        )
        std_metric_main = np.std(patient_metrics_np_main)

        print(f"      {met} (main): {mean_metric_main:.4f} ± {std_metric_main:.4f}")
        metrics.append(mean_metric_main)

        # Difference component metrics - Empty targets
        if empty_count > 0:
            mean_metric_empty = empty_total_metrics[i].item() / empty_count
            patient_metrics_np_empty = np.array(
                [patient[i + len(metric_fns)].item() for patient in empty_patient_metrics]
            )
            std_metric_empty = np.std(patient_metrics_np_empty)

            print(f"      {met} (diff, empty): {mean_metric_empty:.4f} ± {std_metric_empty:.4f}")
            metrics.append(mean_metric_empty)
        
        # Difference component metrics - Non-empty targets
        if nonempty_count > 0:
            mean_metric_nonempty = nonempty_total_metrics[i].item() / nonempty_count
            patient_metrics_np_nonempty = np.array(
                [patient[i + len(metric_fns)].item() for patient in nonempty_patient_metrics]
            )
            std_metric_nonempty = np.std(patient_metrics_np_nonempty)

            print(f"      {met} (diff, non-empty): {mean_metric_nonempty:.4f} ± {std_metric_nonempty:.4f}")
            metrics.append(mean_metric_nonempty)


    return metrics


def get_avg_seg_volume(output_dict, data_shape):
    axis_volumes = torch.zeros([3, *data_shape])
    for i in range(len(output_dict)):
        axis_volume = torch.squeeze(output_dict[i])
        if i == 1:
            rotated_axis_volume = axis_volume.permute(1, 0, 2)
        elif i == 2:
            rotated_axis_volume = axis_volume.permute(1, 2, 0)
        else:
            rotated_axis_volume = axis_volume
        axis_volumes[i] = rotated_axis_volume

    return torch.unsqueeze(axis_volumes.mean(dim=0), dim=0)


@torch.no_grad()
def evaluate_3D(
    avg_seg_volume,
    avg_seg_volume_diff,
    target_agg,
    target_agg_diff,
    metric_fns,
    path,
    patient,
    patient_metrics,
    total_metrics,
    device,
    x_pad,
    y_pad,
    z_pad,
):
    prefix = f"patient_{int(patient)}"
    seg_volume = torch.round(avg_seg_volume).int().cpu().detach().numpy()
    rotated_seg_volume = rotate(
        rotate(seg_volume, 90, axes=(0, 1), order=0), -90, axes=(1, 2), order=0
    )
    cropped_seg_volume = rotated_seg_volume[
        x_pad[0] : -x_pad[1], y_pad[0] : -y_pad[1], z_pad[0] : -z_pad[1]
    ]
    processed_seg_volume = postprocessing(cropped_seg_volume)
    nibabel.save(
        nibabel.Nifti1Image(processed_seg_volume, np.eye(4)),
        os.path.join(path, f"{prefix}_seg.nii"),
    )

    seg_volume_diff = torch.round(avg_seg_volume_diff).int().cpu().detach().numpy()
    rotated_seg_volume_diff = rotate(
        rotate(seg_volume_diff, 90, axes=(0, 1), order=0), -90, axes=(1, 2), order=0
    )
    cropped_seg_volume_diff = rotated_seg_volume_diff[
        x_pad[0] : -x_pad[1], y_pad[0] : -y_pad[1], z_pad[0] : -z_pad[1]
    ]
    processed_seg_volume_diff = postprocessing(cropped_seg_volume_diff)
    nibabel.save(
        nibabel.Nifti1Image(processed_seg_volume_diff, np.eye(4)),
        os.path.join(path, f"{prefix}_seg_diff.nii"),
    )

    target_volume = torch.squeeze(target_agg).int().cpu().detach().numpy()
    rotated_target_volume = rotate(
        rotate(target_volume, 90, axes=(0, 1), order=0), -90, axes=(1, 2), order=0
    )
    cropped_target_volume = rotated_target_volume[
        x_pad[0] : -x_pad[1], y_pad[0] : -y_pad[1], z_pad[0] : -z_pad[1]
    ]
    nibabel.save(
        nibabel.Nifti1Image(cropped_target_volume, np.eye(4)),
        os.path.join(path, f"{prefix}_target.nii.gz"),
    )

    target_volume_diff = torch.squeeze(target_agg_diff).int().cpu().detach().numpy()
    rotated_target_volume_diff = rotate(
        rotate(target_volume_diff, 90, axes=(0, 1), order=0), -90, axes=(1, 2), order=0
    )
    cropped_target_volume_diff = rotated_target_volume_diff[
        x_pad[0] : -x_pad[1], y_pad[0] : -y_pad[1], z_pad[0] : -z_pad[1]
    ]
    nibabel.save(
        nibabel.Nifti1Image(cropped_target_volume_diff, np.eye(4)),
        os.path.join(path, f"{prefix}_target_diff.nii.gz"),
    )

    # Convert to tensors
    processed_seg_volume = torch.tensor(processed_seg_volume).unsqueeze(0).to(device)
    cropped_target_volume = torch.tensor(cropped_target_volume).unsqueeze(0).to(device)
    processed_seg_volume_diff = (
        torch.tensor(processed_seg_volume_diff).unsqueeze(0).to(device)
    )
    cropped_target_volume_diff = (
        torch.tensor(cropped_target_volume_diff).unsqueeze(0).to(device)
    )

    # Computing metrics on the main segmentation and the difference component
    for i, metric in enumerate(metric_fns):
        # Main segmentation metrics
        current_metric_main = metric(processed_seg_volume, cropped_target_volume)
        patient_metrics[i] += current_metric_main
        total_metrics[i] += current_metric_main

        # Difference component metrics
        current_metric_diff = metric(
            processed_seg_volume_diff, cropped_target_volume_diff
        )
        patient_metrics[i + len(metric_fns)] += current_metric_diff
        total_metrics[i + len(metric_fns)] += current_metric_diff


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)

    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed set as {seed}")


def load_split_indices(k, indices_path):
    """
    Load train, val, and test indices for fold k from split files.
    """
    dataset_whole = np.load(os.path.join(indices_path, "dataset_whole.npy"))
    train_ids = pickle.load(open(os.path.join(indices_path, f"train_{k}"), "rb"))
    test_ids = pickle.load(open(os.path.join(indices_path, f"test_{k}"), "rb"))
    val_ids = pickle.load(open(os.path.join(indices_path, f"val_{k}"), "rb"))

    train_set = dataset_whole[train_ids]
    val_set = dataset_whole[val_ids]
    test_set = dataset_whole[test_ids]

    return train_set, val_set, test_set


def main(args):
    device = torch.device(args.device)
    # set_seed(args.seed)
    total_metrics = []

    # Initialize logging directories
    output_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(output_dir, exist_ok=True)

    if args.log_dir is not None:
        log_dir = os.path.join(args.log_dir)
        os.makedirs(log_dir, exist_ok=True)

    # K-Fold Cross-Validation
    for fold in range(args.k_folds):
        print(f"Starting fold {fold + 1}/{args.k_folds}")

        # Load train, val, and test indices for the current fold
        train_set, val_set, test_set = load_split_indices(fold, args.indices_path)

        # Define data and data loaders for each set
        tr_data = DatasetSeg(
            args.data_dir,
            train_set,
            transforms=get_task_transforms("train"),
            phase="train",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )
        val_data = DatasetSeg(
            args.data_dir,
            val_set,
            transforms=get_task_transforms("val"),
            phase="val",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )
        test_data = DatasetSeg(
            args.data_dir,
            test_set,
            transforms=get_task_transforms("test"),
            phase="test",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )

        tr_dataloader = DataLoader(
            tr_data,
            batch_sampler=CustomBatchSampler(tr_data, "train", args.batch_size),
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
        )
        val_dataloader = DataLoader(
            val_data,
            batch_sampler=CustomBatchSampler(val_data, "val", args.batch_size),
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
        )
        test_dataloader = DataLoader(
            test_data,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
        )

        # Define model, optimizer, loss function, and scaler
        model = get_network(args).to(device)
        param_groups = optim_factory.add_weight_decay(model, args.weight_decay)
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
        criterion = SimpleDiceFocalLoss(include_background=True, reduction="mean", softmax=True).to(device)
        loss_scaler = NativeScaler()

        # Model details
        num_params = sum(p.numel() for p in model.parameters())
        print(f"Number of parameters: {num_params}")

        # Logging setup for the current fold
        log_writer_train = SummaryWriter(log_dir=f"{log_dir}/fold_{fold}/train_ft")
        log_writer_val = SummaryWriter(log_dir=f"{log_dir}/fold_{fold}/val_ft")

        # Train the model for the current fold
        print(f"Training fold {fold + 1} for {args.epochs} epochs")
        start_time = time.time()
        max_dice, min_loss = 0, torch.inf

        for epoch in range(args.epochs):
            train_stats = train_one_epoch(
                model,
                criterion,
                tr_dataloader,
                optimizer,
                device,
                epoch,
                loss_scaler,
                args.clip_grad,
                log_writer=log_writer_train,
                args=args,
                mix_up_fn=None,
            )

            # Evaluate on training and validation sets
            train_val_stats = evaluate(tr_dataloader, model, device, args.model_type)
            val_stats = evaluate(val_dataloader, model, device, args.model_type)

            print(
                f"Dice score - Train: {train_val_stats['dice']:.6f}, Val: {val_stats['dice']:.6f}"
            )
            print(
                f"Dice diff - Train: {train_val_stats['dice_diff']:.6f}, Val: {val_stats['dice_diff']:.6f}"
            )
            print(
                f"Loss main - Train: {train_val_stats['loss1']:.6f}, Val: {val_stats['loss1']:.6f}"
            )
            print(
                f"Loss diff - Train: {train_val_stats['loss2']:.6f}, Val: {val_stats['loss2']:.6f}"
            )
            print(
                f"Loss - Train: {train_val_stats['loss']:.6f}, Val: {val_stats['loss']:.6f}"
            )

            # Save best model based on dice and loss
            max_dice = select_best_model(
                args=args,
                epoch=epoch,
                loss_scaler=loss_scaler,
                max_val=max_dice,
                model=model,
                optimizer=optimizer,
                cur_val=val_stats["dice_diff"],
                model_name=f"fold_{fold}_best_dice_model",
                output_dir=output_dir,
            )
            min_loss = select_min_loss_model(
                args=args,
                epoch=epoch,
                loss_scaler=loss_scaler,
                min_val=min_loss,
                model=model,
                optimizer=optimizer,
                cur_val=val_stats["loss"],
                model_name=f"fold_{fold}_min_loss_model",
                output_dir=output_dir,
            )

            # Write logs for the current fold with fold specified in the keys
            log_writer_val.add_scalar(f"ft/precision_{fold}", val_stats["prec"], epoch)
            log_writer_val.add_scalar(f"ft/loss_{fold}", val_stats["loss"], epoch)
            log_writer_val.add_scalar(f"ft/recall_{fold}", val_stats["rec"], epoch)
            log_writer_val.add_scalar(f"ft/dice_{fold}", val_stats["dice"], epoch)
            log_writer_train.add_scalar(
                f"ft/precision_{fold}", train_val_stats["prec"], epoch
            )
            log_writer_train.add_scalar(
                f"ft/loss_{fold}", train_val_stats["loss"], epoch
            )
            log_writer_train.add_scalar(
                f"ft/recall_{fold}", train_val_stats["rec"], epoch
            )
            log_writer_train.add_scalar(
                f"ft/dice_{fold}", train_val_stats["dice"], epoch
            )
            log_writer_train.add_scalar(
                f"ft/dice_diff_{fold}", train_val_stats["dice_diff"], epoch
            )
            log_writer_val.add_scalar(
                f"ft/dice_diff_{fold}", val_stats["dice_diff"], epoch
            )

            # Include fold number in log_stats with fold-specific keys
            log_stats = {
                **{f"train_precision_{fold}_{k}": v for k, v in train_stats.items()},
                **{
                    f"train_val_precision_{fold}_{k}": v
                    for k, v in train_val_stats.items()
                },
                **{f"val_precision_{fold}_{k}": v for k, v in val_stats.items()},
                "epoch": epoch,
                "fold": fold,
            }

            if misc.is_main_process():
                log_writer_train.flush()
                log_writer_val.flush()
                with open(os.path.join(output_dir, f"fold_{fold}_log.txt"), "a") as f:
                    f.write(json.dumps(log_stats) + "\n")

        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f"Training time for fold {fold + 1}: {total_time_str}")

        # Evaluate the best model for this fold on the test set
        torch.cuda.empty_cache()
        model = get_network(args)
        checkpoint_path = os.path.join(
            output_dir, f"checkpoint-fold_{fold}_min_loss_model.pth"
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"], strict=False)
        model.to(device)

        fold_metric = evaluate_test(
            data_loader=test_dataloader,
            model=model,
            device=device,
            model_type=args.model_type,
        )
        total_metrics.append(fold_metric)

        # del model, optimizer, criterion, loss_scaler  # Clean up for the next fold

    # Log final metrics averaged across all folds
    print("================================")
    print("Final averaged metrics:")
    for i, met in enumerate(["Dice", "Lesion F1 Score"]):
        # Collect all metrics for the current metric across folds
        metrics_per_fold = [fold[i] for fold in total_metrics]

        # Calculate the mean and standard deviation
        mean_metric = np.mean(metrics_per_fold)
        std_metric = np.std(metrics_per_fold)

        # Print the mean and standard deviation
        print(f"      {met}: Mean = {mean_metric:.4f}, Std Dev = {std_metric:.4f}")


def select_best_model(
    args,
    epoch,
    loss_scaler,
    max_val,
    model,
    optimizer,
    cur_val,
    model_name="best_dice_model",
    output_dir=None,
):
    if cur_val > max_val:
        print(f"saving {model_name} @ epoch {epoch}")
        max_val = cur_val
        misc.save_model(
            args=args,
            model=model,
            optimizer=optimizer,
            loss_scaler=loss_scaler,
            epoch=model_name,
            output_dir=output_dir,
        )
    return max_val


def select_min_loss_model(
    args,
    epoch,
    loss_scaler,
    min_val,
    model,
    optimizer,
    cur_val,
    model_name="min_loss_model",
    output_dir=None,
):
    if cur_val < min_val:
        print(f"saving {model_name} @ epoch {epoch}")
        min_val = cur_val
        misc.save_model(
            args=args,
            model=model,
            optimizer=optimizer,
            loss_scaler=loss_scaler,
            epoch=model_name,
            output_dir=output_dir,
        )
    return min_val


if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    set_seed(args.seed)
    # os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    # torch.use_deterministic_algorithms(True)
    #wandb.init(project="longseg", name="SegFormer", group="test", config=args, sync_tensorboard=True)
    main(args)
    wandb.finish()
