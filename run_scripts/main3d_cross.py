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
import torch.nn as nn
from timm.optim import optim_factory
import argparse
from torch.utils.tensorboard import SummaryWriter
import wandb
from monai.networks.nets import DynUNet
from dataset_mms.DatasetSeg3DC import DatasetSeg
from utils.transforms import get_transforms_cross
from torch.utils.data import DataLoader, Sampler
import utils.misc as misc
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
import utils.lr_sched as lr_sched
from utils.metrics import LesionF1ScoreCalculator, EvalDiceScore, EvalPPV, EvalVolumeDifference, EvalLFPR, EvalLTPR
from utils.processing import postprocessing
from monai.metrics import DiceMetric
from monai.networks.nets.swin_unetr import SwinUNETR
from einops import rearrange
from monai.inferers import sliding_window_inference
from monai.losses import DiceFocalLoss
from utils import test_patch
from utils.metrics import calculate_metric_percase
import pandas as pd
import scipy.ndimage
from utils.test_patch import test_single_case_cross
from model.difference_weighting.longi_unet_difference_weighting import LongiUNetDiffWeighting
from model.difference_weighting.longi_unet import LongiUNet

sys.stdout = open("/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/unet_cross.log", "w")


def normalize_slice(slice_np):
    min_val = slice_np.min()
    max_val = slice_np.max()
    if max_val > min_val:
        slice_np = (slice_np - min_val) / (max_val - min_val)
    else:
        slice_np = np.zeros_like(slice_np)
    return slice_np

def log_predictions_to_wandb(samples, step_name, epoch, device='cuda'):
    with torch.no_grad():
        image_1 = samples['image_1'].to(device)
        image_2 = samples['image_2'].to(device)
        pred = samples['pred'].to(device)
        label = samples['label'].to(device)

        logs = {}
        B = image_1.shape[0]

        for i in range(min(4, B)):
            vol_1 = image_1[i]
            vol_2 = image_2[i]

            if vol_1.ndim == 4:
                vol_1 = vol_1[0]
            if vol_2.ndim == 4:
                vol_2 = vol_2[0]

            vol_lbl = label[i].cpu().numpy()
            vol_prd = pred[i].cpu().numpy()

            vol_1 = vol_1.cpu().numpy() if isinstance(vol_1, torch.Tensor) else vol_1
            vol_2 = vol_2.cpu().numpy() if isinstance(vol_2, torch.Tensor) else vol_2

            if (vol_lbl != 0).sum() > 0:
                z = (vol_lbl != 0).sum(axis=(0, 1)).argmax()
            else:
                z = vol_1.shape[-1] // 2

            img_1_slice = normalize_slice(vol_1[:, :, z])
            img_2_slice = normalize_slice(vol_2[:, :, z])
            lbl_slice = vol_lbl[:, :, z]
            prd_slice = vol_prd[:, :, z]

            logs[f"{step_name}/sample_{i}_epoch_{epoch}"] = [
                wandb.Image(img_1_slice, caption="Image BL"),
                wandb.Image(img_2_slice, caption="Image FU"),
                wandb.Image(lbl_slice, caption="Label"),
                wandb.Image(prd_slice, caption="Pred"),
            ]

        wandb.log(logs, step=epoch)


def get_args_parser():
    parser = argparse.ArgumentParser("MSLesSeg training", add_help=False)

    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations",
    )
    parser.add_argument(
        "--model",
        default="SwinUNETR",
        type=str,
        metavar="MODEL",
        help="Name of model to train",
    )
    parser.add_argument("--image_dim", default="2", type=int, help="Image dimension")
    parser.add_argument(
        "--num_frames", default=2, type=int, help="Number of frames in the input"
    )
    parser.add_argument(
        "--in_chans", default=2, type=int, help="Number of channels in the input"
    )
    parser.add_argument(
        "--out_channels", default=2, type=int, help="Number of channels in the output"
    )
    parser.add_argument(
        "--batch_size", default=4, type=int, help="Batch size for training"
    )
    parser.add_argument(
        "--patch_size", default=128, type=int, help="Patch size for aug"
    )
    parser.add_argument(
        "--blr",
        type=float,
        default=1e-3,
        metavar="LR",
        help="learning rate (base lr)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        metavar="LR",
        help="learning rate (actual lr)",
    )
    parser.add_argument("--lr_decay", action="store_true", help="enable lr decay")
    parser.add_argument(
        "--min_lr",
        type=float,
        default=0,
        metavar="LR",
        help="lower lr bound for cyclic schedulers",
    )
    parser.add_argument(
        "--epochs", default=500, type=int, help="Number of epochs to train"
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
        help="Clip gradient norm",
    )
    parser.add_argument(
        "--indices_path",
        default="/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/mms/k_fold/indices_file",
        type=str,
        help="path to indices",
    )

    parser.add_argument("--num_workers", default=8, type=int)
    parser.add_argument(
        "--pin_mem",
        action="store_true",
        help="Pin CPU memory in DataLoader",
    )
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)
    parser.add_argument("--resume", default="", help="resume from checkpoint")
    parser.add_argument("--mask_mode", default="concatenate to image", help="mask mode")
    parser.add_argument(
        "--checkpoint_dir",
        default="/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/checkpoints/",
        help="path where to save",
    )
    parser.add_argument(
        "--output_dir",
        default="/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/unet_2",
        help="path where to save",
    )
    parser.add_argument(
        "--log_dir",
        default="/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/unet_2",
        help="path where to save",
    )
    parser.add_argument(
        "--weight_decay",
        default=0.05,
        type=float,
        help="weight decay",
    )

    parser.add_argument(
        "--world_size", default=1, type=int, help="number of distributed processes"
    )
    parser.add_argument("--embed_dim", default=1, type=int, help="number of embeddings")
    parser.add_argument("--local_rank", default=-1, type=int)
    parser.add_argument(
        "--dist_url", default="env://", help="url used to set up distributed training"
    )

    parser.add_argument(
        "--nb_classes", default=2, type=int, help="number of the classification types"
    )
    parser.add_argument(
        "--data_dir",
        default="/vol/miltank/users/aswa/mms_data/",
        type=str,
        help="path to dataset",
    )
    parser.add_argument("--k_folds", default=5, type=int, help="number of folds")
    parser.add_argument("--datalist", default=None, type=list, help="datalist")
    parser.add_argument("--preprocess", default=False, type=bool, help="preprocess")
    parser.add_argument("--dim", default=2, type=int, help="dimension of the data")
    parser.add_argument(
        "--loss", default="dicefocal", type=str, help="loss function"
    )
    parser.add_argument("--model_type", default="", type=str, help="model type")
    parser.add_argument(
        "--layer_decay",
        type=float,
        default=0.75,
        help="layer-wise learning rate decay",
    )

    return parser


class CustomBatchSampler(Sampler):
    def __init__(self, dataset, phase, batch_size):
        self.fully_non_zero_pairs = dataset.fully_non_zero_pairs
        self.additional_pairs = dataset.additional_pairs
        self.batch_size = batch_size
        self.phase = phase

        total_pairs = len(self.fully_non_zero_pairs) + len(self.additional_pairs)
        self.non_zero_ratio = (
            len(self.fully_non_zero_pairs) / total_pairs if total_pairs > 0 else 0
        )

        self.batches = []

    def shuffle_batches(self):
        if self.phase == "train":
            np.random.shuffle(self.fully_non_zero_pairs)
            np.random.shuffle(self.additional_pairs)

        non_zero_idx = 0
        zero_idx = 0

        self.batches = []

        num_non_zero = int(round(self.non_zero_ratio * self.batch_size))
        num_zero = self.batch_size - num_non_zero

        while non_zero_idx < len(self.fully_non_zero_pairs) or zero_idx < len(
            self.additional_pairs
        ):
            batch = []

            for _ in range(num_non_zero):
                if non_zero_idx < len(self.fully_non_zero_pairs):
                    batch.append(self.fully_non_zero_pairs[non_zero_idx])
                    non_zero_idx += 1

            for _ in range(num_zero):
                if zero_idx < len(self.additional_pairs):
                    batch.append(self.additional_pairs[zero_idx])
                    zero_idx += 1

            if len(batch) == self.batch_size:
                self.batches.append(batch)

        if self.phase == "train":
            np.random.shuffle(self.batches)

    def __iter__(self):
        self.shuffle_batches()
        for batch in self.batches:
            yield batch

    def __len__(self):
        return len(self.batches)


def get_network_new(args):
        # """Initialize SwinUNETR model for single-head segmentation"""
        encoderSettings = {
            "kernel_size": (3, 3, 3, 3, 3),
            "upsample_kernel_size": (2, 2, 2, 2),
            "strides": (1, 2, 2, 2, 2),
        }

        model = DynUNet(
            spatial_dims=3,
            in_channels=args.in_chans,
            out_channels=args.out_channels,  # Intermediate out_channels
            kernel_size=encoderSettings["kernel_size"],
            strides=encoderSettings["strides"],
            upsample_kernel_size=encoderSettings["upsample_kernel_size"],
        )
        # model = LongiUNet(
        # input_channels=args.in_chans,
        # num_classes=args.out_channels,
        # dual_head=False,
        # backbone_class_name="dynamic_network_architectures.architectures.unet.PlainConvUNet",
        # n_stages=5,
        # features_per_stage=[32, 64, 128, 256, 320],
        # conv_op=nn.Conv3d,
        # kernel_sizes=[[3,3,3]]*5,
        # strides=[[1,1,1], [2,2,2], [2,2,2], [2,2,2], [2,2,2]],
        # n_conv_per_stage=2,
        # n_conv_per_stage_decoder=2,
        # conv_bias=True,
        # norm_op=nn.InstanceNorm3d,
        # dropout_op=None,
        # nonlin=nn.LeakyReLU,
        # deep_supervision=False  # Set True if you want auxiliary outputs
        # )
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
    metric_logger = misc.MetricLogger(delimiter=" ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print("log_dir: {}".format(log_writer.log_dir))

    for data_iter_step, (samples, targets) in enumerate(
        metric_logger.log_every(data_loader, print_freq, header)
    ):
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args
            )

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=True):
            outputs = model(samples)
            loss = criterion(outputs, targets)

        loss_value = loss.item()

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

        #torch.cuda.synchronize()

        metric_logger.update(loss=loss_value)

        min_lr = 10.0
        max_lr = 0.0
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])
        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)

        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar("loss", loss_value_reduce, epoch_1000x)
            log_writer.add_scalar("lr", max_lr, epoch_1000x)


        del samples, targets
        sys.stdout.flush()
        #torch.cuda.empty_cache()

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, model_type):
    """Evaluate the model and calculate metrics using MONAI metrics."""
    dice_metric = DiceMetric(include_background=False, reduction="mean", ignore_empty=False)
    criterion = DiceFocalLoss(include_background=False, reduction="mean", softmax=True)

    metric_logger = misc.MetricLogger(delimiter=" ")
    header = "Test:"

    model.eval()

    outGT = torch.FloatTensor().to(device)
    outPRED = torch.FloatTensor().to(device)

    for batch in metric_logger.log_every(data_loader, 10, header):
        images, target = batch
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=True):
            output = model(images)
            loss = criterion(output, target)

        output = torch.argmax(output, dim=1, keepdim=True)
        target = torch.argmax(target, dim=1, keepdim=True)

        outPRED = torch.cat((outPRED, output), 0)
        outGT = torch.cat((outGT, target), 0)

        metric_logger.update(loss=loss.item())

    dice_score = dice_metric(outPRED, outGT)
    metric_logger.update(dice=dice_score.mean().item())

    metric_logger.synchronize_between_processes()

    del outGT, outPRED

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def get_new_labels(mask_tp1, mask_tp2):
    """Get new lesions in tp2 that don't overlap with tp1."""
    # Label connected components in both masks
    print("Shape of mask_tp1:", mask_tp1.shape)
    print("Shape of mask_tp2:", mask_tp2.shape)
    mask_tp1_labeled, num_tp1 = scipy.ndimage.label(mask_tp1)
    mask_tp2_labeled, num_tp2 = scipy.ndimage.label(mask_tp2)

    new_mask = np.zeros_like(mask_tp2)

    # Iterate over each label in mask_tp2
    for label in range(1, num_tp2 + 1):  # Labels start from 1
        component_mask = mask_tp2_labeled == label  # Extract this component
        
        # Check if it overlaps with any part of mask_tp1
        if not np.any(mask_tp1[component_mask]):  
            new_mask[component_mask] = label  # Keep only new components

    return new_mask


@torch.no_grad()
def evaluate_test(data_loader, model_1, model_2, device, fold, args):
    """
    Evaluate using two models:
    - model_1: predicts label1 (baseline/tp1)
    - model_2: predicts label2 (follow-up/tp2)
    - compute diff from predictions
    """
    metrics, lesion_results_list = [], []
    metric_logger = misc.MetricLogger(delimiter=" ")
    header = "Test:"

    metric_fns = ["dice", "jc", "hd", "asd", "precision", "se", "sp", "F1"]

    # Total metrics: first half for label1, second half for label_diff
    total_metrics = torch.zeros(2 * len(metric_fns)).to(device)
    all_patient_metrics = []
    empty_total_metrics = torch.zeros(len(metric_fns)).to(device)
    nonempty_total_metrics = torch.zeros(len(metric_fns)).to(device)
    empty_count = 0
    nonempty_count = 0
    empty_patient_metrics = []
    nonempty_patient_metrics = []

    patient_records = []

    model_1.eval()
    model_2.eval()

    with torch.no_grad():
        n_samples = 0

        for batch in metric_logger.log_every(data_loader, 10, header):
            # Unpack all three labels
            data, target_1, target_2, target_diff = batch
            target_1 = target_1.to(device, non_blocking=True)
            target_2 = target_2.to(device, non_blocking=True)
            target_diff = target_diff.to(device, non_blocking=True)

            B, ch, H, W, D = data.shape
            C = ch // 2
            img1_batch = data[:, :C, :, :, :]  # baseline images
            img2_batch = data[:, C:, :, :, :]  # follow-up images
            
            print(f"shape img1_batch: {img1_batch.shape}, shape img2_batch: {img2_batch.shape}")
            
            # ============ MODEL 1: Predict label1 (baseline) ============
            output_1, score_1 = test_single_case_cross(
                model_1,
                img1_batch[0].cpu(),
                stride_xy=32,
                stride_z=32,
                patch_size=(args.patch_size, args.patch_size, args.patch_size),
                num_classes=args.nb_classes,
                device=device
            )
            
            # ============ MODEL 2: Predict label2 (follow-up) ============
            output_2, score_2 = test_single_case_cross(
                model_2,
                img2_batch[0].cpu(),
                stride_xy=32,
                stride_z=32,
                patch_size=(args.patch_size, args.patch_size, args.patch_size),
                num_classes=args.nb_classes,
                device=device
            )

            # ============ COMPUTE DIFF FROM PREDICTIONS ============
            output_diff = get_new_labels(output_1, output_2)

            # Convert to tensors
            output_1 = torch.from_numpy(output_1).to(device).unsqueeze(0).unsqueeze(0)
            output_2 = torch.from_numpy(output_2).to(device).unsqueeze(0).unsqueeze(0)
            output_diff = torch.from_numpy(output_diff).to(device).unsqueeze(0).unsqueeze(0)
            
            target_1 = torch.argmax(target_1, dim=1, keepdim=True)
            target_2 = torch.argmax(target_2, dim=1, keepdim=True)
            target_diff = torch.argmax(target_diff, dim=1, keepdim=True)

            # Remove batch and channel dimensions for 3D volume [H, W, D]
            output_vol_1 = output_1[0, 0].float()
            target_vol_1 = target_1[0, 0].float()
            output_vol_diff = output_diff[0, 0].float()
            target_vol_diff = target_diff[0, 0].float()

            n_samples += 1

            path = os.path.join(args.output_dir, "test")
            os.makedirs(path, exist_ok=True)
            patient_metrics = torch.zeros(2 * len(metric_fns)).to(device)

            # Evaluate both label1 and label_diff
            evaluate_3D(
                output_vol_1,
                target_vol_1,
                output_vol_diff,
                target_vol_diff,
                metric_fns,
                path,
                n_samples,
                patient_metrics,
                total_metrics,
                device,
                lesion_results_list
            )

            all_patient_metrics.append(patient_metrics.clone())

            # Check if empty or non-empty (based on DIFF GT)
            is_empty = torch.sum(target_vol_diff) == 0

            if is_empty:
                empty_patient_metrics.append(patient_metrics.clone())
                # Only add the DIFF component to empty totals
                empty_total_metrics += patient_metrics[len(metric_fns):]
                empty_count += 1
            else:
                nonempty_patient_metrics.append(patient_metrics.clone())
                nonempty_total_metrics += patient_metrics[len(metric_fns):]
                nonempty_count += 1

            # Store record for CSV (both LABEL1 and DIFF)
            patient_record = {
                'patient_id': int(n_samples),
                'is_empty': is_empty.item() if isinstance(is_empty, torch.Tensor) else bool(is_empty)
            }
            for i, met in enumerate(metric_fns):
                patient_record[f'{met}_label1'] = patient_metrics[i].item()
                patient_record[f'{met}_diff'] = patient_metrics[i + len(metric_fns)].item()
            patient_records.append(patient_record)

            print("---------------------------------")
            print(f"Patient {int(n_samples)}:")
            for i, met in enumerate(metric_fns):
                print(f" {met} (label1): {patient_metrics[i].item()}")
                print(f" {met} (diff): {patient_metrics[i + len(metric_fns)].item()}")
            sys.stdout.flush()

        # Save per-patient metrics to CSV
        df = pd.DataFrame(patient_records)
        csv_path = os.path.join(args.output_dir, "test", f"per_patient_metrics_{fold}.csv")
        df.to_csv(csv_path, index=False)
        print(f"\nPer-patient metrics saved to: {csv_path}")

        df = pd.DataFrame(lesion_results_list)
        csv_path = os.path.join(args.output_dir, "test", f"per_patient_lesion_metrics_{fold}.csv")
        df.to_csv(csv_path, index=False)
        print(f"Lesion metrics saved to {csv_path}")

        print("================================")
        print("Averaged over all patients:")

        # LABEL1: mean ± std over patients
        for i, met in enumerate(metric_fns):
            mean_metric_label1 = total_metrics[i].item() / max(n_samples, 1)
            patient_metrics_np_label1 = np.array([pm[i].item() for pm in all_patient_metrics])
            std_metric_label1 = np.std(patient_metrics_np_label1) if len(patient_metrics_np_label1) else 0.0
            print(f" {met} (label1): {mean_metric_label1:.4f} ± {std_metric_label1:.4f}")
            metrics.append(mean_metric_label1)

        # DIFF: empty / non-empty groups
        for i, met in enumerate(metric_fns):
            if empty_count > 0:
                mean_metric_empty = empty_total_metrics[i].item() / empty_count
                patient_metrics_np_empty = np.array([pm[i + len(metric_fns)].item() for pm in empty_patient_metrics])
                std_metric_empty = np.std(patient_metrics_np_empty) if len(patient_metrics_np_empty) else 0.0
                print(f" {met} (diff, empty): {mean_metric_empty:.4f} ± {std_metric_empty:.4f}")
                metrics.append(mean_metric_empty)
            if nonempty_count > 0:
                mean_metric_nonempty = nonempty_total_metrics[i].item() / nonempty_count
                patient_metrics_np_nonempty = np.array([pm[i + len(metric_fns)].item() for pm in nonempty_patient_metrics])
                std_metric_nonempty = np.std(patient_metrics_np_nonempty) if len(patient_metrics_np_nonempty) else 0.0
                print(f" {met} (diff, non-empty): {mean_metric_nonempty:.4f} ± {std_metric_nonempty:.4f}")
                metrics.append(mean_metric_nonempty)

    return metrics


@torch.no_grad()
def evaluate_3D(
    output_vol_1,
    target_vol_1,
    output_vol_diff,
    target_vol_diff,
    metric_fns,
    path,
    patient,
    patient_metrics,
    total_metrics,
    device,
    lesion_results_list
):
    """
    Evaluate 3D segmentation results for both label1 and label_diff.
    """
    prefix = f"patient_{int(patient)}"
    
    # Convert to numpy
    output_vol_1 = output_vol_1.int().cpu().detach().numpy()
    target_vol_1 = target_vol_1.int().cpu().detach().numpy()
    output_vol_diff = output_vol_diff.int().cpu().detach().numpy()
    target_vol_diff = target_vol_diff.int().cpu().detach().numpy()
    
    # ===== SAVE NIFTI FILES =====
    nibabel.save(
        nibabel.Nifti1Image(output_vol_1.astype(np.uint8), np.eye(4)),
        os.path.join(path, f"{prefix}_pred_label1.nii.gz"),
    )
    nibabel.save(
        nibabel.Nifti1Image(target_vol_1.astype(np.uint8), np.eye(4)),
        os.path.join(path, f"{prefix}_gt_label1.nii.gz"),
    )
    nibabel.save(
        nibabel.Nifti1Image(output_vol_diff.astype(np.uint8), np.eye(4)),
        os.path.join(path, f"{prefix}_pred_diff.nii.gz"),
    )
    nibabel.save(
        nibabel.Nifti1Image(target_vol_diff.astype(np.uint8), np.eye(4)),
        os.path.join(path, f"{prefix}_gt_diff.nii.gz"),
    )

    # ===== METRIC COMPUTATION =====
    metrics_label1, lesion_counts_label1 = calculate_metric_percase(
        output_vol_1, target_vol_1
    )
    metrics_diff, lesion_counts_diff = calculate_metric_percase(
        output_vol_diff, target_vol_diff
    )

    K = len(metric_fns)
    assert len(metrics_label1) == K and len(metrics_diff) == K, \
        f"Metric length mismatch: got {len(metrics_label1)} & {len(metrics_diff)} vs expected {K}"

    # Accumulate metrics: first half label1, second half diff
    for i in range(K):
        patient_metrics[i] += float(metrics_label1[i])
        total_metrics[i] += float(metrics_label1[i])
    for i in range(K):
        patient_metrics[i + K] += float(metrics_diff[i])
        total_metrics[i + K] += float(metrics_diff[i])

    # ===== STORE LESION RESULTS (for CSV) =====
    if lesion_results_list is not None:
        lesion_results_list.append({
            'patient_id': int(patient),

            # Label1 lesion stats
            'TP_label1': lesion_counts_label1['TP'],
            'FN_label1': lesion_counts_label1['FN'],
            'FP_label1': lesion_counts_label1['FP'],
            'total_gt_lesions_label1': lesion_counts_label1['total_gt'],
            'total_pred_lesions_label1': lesion_counts_label1['total_pred'],
            'sensitivity_lesion_label1': lesion_counts_label1['sel'],
            'precision_lesion_label1': lesion_counts_label1['pl'],
            'f1_lesion_label1': lesion_counts_label1['F1'],

            # Diff lesion stats
            'TP_diff': lesion_counts_diff['TP'],
            'FN_diff': lesion_counts_diff['FN'],
            'FP_diff': lesion_counts_diff['FP'],
            'total_gt_lesions_diff': lesion_counts_diff['total_gt'],
            'total_pred_lesions_diff': lesion_counts_diff['total_pred'],
            'sensitivity_lesion_diff': lesion_counts_diff['sel'],
            'precision_lesion_diff': lesion_counts_diff['pl'],
            'f1_lesion_diff': lesion_counts_diff['F1'],
        })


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
    """Load train, val, and test indices for fold k from split files."""
    dataset_whole = np.load(os.path.join(indices_path, "dataset_whole.npy"))
    train_ids = pickle.load(open(os.path.join(indices_path, f"train_{k}"), "rb"))
    val_ids = pickle.load(open(os.path.join(indices_path, f"val_{k}"), "rb"))
    test_ids = pickle.load(open(os.path.join(indices_path, f"test_{k}"), "rb"))

    train_set = dataset_whole[train_ids]
    val_set = dataset_whole[val_ids]
    test_set = dataset_whole[test_ids]

    return train_set, val_set, test_set


def main(args):
    device = torch.device(args.device)
    total_metrics = []

    output_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(output_dir, exist_ok=True)
    patch_size = (args.patch_size, args.patch_size, args.patch_size)

    if args.log_dir is not None:
        log_dir = os.path.join(args.log_dir)
        os.makedirs(log_dir, exist_ok=True)

    for fold in range(args.k_folds):
        print(f"Starting fold {fold + 1}/{args.k_folds}")

        train_set, val_set, test_set = load_split_indices(fold, args.indices_path)

        train_data = DatasetSeg(
            args.data_dir,
            train_set,
            transforms=get_transforms_cross("train", patch_size),
            phase="train",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )

        test_data = DatasetSeg(
            args.data_dir,
            test_set,
            transforms=get_transforms_cross("test", patch_size),
            phase="test",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )

        val_data = DatasetSeg(
            args.data_dir,
            val_set,
            transforms=get_transforms_cross("val", patch_size),
            phase="val",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )

        train_dataloader = DataLoader(
            train_data,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
        )
        val_dataloader = DataLoader(
            val_data,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
        )
        test_dataloader = DataLoader(
            test_data,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
        )

        # model_ = get_network_new(args).to(device)
        # model_without_ddp = model_
        # num_params = sum(p.numel() for p in model_.parameters()) / 10**6
        # print(f"Model size: {num_params:.2f}M")

        # eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

        # if args.lr is None:
        #     args.lr = args.blr * eff_batch_size / 256

        # print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
        # print("actual lr: %.2e" % args.lr)

        # param_groups = optim_factory.add_weight_decay(model_without_ddp, args.weight_decay)
        # optimizer = torch.optim.AdamW(param_groups, lr=args.lr,)
        # loss_scaler = NativeScaler()

        # criterion = DiceFocalLoss(
        #     include_background=False, 
        #     softmax=True, 
        #     reduction="mean"
        # ).to(device)

        # log_writer_train = SummaryWriter(log_dir=os.path.join(log_dir, "train_ft"))
        # log_writer_val = SummaryWriter(log_dir=os.path.join(log_dir, "val_ft"))

        # print(f"Training for {args.epochs} epochs")
        # start_time = time.time()
        # max_dice, dice = 0, 0

        # for epoch in range(args.epochs):
        #     train_stats = train_one_epoch(
        #         model_,
        #         criterion,
        #         train_dataloader,
        #         optimizer,
        #         device,
        #         epoch,
        #         loss_scaler,
        #         args.clip_grad,
        #         log_writer=log_writer_train,
        #         args=args,
        #         mix_up_fn=None,
        #     )

        #     if epoch % 10 == 0 or epoch == args.epochs - 1:
        #         model_.eval()
        #         dice = test_patch.var_all_case_cross(
        #             model_, 
        #             loader=val_dataloader, 
        #             num_classes=args.nb_classes, 
        #             patch_size=patch_size, 
        #             stride_xy=64, 
        #             stride_z=64, 
        #             device=device
        #         )

        #         print(f"Dice - Val: {dice:.6f}")
        #         sys.stdout.flush()

        #     max_dice = select_best_model(
        #         args=args,
        #         epoch=epoch,
        #         loss_scaler=loss_scaler,
        #         max_val=max_dice,
        #         model=model_,
        #         optimizer=optimizer,
        #         cur_val=dice,
        #         model_name=f"fold_{fold}_best_dice_model",
        #         output_dir=output_dir,
        #     )

        #     log_writer_train.add_scalar("ft/train_loss", train_stats["loss"], epoch)
        #     log_writer_train.add_scalar("ft/val_dice", dice, epoch)
            
        #     if misc.is_main_process():
        #         log_writer_train.flush()
            
        #     log_stats = {
        #         **{f"train_{k}": v for k, v in train_stats.items()},
        #         "epoch": epoch,
        #     }
        #     with open(os.path.join(output_dir, "training_log.txt"), "a") as f:
        #         f.write(json.dumps(log_stats) + "\n")

        # total_time = time.time() - start_time
        # total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        # print(f"Training time for fold {fold + 1}: {total_time_str}")

        checkpoint_dir_tp1 = os.path.join("/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/unet_1/checkpoints")
        checkpoint_dir_tp2 = os.path.join("/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/unet_2/checkpoints")
        
        # Load checkpoint 1 (for label1/baseline prediction)
        checkpoint_path_1 = os.path.join(
            checkpoint_dir_tp1, f"checkpoint-fold_{fold}_best_dice_model.pth"
        )
        print(f"Loading Model 1 from: {checkpoint_path_1}")
        
        if not os.path.exists(checkpoint_path_1):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path_1}")
        
        checkpoint_1 = torch.load(checkpoint_path_1, map_location="cpu", weights_only=False)
        model_1 = get_network_new(args)
        model_1.load_state_dict(checkpoint_1["model"], strict=False)
        model_1.to(device)
        model_1.eval()
        
        # Load checkpoint 2 (for label2/follow-up prediction)
        checkpoint_path_2 = os.path.join(
            checkpoint_dir_tp2, f"checkpoint-fold_{fold}_best_dice_model.pth"
        )
        print(f"Loading Model 2 from: {checkpoint_path_2}")
        
        if not os.path.exists(checkpoint_path_2):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path_2}")
        
        checkpoint_2 = torch.load(checkpoint_path_2, map_location="cpu", weights_only=False)
        model_2 = get_network_new(args)
        model_2.load_state_dict(checkpoint_2["model"], strict=False)
        model_2.to(device)
        model_2.eval()
        
        print(f"\nEvaluating with:")
        print(f"  - Model 1 (TP1): {checkpoint_path_1}")
        print(f"  - Model 2 (TP2): {checkpoint_path_2}")
        print()
        
        # Evaluate the models on the test set
        fold_metric = evaluate_test(
            data_loader=test_dataloader,
            model_1=model_1,
            model_2=model_2,
            device=device,
            fold=fold,
            args=args,
        )
        
        total_metrics.append(fold_metric)
        
        # Clean up GPU memory
        del model_1, model_2, checkpoint_1, checkpoint_2
        torch.cuda.empty_cache()

    print("================================")
    print("Final averaged metrics:")
    for i, met in enumerate(["Dice", "Jaccard", "HD", "ASD", "Precision", "Sensitivity", "Specificity", "F1"]):
        metrics_per_fold = [fold[i] for fold in total_metrics]
        mean_metric = np.mean(metrics_per_fold)
        std_metric = np.std(metrics_per_fold)
        print(f" {met}: Mean = {mean_metric:.4f}, Std Dev = {std_metric:.4f}")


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


if __name__ == "__main__":
    args = get_args_parser()
    args = args.parse_args()
    set_seed(args.seed)
    main(args)
