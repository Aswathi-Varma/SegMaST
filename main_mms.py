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
from utils.metrics import calculate_metric_percase
from timm.optim import optim_factory
from scipy.ndimage import rotate
from torch.utils.tensorboard import SummaryWriter
import wandb
from dataset_mms.DatasetSeg import DatasetSeg
from utils import test_patch_2d as test_patch
from utils.transforms import get_transforms_mms_2d
from torch.utils.data import DataLoader, Sampler
from model.SegMaST import SegMaST
from model.SegFormer import SegFormer
import utils.misc as misc
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
import utils.lr_sched as lr_sched
from utils.vivim_loss import CustomDiceFocalLoss
from utils.metrics import LesionF1ScoreCalculator, EvalDiceScore, EvalPPV, EvalVolumeDifference, EvalLFPR, EvalLTPR
from utils.processing import postprocessing
from monai.metrics import DiceMetric
import torchvision.transforms as T
import utils.lr_decay as lrd
from utils.test_patch_2d import test_single_case_mms
import pandas as pd
sys.stdout = open("/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/segmast-new-inf.log", "w")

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
        pred_diff = samples['pred_diff'].to(device)
        label = samples['label'].to(device)
        label_diff = samples['label_diff'].to(device)

        logs = {}
        for i in range(min(4, image_1.shape[0])):
            # Select first channel from 2-channel images: (B, C, H, W) -> select C=0
            img_1 = image_1[i, 0].cpu().squeeze().numpy()  # First channel of timepoint 1
            img_2 = image_2[i, 0].cpu().squeeze().numpy()  # First channel of timepoint 2
            
            lbl = label[i].cpu().squeeze().numpy()
            lbl_diff = label_diff[i].cpu().squeeze().numpy()
            
            prd = pred[i].cpu().squeeze().numpy()
            prd_diff = pred_diff[i].cpu().squeeze().numpy()

            logs[f"{step_name}/sample_{i}_epoch_{epoch}"] = [
                wandb.Image(normalize_slice(img_1), caption="Image BL (Ch0)"),
                wandb.Image(normalize_slice(img_2), caption="Image PR (Ch0)"),
                wandb.Image(lbl, caption="Label"),
                wandb.Image(prd, caption="Pred"),
                wandb.Image(lbl_diff, caption="Label Diff"),
                wandb.Image(prd_diff, caption="Pred Diff"),
            ]
        wandb.log(logs, step=epoch)


def get_args_parser():
    parser = argparse.ArgumentParser("MSLesSeg training", add_help=False)

    parser.add_argument(
        "--accum_iter",
        default=1,
        type=int,
        help="Accumulate gradient iterations (for increasing the effective batch size da memory constraints)",
    )
    # Model parameters
    parser.add_argument(
        "--model",
        default="SegFormer3D",
        type=str,
        metavar="MODEL",
        help="Name of model to train",
    )
    parser.add_argument(
        "--patch_size", default=128, type=int, help="Patch size for aug"
    )
    parser.add_argument("--k_folds", default=5, type=int, help="number of folds")
    parser.add_argument("--image_dim", default="2", type=int, help="Image dimension")
    parser.add_argument(
        "--num_frames", default=2, type=int, help="Number of frames in the input"
    )
    # segform change
    parser.add_argument(
        "--in_channels", default=2, type=int, help="Number of channels in the input"
    )
    parser.add_argument(
        "--out_channels", default=2, type=int, help="Number of channels in the output"
    )
    parser.add_argument(
        "--batch_size", default=32, type=int, help="Batch size for training"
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
        metavar="LR",  # earlier 0
        help="lower lr bound for cyclic schedulers that hit 0",
    )
    parser.add_argument(
        "--epochs", default=150, type=int, help="Number of epochs to train"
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
        default=1.0,
        metavar="NORM",
        help="Clip gradient norm (default: None, no clipping)",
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
        help="Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.",
    )
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)
    parser.add_argument("--resume", default="", help="resume from checkpoint")
    parser.add_argument("--mask_mode", default="concatenate to image", help="mask mode")
    parser.add_argument(
        "--checkpoint_dir",
        default="/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_dynunet/checkpoints/",
        help="path where to save",
    )
    parser.add_argument(
        "--output_dir",
        default="/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/segmast_jitt_128",
        help="path where to save",
    )
    parser.add_argument(
        "--log_dir",
        default="/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/segmast_jitt_128",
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
        default="/vol/miltank/users/aswa/mms_data",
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
    parser.add_argument(
        "--layer_decay",
        type=float,
        default=0.75,
        help="layer-wise learning rate decay (default: 0.75)",
    )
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
        print(f"Non-zero sample ratio: {self.non_zero_ratio:.2f}")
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

            # Shuffle within batch
            np.random.shuffle(batch)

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
    model = SegMaST(
        in_chans=args.in_channels,
        num_classes=args.nb_classes,
        num_frames=args.num_frames,
    )

    # model = SegFormer(
    #     in_chans=args.in_channels,
    #     num_classes=args.nb_classes,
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
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)
    print_freq = 20

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print("log_dir: {}".format(log_writer.log_dir))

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
            
        # # Convert to binary masks for logging
        # label = torch.argmax(targets, dim=1)
        # pred = torch.argmax(outputs, dim=1)
        # label_diff = torch.argmax(targets_diff, dim=1)
        # pred_diff = torch.argmax(outputs_diff, dim=1)
        # image_1, image_2 = samples[:,0], samples[:,1]
        
        # sample_dict = {
        #     'image_1': image_1,
        #     'image_2': image_2,
        #     'label': label,
        #     'pred': pred,
        #     'label_diff': label_diff,
        #     'pred_diff': pred_diff,
        # }
        
        # if (data_iter_step + 1) % (64 * accum_iter) == 0:
        #     log_predictions_to_wandb(
        #             samples=sample_dict,
        #             step_name="train_images",
        #             epoch=epoch,
        #             )
        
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
    criterion = CustomDiceFocalLoss(include_background=True, reduction="mean", softmax=True, device=device).to(device)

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

def _maybe_swap_hw(t, want_h, want_w):
        # t is [N, h, w]; if h/w are flipped vs desired, transpose last two dims.
        h, w = t.shape[-2], t.shape[-1]
        if (h, w) == (want_h, want_w):
            return t
        elif (h, w) == (want_w, want_h):
            return t.transpose(1, 2).contiguous()
        else:
            raise RuntimeError(
                f"Slice size {h}x{w} doesn't match either {want_h}x{want_w} or {want_w}x{want_h}"
            )

def build_avg_volume_from_axis_stacks(stacks, rot_res):
        """
        stacks: dict {0: [D, h0, w0], 1: [H, h1, w1], 2: [W, h2, w2]}
        rot_res: (D, H, W)
        Returns (avg_vol: [D, H, W], target_vol_shape tuple)
        """
        D, H, W = rot_res

        # Expect shapes per axis up to an optional last-dim swap:
        # axis 0: [D, H, W]
        s0 = _maybe_swap_hw(stacks[0], H, W)  # -> [D, H, W]

        # axis 1: [H, D, W]  -> permute(1,0,2) => [D, H, W]
        s1 = _maybe_swap_hw(stacks[1], D, W)  # keep as [H, D, W] (or swapped to [H, W, D] then error)
        if s1.shape[-2:] != (D, W):  # if last two aren't (D, W) after swap, it's incompatible
            raise RuntimeError(f"Axis 1 stack must end up [H, D, W], got {tuple(s1.shape)}")
        vol1 = s1.permute(1, 0, 2).contiguous()  # [D, H, W]

        # axis 2: [W, D, H]  -> permute(1,2,0) => [D, H, W]
        s2 = _maybe_swap_hw(stacks[2], D, H)
        if s2.shape[-2:] != (D, H):
            raise RuntimeError(f"Axis 2 stack must end up [W, D, H], got {tuple(s2.shape)}")
        vol2 = s2.permute(1, 2, 0).contiguous()  # [D, H, W]

        avg_vol = (s0 + vol1 + vol2) / 3.0
        return avg_vol, (D, H, W)

# Evaluate the model on the test set
# Evaluate the model on the test set
@torch.no_grad()
def evaluate_test(data_loader, model, device, fold):
    metrics, lesion_results_list = [], []
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = "Test:"

    metric_fns = ["dice", "jc", "hd", "asd", "precision", "se", "sp", "F1"]
    rot_res = [193, 193, 229]
    K = len(metric_fns)

    # Totals for MAIN + DIFF (concat): [K(main) + K(diff)]
    total_metrics = torch.zeros(2 * K, device=device)

    all_patient_metrics = []  # each is length 2K (main + diff)

    # For diff-only empty/non-empty summaries
    empty_total_metrics = torch.zeros(K, device=device)
    nonempty_total_metrics = torch.zeros(K, device=device)
    empty_count = 0
    nonempty_count = 0
    empty_patient_metrics = []
    nonempty_patient_metrics = []

    patient_records = []

    model.eval()

    with torch.no_grad():
        n_samples = 0
        axis = 0
        c_axis = 0

        # Per-axis accumulators for MAIN and DIFF probabilities
        output_main_agg = {0: None, 1: None, 2: None}
        output_diff_agg = {0: None, 1: None, 2: None}

        # Targets from axis 0 (MAIN & DIFF)
        target_agg_main = None
        target_agg_diff = None

        counters = {0: 0, 1: 0, 2: 0}

        for batch in metric_logger.log_every(data_loader, 10, header):
            data, target_main, target_diff = batch
            data = data.to(device)
            target_main = target_main.to(device)
            target_diff = target_diff.to(device)

            # ---- handle both shapes for data ----
            if data.ndim == 5:
                # (B, 2, C, H, W)
                img1_batch, img2_batch = data.unbind(dim=1)  # each (B,C,H,W)
            elif data.ndim == 4:
                # (B, 2C, H, W)
                B, ch, H, W = data.shape
                assert ch % 2 == 0, f"Expected even channels for (B,2C,H,W), got {ch}"
                C = ch // 2
                img1_batch = data[:, :C, :, :]
                img2_batch = data[:, C:, :, :]
            else:
                raise ValueError(f"Unexpected data shape: {data.shape}")

            # Assume B == 1 in your test loader
            img1 = img1_batch[0]  # (C,H,W)
            img2 = img2_batch[0]  # (C,H,W)

            # ---- call inference: get probability maps ----
            _, _, score_map_main, score_map_diff = test_single_case_mms(
                model,
                img1,
                img2,
                stride_x=20,
                stride_y=20,
                patch_size=(args.patch_size, args.patch_size),
                num_classes=1,
                separate_timepoints=False,
            )

            # score_map_*: [1,H,W] -> [H,W]
            output_main = score_map_main[0]  # [H,W], probs
            output_diff = score_map_diff[0]  # [H,W], probs

            # Targets -> binary [B,H,W]
            target_main_bin = torch.argmax(target_main, dim=1)  # [B,H,W]
            target_diff_bin = torch.argmax(target_diff, dim=1)  # [B,H,W]

            # Lazily allocate per-axis buffers using incoming H,W
            if output_diff_agg[axis] is None:
                H_in, W_in = output_diff.shape[-2], output_diff.shape[-1]
                output_diff_agg[axis] = torch.zeros(
                    (rot_res[axis], H_in, W_in),
                    device=device,
                    dtype=torch.float32,
                )
                output_main_agg[axis] = torch.zeros(
                    (rot_res[axis], H_in, W_in),
                    device=device,
                    dtype=torch.float32,
                )
                if axis == 0:
                    target_agg_diff = torch.zeros(
                        (rot_res[0], H_in, W_in),
                        device=device,
                        dtype=torch.float32,
                    )
                    target_agg_main = torch.zeros(
                        (rot_res[0], H_in, W_in),
                        device=device,
                        dtype=torch.float32,
                    )

            # Fill per-axis stacks (B=1 → just use index 0)
            idx = counters[axis]
            if idx >= rot_res[axis]:
                raise RuntimeError(
                    f"Received more slices ({idx+1}) than rot_res[{axis}]={rot_res[axis]}"
                )

            output_diff_agg[axis][idx] = output_diff.float()      # [H,W]
            output_main_agg[axis][idx] = output_main.float()      # [H,W]
            if axis == 0:
                target_agg_diff[idx] = target_diff_bin[0].float() # [H,W]
                target_agg_main[idx] = target_main_bin[0].float() # [H,W]

            counters[axis] += 1
            c_axis += 1

            # Move to next axis when we've consumed its slices
            if c_axis == rot_res[axis]:
                axis += 1
                c_axis = 0

                # If we just finished axis 2, we have a full patient → evaluate
                if axis == 3:
                    path = os.path.join(args.output_dir, "test")
                    os.makedirs(path, exist_ok=True)
                    patient_metrics = torch.zeros(2 * K, device=device)

                    # Reconstruct averaged 3D PROBABILITY volumes from axis stacks
                    avg_vol_diff, (D, H, W) = build_avg_volume_from_axis_stacks(
                        output_diff_agg, rot_res
                    )  # [D,H,W] probs
                    avg_vol_main, _ = build_avg_volume_from_axis_stacks(
                        output_main_agg, rot_res
                    )  # [D,H,W] probs

                    # Targets: ensure [D,H,W]
                    target_axis0_diff_fixed = _maybe_swap_hw(target_agg_diff, H, W)
                    target_axis0_main_fixed = _maybe_swap_hw(target_agg_main, H, W)
                    target_vol_diff = target_axis0_diff_fixed
                    target_vol_main = target_axis0_main_fixed

                    n_samples += 1

                    # Evaluate volumes for this patient
                    evaluate_3D(
                        avg_vol_main,        # [D,H,W] probs
                        avg_vol_diff,        # [D,H,W] probs
                        target_vol_main,     # [D,H,W] 0/1
                        target_vol_diff,     # [D,H,W] 0/1
                        metric_fns,
                        path,
                        n_samples,
                        patient_metrics,
                        total_metrics,
                        device,
                        fold,
                        lesion_results_list,
                    )

                    # Reset for next patient
                    axis = 0
                    c_axis = 0
                    counters = {0: 0, 1: 0, 2: 0}
                    output_diff_agg = {0: None, 1: None, 2: None}
                    output_main_agg = {0: None, 1: None, 2: None}
                    target_agg_diff = None
                    target_agg_main = None

                    all_patient_metrics.append(patient_metrics.clone())

                    # Empty / non-empty based on DIFF GT
                    is_empty = (target_vol_diff.sum() == 0)

                    if is_empty:
                        empty_patient_metrics.append(patient_metrics.clone())
                        empty_total_metrics += patient_metrics[K:]  # diff part
                        empty_count += 1
                    else:
                        nonempty_patient_metrics.append(patient_metrics.clone())
                        nonempty_total_metrics += patient_metrics[K:]
                        nonempty_count += 1

                    # CSV record
                    patient_record = {
                        "patient_id": int(n_samples),
                        "is_empty": bool(is_empty),
                    }
                    for i, met in enumerate(metric_fns):
                        patient_record[f"{met}_main"] = patient_metrics[i].item()
                        patient_record[f"{met}_diff"] = patient_metrics[i + K].item()
                    patient_records.append(patient_record)

                    print("---------------------------------")
                    print(f"Patient {int(n_samples)}:")
                    for i, met in enumerate(metric_fns):
                        print(f"      {met} (main): {patient_metrics[i].item()}")
                        print(f"      {met} (diff): {patient_metrics[i + K].item()}")
                    sys.stdout.flush()

    # Save per-patient metrics CSV
    df = pd.DataFrame(patient_records)
    csv_path = os.path.join(args.output_dir, "test", f"per_patient_metrics_{fold}.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nPer-patient metrics saved to: {csv_path}")

    df = pd.DataFrame(lesion_results_list)
    csv_path = os.path.join(
        args.output_dir, "test", f"per_patient_lesion_metrics_{fold}.csv"
    )
    df.to_csv(csv_path, index=False)
    print(f"Lesion metrics saved to {csv_path}")

    print("================================")
    print("Averaged over all patients:")

    # MAIN: mean ± std over patients
    for i, met in enumerate(metric_fns):
        mean_metric_main = total_metrics[i].item() / max(n_samples, 1)
        patient_metrics_np_main = np.array([pm[i].item() for pm in all_patient_metrics])
        std_metric_main = np.std(patient_metrics_np_main) if len(patient_metrics_np_main) else 0.0
        print(f"      {met} (main): {mean_metric_main:.4f} ± {std_metric_main:.4f}")
        metrics.append(mean_metric_main)

    # DIFF: empty / non-empty groups
    for i, met in enumerate(metric_fns):
        if empty_count > 0:
            mean_metric_empty = empty_total_metrics[i].item() / empty_count
            patient_metrics_np_empty = np.array(
                [pm[i + K].item() for pm in empty_patient_metrics]
            )
            std_metric_empty = np.std(patient_metrics_np_empty) if len(patient_metrics_np_empty) else 0.0
            print(
                f"      {met} (diff, empty): "
                f"{mean_metric_empty:.4f} ± {std_metric_empty:.4f}"
            )
            metrics.append(mean_metric_empty)
        if nonempty_count > 0:
            mean_metric_nonempty = nonempty_total_metrics[i].item() / nonempty_count
            patient_metrics_np_nonempty = np.array(
                [pm[i + K].item() for pm in nonempty_patient_metrics]
            )
            std_metric_nonempty = np.std(patient_metrics_np_nonempty) if len(patient_metrics_np_nonempty) else 0.0
            print(
                f"      {met} (diff, non-empty): "
                f"{mean_metric_nonempty:.4f} ± {std_metric_nonempty:.4f}"
            )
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
    avg_seg_volume,        # [D,H,W] MAIN probabilities
    avg_seg_volume_diff,   # [D,H,W] DIFF probabilities
    target_agg,            # [D,H,W] MAIN GT (0/1)
    target_agg_diff,       # [D,H,W] DIFF GT (0/1)
    metric_fns,
    path,
    patient,
    patient_metrics,
    total_metrics,
    device,
    fold,
    lesion_results_list=None,
):
    prefix = f"patient_{int(patient)}"
    path = os.path.join(path, f"fold_{fold}")
    os.makedirs(path, exist_ok=True)

    # ===== MAIN PROBABILITIES =====
    proba_main = avg_seg_volume.cpu().detach().numpy()       # [D,H,W]
    proba_main = rotate(
        rotate(proba_main, 90, axes=(0, 1), order=0),
        -90,
        axes=(1, 2),
        order=0,
    )

    # ===== DIFF PROBABILITIES =====
    proba_diff = avg_seg_volume_diff.cpu().detach().numpy()  # [D,H,W]
    proba_diff = rotate(
        rotate(proba_diff, 90, axes=(0, 1), order=0),
        -90,
        axes=(1, 2),
        order=0,
    )

    # ----- THRESHOLDS (tune on validation) -----
    THRESH_MAIN = 0.5
    THRESH_DIFF = 0.5   # often a bit lower for change lesions

    seg_volume = (proba_main > THRESH_MAIN).astype(np.uint8)
    seg_volume_diff = (proba_diff > THRESH_DIFF).astype(np.uint8)

    # postprocess ONLY diff if you like
    seg_volume_diff = postprocessing(seg_volume_diff)

    # Save predictions
    nibabel.save(
        nibabel.Nifti1Image(seg_volume, np.eye(4)),
        os.path.join(path, f"{prefix}_seg.nii"),
    )
    nibabel.save(
        nibabel.Nifti1Image(seg_volume_diff, np.eye(4)),
        os.path.join(path, f"{prefix}_seg_diff.nii"),
    )

    # ===== MAIN GT =====
    target_volume = torch.squeeze(target_agg).cpu().detach().numpy().astype(np.uint8)
    target_volume = rotate(
        rotate(target_volume, 90, axes=(0, 1), order=0),
        -90,
        axes=(1, 2),
        order=0,
    )
    nibabel.save(
        nibabel.Nifti1Image(target_volume, np.eye(4)),
        os.path.join(path, f"{prefix}_target.nii.gz"),
    )

    # ===== DIFF GT =====
    target_volume_diff = (
        torch.squeeze(target_agg_diff).cpu().detach().numpy().astype(np.uint8)
    )
    target_volume_diff = rotate(
        rotate(target_volume_diff, 90, axes=(0, 1), order=0),
        -90,
        axes=(1, 2),
        order=0,
    )
    nibabel.save(
        nibabel.Nifti1Image(target_volume_diff, np.eye(4)),
        os.path.join(path, f"{prefix}_target_diff.nii.gz"),
    )

    # ===== METRICS =====
    metrics_main, lesion_counts_main = calculate_metric_percase(
        seg_volume, target_volume
    )
    metrics_diff, lesion_counts_diff = calculate_metric_percase(
        seg_volume_diff, target_volume_diff
    )

    K = len(metric_fns)
    assert len(metrics_main) == K and len(metrics_diff) == K

    # accumulate in patient_metrics and total_metrics
    for i in range(K):
        patient_metrics[i] += float(metrics_main[i])
        total_metrics[i] += float(metrics_main[i])
    for i in range(K):
        patient_metrics[i + K] += float(metrics_diff[i])
        total_metrics[i + K] += float(metrics_diff[i])

    # ===== LESION-LEVEL STATS =====
    if lesion_results_list is not None:
        lesion_results_list.append(
            {
                "patient_id": int(patient),
                # Main
                "TP_main": lesion_counts_main["TP"],
                "FN_main": lesion_counts_main["FN"],
                "FP_main": lesion_counts_main["FP"],
                "total_gt_lesions_main": lesion_counts_main["total_gt"],
                "total_pred_lesions_main": lesion_counts_main["total_pred"],
                "sensitivity_lesion_main": lesion_counts_main["sel"],
                "precision_lesion_main": lesion_counts_main["pl"],
                "f1_lesion_main": lesion_counts_main["F1"],
                # Diff
                "TP_diff": lesion_counts_diff["TP"],
                "FN_diff": lesion_counts_diff["FN"],
                "FP_diff": lesion_counts_diff["FP"],
                "total_gt_lesions_diff": lesion_counts_diff["total_gt"],
                "total_pred_lesions_diff": lesion_counts_diff["total_pred"],
                "sensitivity_lesion_diff": lesion_counts_diff["sel"],
                "precision_lesion_diff": lesion_counts_diff["pl"],
                "f1_lesion_diff": lesion_counts_diff["F1"],
            }
        )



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
    patch_size = (args.patch_size, args.patch_size)

    # Initialize logging directories
    output_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(output_dir, exist_ok=True)

    if args.log_dir is not None:
        log_dir = os.path.join(args.log_dir)
        os.makedirs(log_dir, exist_ok=True)

    # K-Fold Cross-Validation
    for fold in range(args.k_folds):
        #wandb.init(project="test", name=f"segformer_80_{fold}", group="tum", config=args, sync_tensorboard=True)
        print(f"Starting fold {fold + 1}/{args.k_folds}")

        # Load train, val, and test indices for the current fold
        train_set, val_set, test_set = load_split_indices(fold, args.indices_path)
        
        # Define data and data loaders for each set
        tr_data = DatasetSeg(
            args.data_dir,
            train_set,
            transforms=get_transforms_mms_2d("train", patch_size=patch_size),
            phase="train",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )
        val_data = DatasetSeg(
            args.data_dir,
            val_set,
            transforms=get_transforms_mms_2d("val", patch_size=patch_size),
            phase="val",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )
        test_data = DatasetSeg(
            args.data_dir,
            test_set,
            transforms=get_transforms_mms_2d("test", patch_size=patch_size),
            phase="test",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )
        
        tr_dataloader = DataLoader(
            tr_data,
            #batch_size=args.batch_size,
            #shuffle=True,
            #drop_last=True,
            batch_sampler=CustomBatchSampler(tr_data, "train", args.batch_size),
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
        )
        val_dataloader = DataLoader(
        val_data,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
    )
        test_dataloader = DataLoader(
            test_data,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
        )
        
        eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

        
        if args.lr is None:  # only base_lr is specified
            args.lr = args.blr * eff_batch_size / 256

        print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
        print("actual lr: %.2e" % args.lr)


        # # Define model, optimizer, loss function, and scaler
        # model = get_network(args).to(device)
        # model_without_ddp = model
        # param_groups = optim_factory.add_weight_decay(model_without_ddp, args.weight_decay)
        # optimizer = torch.optim.AdamW(param_groups, lr=args.lr,)
        # criterion = CustomDiceFocalLoss(include_background=True, reduction="mean", softmax=True).to(device)
        # loss_scaler = NativeScaler()

        # # Model details
        # num_params = sum(p.numel() for p in model.parameters())
        # print(f"Number of parameters: {num_params}")

        # # Logging setup for the current fold
        # log_writer_train = SummaryWriter(log_dir=f"{log_dir}/fold_{fold}/train_ft")
        # log_writer_val = SummaryWriter(log_dir=f"{log_dir}/fold_{fold}/val_ft")

        # # Train the model for the current fold
        # print(f"Training fold {fold + 1} for {args.epochs} epochs")
        # start_time = time.time()
        # max_dice, min_loss = 0, torch.inf

        # for epoch in range(args.epochs):
        #     train_stats = train_one_epoch(
        #         model,
        #         criterion,
        #         tr_dataloader,
        #         optimizer,
        #         device,
        #         epoch,
        #         loss_scaler,
        #         args.clip_grad,
        #         log_writer=log_writer_train,
        #         args=args,
        #         mix_up_fn=None,
        #     )

            
        #     model.eval()
        #     print("Evaluating on validation set...")
        #     dice, dice_diff = test_patch.var_all_case_mms(model, loader=val_dataloader, num_classes=args.nb_classes, epoch=epoch, patch_size=patch_size, stride_xy=20, stride_z=20, device=device)

        #     print(f"Dice - Val: {dice:.6f}, Dice Diff - Val: {dice_diff:.6f}")
        #     sys.stdout.flush()

        #     # Save best model based on dice and loss
        #     max_dice = select_best_model(
        #         args=args,
        #         epoch=epoch,
        #         loss_scaler=loss_scaler,
        #         max_val=max_dice,
        #         model=model,
        #         optimizer=optimizer,
        #         cur_val=dice_diff,
        #         model_name=f"fold_{fold}_best_dice_model",
        #         output_dir=output_dir,
        #     )
            
        #     log_writer_train.add_scalar("ft/train_loss", train_stats["loss"], epoch)
        #     log_writer_train.add_scalar("ft/val_dice", dice, epoch)
        #     log_writer_train.add_scalar("ft/val_dice_diff", dice_diff, epoch)

        #     if misc.is_main_process():
        #             log_writer_train.flush()
        #             log_stats = {
        #                 **{f"train_{k}": v for k, v in train_stats.items()},
        #                 "epoch": epoch,
        #             }
        #             with open(os.path.join(output_dir, "training_log.txt"), "a") as f:
        #                 f.write(json.dumps(log_stats) + "\n")

        # total_time = time.time() - start_time
        # total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        # print(f"Training time for fold {fold + 1}: {total_time_str}")

        # Evaluate the best model for this fold on the test set
        output_dir = os.path.join(args.output_dir, "checkpoints")
        model = get_network(args)
        checkpoint_path = os.path.join(
            output_dir, f"checkpoint-fold_{fold}_best_dice_model.pth"
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"], strict=False)
        model.to(device)

        fold_metric = evaluate_test(
            data_loader=test_dataloader,
            model=model,
            device=device,
            fold=fold,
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
    main(args)
    wandb.finish()
   
