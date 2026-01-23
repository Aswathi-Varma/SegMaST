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
from torch import nn
import torch
from timm.optim import optim_factory
import argparse
from torch.utils.tensorboard import SummaryWriter
import wandb
from dataset_mms.DatasetSeg3D import DatasetSeg
from utils.transforms import get_transforms_mms
from torch.utils.data import DataLoader, Sampler
import utils.misc as misc
from utils.misc import NativeScalerWithGradNormCount as NativeScaler
import utils.lr_sched as lr_sched
from utils.vivim_loss import CustomDiceFocalLoss3D
from utils.metrics import LesionF1ScoreCalculator, EvalDiceScore, EvalPPV, EvalVolumeDifference, EvalLFPR, EvalLTPR
from utils.processing import postprocessing
from monai.metrics import DiceMetric
from model.DualHeadDynUNet import DualHeadDynUNet
from model.DualHeadSwinUNETR import DualHeadSwinUNETR
from einops import rearrange
from monai.inferers import sliding_window_inference
from monai.losses import DiceFocalLoss
from utils import test_patch
from monai.networks.nets.swin_unetr import SwinUNETR
from utils.metrics import calculate_metric_percase
import pandas as pd
from model.difference_weighting.longi_unet_difference_weighting import LongiUNetDiffWeighting
from model.difference_weighting.longi_unet import LongiUNet
sys.stdout = open("/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/swin-inf.log", "w")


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
        image_1 = samples['image_1'].to(device)   # (B, H, W, D) or (B, C, H, W, D)
        image_2 = samples['image_2'].to(device)
        pred = samples['pred'].to(device)         # (B, H, W, D)
        pred_diff = samples['pred_diff'].to(device)
        label = samples['label'].to(device)       # (B, H, W, D)
        label_diff = samples['label_diff'].to(device)

        logs = {}
        B = image_1.shape[0]

        for i in range(min(4, B)):
            # --- handle both (B, H, W, D) and (B, C, H, W, D) ---
            vol_1 = image_1[i]
            vol_2 = image_2[i]

            # if there's a channel dim, take the first channel
            if vol_1.ndim == 4:   # (C, H, W, D)
                vol_1 = vol_1[0]  # -> (H, W, D)
            if vol_2.ndim == 4:
                vol_2 = vol_2[0]

            vol_lbl = label[i].cpu().numpy()        # (H, W, D)
            vol_lbl_diff = label_diff[i].cpu().numpy()
            vol_prd = pred[i].cpu().numpy()
            vol_prd_diff = pred_diff[i].cpu().numpy()

            vol_1 = vol_1.cpu().numpy() if isinstance(vol_1, torch.Tensor) else vol_1
            vol_2 = vol_2.cpu().numpy() if isinstance(vol_2, torch.Tensor) else vol_2

            # --- choose slice index z (prefer label_diff, else label, else middle) ---
            if (vol_lbl_diff != 0).sum() > 0:
                z = (vol_lbl_diff != 0).sum(axis=(0, 1)).argmax()
            elif (vol_lbl != 0).sum() > 0:
                z = (vol_lbl != 0).sum(axis=(0, 1)).argmax()
            else:
                z = vol_1.shape[-1] // 2  # middle slice

            img_1_slice = normalize_slice(vol_1[:, :, z])
            img_2_slice = normalize_slice(vol_2[:, :, z])
            lbl_slice = vol_lbl[:, :, z]
            lbl_diff_slice = vol_lbl_diff[:, :, z]
            prd_slice = vol_prd[:, :, z]
            prd_diff_slice = vol_prd_diff[:, :, z]

            logs[f"{step_name}/sample_{i}_epoch_{epoch}"] = [
                wandb.Image(img_1_slice, caption="Image BL"),
                wandb.Image(img_2_slice, caption="Image FU"),
                wandb.Image(lbl_slice, caption="Label (BL/FU)"),
                wandb.Image(prd_slice, caption="Pred (BL/FU)"),
                wandb.Image(lbl_diff_slice, caption="Label diff"),
                wandb.Image(prd_diff_slice, caption="Pred diff"),
            ]

        wandb.log(logs, step=epoch)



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
        "--in_channels_old", default=2, type=int, help="Number of channels in the input"
    )
    parser.add_argument(
        "--in_chans", default=4, type=int, help="Number of channels in the input"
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
        metavar="LR",  # earlier 0
        help="lower lr bound for cyclic schedulers that hit 0",
    )
    parser.add_argument(
        "--epochs", default=1000, type=int, help="Number of epochs to train"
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
        default="/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_dyndynunet/checkpoints/",
        help="path where to save",
    )
    parser.add_argument(
        "--output_dir",
        default="/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/swin",
        help="path where to save",
    )
    parser.add_argument(
        "--log_dir",
        default="/vol/miltank/users/aswa/segms/STLesSeg-MSSEG2/output_dir_mms/swin",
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
        default="/vol/miltank/users/aswa/mms_data/",
        type=str,
        help="path to dataset",
    )
    parser.add_argument("--k_folds", default=5, type=int, help="number of folds for cross-validation")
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
        Custom Batch Sampler to ensure EVERY batch has at least 1 non-zero case.
        Surplus non-zero samples are distributed across batches.
        Only enforces constraint during training; val/test use normal sampling.
        
        Args:
            dataset: Dataset with non_zero_paths and zero_paths attributes
            phase: 'train', 'val', or 'test'
            batch_size: Number of samples per batch (e.g., 4)
        """
        # Convert to list of indices
        self.non_zero_indices = list(range(len(dataset.nonzero_paths)))
        self.zero_indices = list(range(len(dataset.zero_paths)))
        
        # Store the actual paths for reference
        self.non_zero_paths = dataset.nonzero_paths
        self.zero_paths = dataset.zero_paths
        
        self.batch_size = batch_size
        self.phase = phase

        self.batches = []

    def shuffle_batches(self):
        """Create batches ensuring EVERY batch has at least 1 non-zero."""
        
        # TRAINING: Guarantee 1 non-zero per batch, distribute surplus
        if self.phase == "train":
            np.random.shuffle(self.non_zero_indices)
            np.random.shuffle(self.zero_indices)

            # Calculate number of batches based on available samples
            total_samples = len(self.non_zero_indices) + len(self.zero_indices)
            num_batches = total_samples // self.batch_size
            
            # Each batch gets exactly 1 non-zero to start
            num_non_zero = len(self.non_zero_indices)
            
            if num_non_zero < num_batches:
                # Not enough non-zero samples to give each batch 1
                # Only create as many batches as we have non-zero samples
                num_batches = num_non_zero
                print(f"Warning: Only {num_non_zero} non-zero samples for {num_batches} batches")
            
            # Calculate surplus non-zero samples
            surplus_non_zero = num_non_zero - num_batches
            
            self.batches = []
            non_zero_idx = 0
            zero_idx = 0
            
            for batch_num in range(num_batches):
                batch = []
                
                # Step 1: Add exactly 1 non-zero to this batch (guaranteed)
                if non_zero_idx < len(self.non_zero_indices):
                    global_idx = self.non_zero_indices[non_zero_idx]
                    batch.append(global_idx)
                    non_zero_idx += 1
                
                # Step 2: Add surplus non-zero samples (distribute evenly)
                extra_non_zero_for_batch = 0
                if surplus_non_zero > 0 and batch_num < surplus_non_zero:
                    # Distribute surplus to first N batches
                    if non_zero_idx < len(self.non_zero_indices):
                        global_idx = self.non_zero_indices[non_zero_idx]
                        batch.append(global_idx)
                        non_zero_idx += 1
                        extra_non_zero_for_batch = 1
                
                # Step 3: Fill remaining slots with zero samples
                remaining_slots = self.batch_size - len(batch)
                for _ in range(remaining_slots):
                    if zero_idx < len(self.zero_indices):
                        global_idx = len(self.non_zero_paths) + self.zero_indices[zero_idx]
                        batch.append(global_idx)
                        zero_idx += 1
                
                # Shuffle within the batch
                np.random.shuffle(batch)
                
                # Only add if batch is complete
                if len(batch) == self.batch_size:
                    self.batches.append(batch)

            # Shuffle the batches themselves
            np.random.shuffle(self.batches)
            
            print(f"Created {len(self.batches)} batches, each guaranteed to have ≥1 non-zero sample")

        # VALIDATION/TEST: Normal sequential batching
        else:
            all_indices = list(range(len(self.non_zero_paths) + len(self.zero_paths)))
            self.batches = []

            for i in range(0, len(all_indices), self.batch_size):
                batch = all_indices[i:i + self.batch_size]
                if len(batch) == self.batch_size:
                    self.batches.append(batch)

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

# Initialize new model
def get_network_new(args):
    # Initialize model
    model = DualHeadSwinUNETR(args=args)
    # model = LongiUNet(
    #     input_channels=args.in_chans,
    #     num_classes=args.out_channels,
    #     dual_head=True,
    #     backbone_class_name="dynamic_network_architectures.architectures.unet.PlainConvUNet",
    #     n_stages=5,
    #     features_per_stage=[32, 64, 128, 256, 320],
    #     conv_op=nn.Conv3d,
    #     kernel_sizes=[[3,3,3]]*5,
    #     strides=[[1,1,1], [2,2,2], [2,2,2], [2,2,2], [2,2,2]],
    #     n_conv_per_stage=2,
    #     n_conv_per_stage_decoder=2,
    #     conv_bias=True,
    #     norm_op=nn.InstanceNorm3d,
    #     dropout_op=None,
    #     nonlin=nn.LeakyReLU,
    #     deep_supervision=False  # Set True if you want auxiliary outputs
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
        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(
                optimizer, data_iter_step / len(data_loader) + epoch, args
            )

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        targets_diff = targets_diff.to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=True):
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

        #torch.cuda.synchronize()
        
        metric_logger.update(loss=loss_value)
        
        # Log min and max learning rate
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

        # Convert to binary masks for logging
        label = torch.argmax(targets, dim=1)
        pred = torch.argmax(outputs, dim=1)
        label_diff = torch.argmax(targets_diff, dim=1)
        pred_diff = torch.argmax(outputs_diff, dim=1)
        image_1, image_2 = samples[:,0], samples[:,2]
        
        sample_dict = {
            'image_1': image_1,
            'image_2': image_2,
            'label': label,
            'pred': pred,
            'label_diff': label_diff,
            'pred_diff': pred_diff,
        }
        
        # if (data_iter_step + 1) % (4 * accum_iter) == 0:
        #     log_predictions_to_wandb(
        #             samples=sample_dict,
        #             step_name="train_images",
        #             epoch=epoch,
        #             )

        del samples, targets, targets_diff
        sys.stdout.flush()
        #torch.cuda.empty_cache()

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
    dice_metric = DiceMetric(include_background=False, reduction="mean", ignore_empty=False)

    # Loss function
    criterion = DiceFocalLoss(include_background = False, reduction = "mean", softmax = True)

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = "Test:"

    # Switch to evaluation mode
    model.eval()

    # Initialize tensors for accumulated outputs (move to CPU after the loop)
    outGT_diff = torch.FloatTensor().to(device)
    outPRED_diff = torch.FloatTensor().to(device)

    for batch in metric_logger.log_every(data_loader, 10, header):
        images, target_diff = batch
        images = images.to(device, non_blocking=True)
        target_diff = target_diff.to(device, non_blocking=True)
        
        # Compute output 
        with torch.cuda.amp.autocast(enabled=True):
            # output_diff = sliding_window_inference(
            #     images, roi_size=(80,80,80), sw_batch_size=4, predictor=model, overlap=0.5
            # )
            output_diff = model(images)
            loss = criterion(output_diff, target_diff)

        # Compute output to binary mask
        output_diff = torch.argmax(output_diff, dim=1, keepdim=True)
        target_diff = torch.argmax(target_diff, dim=1, keepdim=True)

        # Append results for metrics calculation later
        outPRED_diff = torch.cat((outPRED_diff, output_diff), 0)
        outGT_diff = torch.cat((outGT_diff, target_diff), 0)

        # Update loss logger
        metric_logger.update(loss=loss.item())

        # Log images in wandb
        log_predictions_to_wandb(
            samples={'image_1': images[:, 0], 'image_2': images[:, 1], 'label': target_diff, 'pred': output_diff},
            step_name="val_images",
            epoch=0,
        )

    # Compute metrics on the accumulated predictions and targets
    dice_score_diff = dice_metric(outPRED_diff, outGT_diff)

    # Log metrics
    metric_logger.update(dice_diff=dice_score_diff.mean().item())

    # Synchronize metrics across processes if using distributed training
    metric_logger.synchronize_between_processes()

    del outGT_diff, outPRED_diff

    # Return a dictionary of average metrics
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# Evaluate the model on the test set
@torch.no_grad()
def evaluate_test(data_loader, model, device, fold, args):
    metrics, lesion_results_list = [], []
    metric_logger = misc.MetricLogger(delimiter="  ")
    header = "Test:"

    metric_fns = ["dice", "jc", "hd", "asd", "precision", "se", "sp", "F1"]

    total_metrics = torch.zeros(2 * len(metric_fns)).to(device)
    all_patient_metrics = []  # To store metrics for each patient
    empty_total_metrics = torch.zeros(len(metric_fns)).to(device)
    nonempty_total_metrics = torch.zeros(len(metric_fns)).to(device)
    empty_count = 0
    nonempty_count = 0
    empty_patient_metrics = []
    nonempty_patient_metrics = []
    
    # For CSV storage
    patient_records = []

    # switch to evaluation mode
    model.eval()

    with torch.no_grad():
        n_samples = 0

        for batch in metric_logger.log_every(data_loader, 10, header):
            data, target, target_diff = batch
            target = target.to(device, non_blocking=True)
            target_diff = target_diff.to(device, non_blocking=True)

            B, ch, H, W, D = data.shape
            C = ch // 2 
            img1_batch = data[:, :C, :, :, :]
            img2_batch = data[:, C:, :, :, :]
            output, output_diff, _ , _ = test_patch.test_single_case_mms(
                model, 
                img1_batch[0].cpu(), 
                img2_batch[0].cpu(), 
                stride_xy=32, 
                stride_z=32, 
                patch_size=(args.patch_size, args.patch_size, args.patch_size), 
                num_classes=args.nb_classes
            )

            # Convert output to probability and target to class indices
            output = torch.from_numpy(output).to(device).unsqueeze(0).unsqueeze(0)
            target = torch.argmax(target, dim=1, keepdim=True)
            output_diff = torch.from_numpy(output_diff).to(device).unsqueeze(0).unsqueeze(0)
            target_diff = torch.argmax(target_diff, dim=1, keepdim=True)

            # Remove batch and channel dimensions for 3D volume [D, H, W]
            output_vol_diff = output_diff[0, 0].float()
            target_vol_diff = target_diff[0, 0].float()
            output_vol = output[0, 0].float()
            target_vol = target[0, 0].float()

            n_samples += 1

            # Prepare output directory
            path = os.path.join(args.output_dir, "test")
            os.makedirs(path, exist_ok=True)
            patient_metrics = torch.zeros(2 * len(metric_fns)).to(device)

            # Evaluate 3D volume for the patient
            evaluate_3D(
                output_vol,     # [D, H, W]
                target_vol,     # [D, H, W]
                output_vol_diff,     # [D, H, W]
                target_vol_diff,     # [D, H, W]
                metric_fns,
                path,
                n_samples,
                patient_metrics,
                total_metrics,
                device,
                lesion_results_list
            )

            # Store patient metrics (full vector)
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

            # Store record for CSV (both MAIN and DIFF)
            patient_record = {
                        'patient_id': int(n_samples),
                        'is_empty': is_empty.item() if isinstance(is_empty, torch.Tensor) else bool(is_empty)
                    }
            for i, met in enumerate(metric_fns):
                        patient_record[f'{met}_main'] = patient_metrics[i].item()
                        patient_record[f'{met}_diff'] = patient_metrics[i + len(metric_fns)].item()
            patient_records.append(patient_record)

            # Logging patient metrics
            print("---------------------------------")
            print(f"Patient {int(n_samples)}:")
            for i, met in enumerate(metric_fns):
                        print(f"      {met} (main): {patient_metrics[i].item()}")
                        print(f"      {met} (diff): {patient_metrics[i + len(metric_fns)].item()}")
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
            patient_metrics_np_empty = np.array([pm[i + len(metric_fns)].item() for pm in empty_patient_metrics])
            std_metric_empty = np.std(patient_metrics_np_empty) if len(patient_metrics_np_empty) else 0.0
            print(f"      {met} (diff, empty): {mean_metric_empty:.4f} ± {std_metric_empty:.4f}")
            metrics.append(mean_metric_empty)
        if nonempty_count > 0:
            mean_metric_nonempty = nonempty_total_metrics[i].item() / nonempty_count
            patient_metrics_np_nonempty = np.array([pm[i + len(metric_fns)].item() for pm in nonempty_patient_metrics])
            std_metric_nonempty = np.std(patient_metrics_np_nonempty) if len(patient_metrics_np_nonempty) else 0.0
            print(f"      {met} (diff, non-empty): {mean_metric_nonempty:.4f} ± {std_metric_nonempty:.4f}")
            metrics.append(mean_metric_nonempty)

    return metrics


@torch.no_grad()
def evaluate_3D(
    output_vol,
    target_vol,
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
    Evaluate 3D segmentation results.
    """
    prefix = f"patient_{int(patient)}"
    output_vol = output_vol.int().cpu().detach().numpy()
    target_vol = target_vol.int().cpu().detach().numpy()
    output_vol_diff = output_vol_diff.int().cpu().detach().numpy()
    target_vol_diff = target_vol_diff.int().cpu().detach().numpy()
    
    output_vol_diff = postprocessing(output_vol_diff)
    # ===== SAVE NIFTI FILES =====    
    nibabel.save(
        nibabel.Nifti1Image(output_vol.astype(np.uint8), np.eye(4)),
        os.path.join(path, f"{prefix}_pred.nii.gz"),
    )
    nibabel.save(
        nibabel.Nifti1Image(target_vol.astype(np.uint8), np.eye(4)),
        os.path.join(path, f"{prefix}_gt.nii.gz"),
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
    metrics_main, lesion_counts_main = calculate_metric_percase(
        output_vol, target_vol
    )
    metrics_diff, lesion_counts_diff = calculate_metric_percase(
        output_vol_diff, target_vol_diff
    )

    K = len(metric_fns)
    assert len(metrics_main) == K and len(metrics_diff) == K, \
        f"Metric length mismatch: got {len(metrics_main)} & {len(metrics_diff)} vs expected {K}"

    # accumulate metrics: first half main, second half diff
    for i in range(K):
        patient_metrics[i] += float(metrics_main[i])
        total_metrics[i] += float(metrics_main[i])
    for i in range(K):
        patient_metrics[i + K] += float(metrics_diff[i])
        total_metrics[i + K] += float(metrics_diff[i])

    # ===== STORE LESION RESULTS (for CSV) =====
    if lesion_results_list is not None:
        lesion_results_list.append({
            'patient_id': int(patient),

            # Main lesion stats
            'TP_main': lesion_counts_main['TP'],
            'FN_main': lesion_counts_main['FN'],
            'FP_main': lesion_counts_main['FP'],
            'total_gt_lesions_main': lesion_counts_main['total_gt'],
            'total_pred_lesions_main': lesion_counts_main['total_pred'],
            'sensitivity_lesion_main': lesion_counts_main['sel'],
            'precision_lesion_main': lesion_counts_main['pl'],
            'f1_lesion_main': lesion_counts_main['F1'],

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
    """
    Load train, val, and test indices for fold k from split files.
    """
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
    # Initialize logging directories
    output_dir = os.path.join(args.output_dir, "checkpoints")
    os.makedirs(output_dir, exist_ok=True)
    patch_size = (args.patch_size, args.patch_size, args.patch_size)

    if args.log_dir is not None:
        log_dir = os.path.join(args.log_dir)
        os.makedirs(log_dir, exist_ok=True)

    # K-Fold Cross-Validation
    for fold in range(args.k_folds):
        #wandb.init(project="seg-ms", name=f"dynunet_{fold}", group="tum", config=args, sync_tensorboard=True)
        print(f"Starting fold {fold + 1}/{args.k_folds}")

        # Load train, val, and test indices for the current fold
        train_set, val_set, test_set = load_split_indices(fold, args.indices_path)

        # Dataset creation
        train_data = DatasetSeg(
            args.data_dir,
            train_set,
            transforms=get_transforms_mms("train", patch_size),
            phase="train",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )

        test_data = DatasetSeg(
            args.data_dir,
            test_set,
            transforms=get_transforms_mms("test", patch_size),
            phase="test",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )
        
        val_data = DatasetSeg(
            args.data_dir,
            val_set,
            transforms=get_transforms_mms("val", patch_size),
            phase="val",
            preprocess=args.preprocess,
            view=None,
            fold=fold,
        )

        # DataLoaders
        train_dataloader = DataLoader(
            train_data,
            batch_sampler=CustomBatchSampler(train_data, "train", args.batch_size),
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

        # # Load model and pretrained weights
        # model_ = get_network_new(args).to(device)
        # model_without_ddp = model_
        # num_params = sum(p.numel() for p in model_.parameters()) / 10**6
        # print(f"Model size: {num_params:.2f}M")
        
        # eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

        # if args.lr is None:  # only base_lr is specified
        #         args.lr = args.blr * eff_batch_size / 256

        # print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
        # print("actual lr: %.2e" % args.lr)

        # param_groups = optim_factory.add_weight_decay(model_without_ddp, args.weight_decay)
        # optimizer = torch.optim.AdamW(param_groups, lr=args.lr,)
        # loss_scaler = NativeScaler()

        # criterion = CustomDiceFocalLoss3D(include_background=False, softmax=True, reduction="none", device=device).to(device)

        # loss_scaler = NativeScaler()

        # log_writer_train = SummaryWriter(log_dir=os.path.join(log_dir, "train_ft"))
        # log_writer_val = SummaryWriter(log_dir=os.path.join(log_dir, "val_ft"))

        # print(f"Training for {args.epochs} epochs")
        # start_time = time.time()
        # max_dice, dice, dice_diff = 0.0, 0.0, 0.0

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

            
        #     if epoch % 5 == 0 or epoch == args.epochs - 1:
        #         model_.eval()
        #         dice, dice_diff = test_patch.var_all_case_mms(model_, loader=val_dataloader, num_classes=args.nb_classes, patch_size=patch_size, stride_xy=20, stride_z=20, device=device)

        #         print(f"Dice - Val: {dice:.6f}, Dice Diff - Val: {dice_diff:.6f}")
        #         sys.stdout.flush()

        #     max_dice = select_best_model(
        #         args=args,
        #         epoch=epoch,
        #         loss_scaler=loss_scaler,
        #         max_val=max_dice,
        #         model=model_,
        #         optimizer=optimizer,
        #         cur_val=dice_diff,
        #         model_name=f"fold_{fold}_best_dice_model",
        #         output_dir=output_dir,
        #     )

        #     log_writer_train.add_scalar("ft/train_loss", train_stats["loss"], epoch)
        #     log_writer_train.add_scalar("ft/val_dice", dice, epoch)
        #     log_writer_train.add_scalar("ft/val_dice_diff", dice_diff, epoch)
        #     if misc.is_main_process():
        #         log_writer_train.flush()
        #         log_stats = {
        #             **{f"train_{k}": v for k, v in train_stats.items()},
        #             "epoch": epoch,
        #         }
        #         with open(os.path.join(output_dir, "training_log.txt"), "a") as f:
        #             f.write(json.dumps(log_stats) + "\n")

        # total_time = time.time() - start_time
        # total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        # print(f"Training time for fold {fold + 1}: {total_time_str}")

        # Evaluate the best model for this fold on the test set
        output_dir = os.path.join(args.output_dir, "checkpoints")
        model = get_network_new(args)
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
            args=args,
        )
        total_metrics.append(fold_metric)
        #wandb.finish()
        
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
    # wandb.init(project="test", name="swin", group="msseg2", config=args)
    main(args)
    # wandb.finish()
