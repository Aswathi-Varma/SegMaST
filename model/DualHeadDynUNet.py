import torch
import torch.nn as nn
from monai.networks.nets import DynUNet

class DualHeadDynUNet(nn.Module):
    def __init__(self, args):
        super().__init__()
        
        encoderSettings = {
            "kernel_size": (3, 3, 3, 3, 3),
            "upsample_kernel_size": (2, 2, 2, 2),
            "strides": (1, 2, 2, 2, 2),
        }

        filters = (48, 96, 192, 384, 768)  # Larger than default 32–512


        self.backbone = DynUNet(
            spatial_dims=3,
            in_channels=args.in_channels,
            out_channels=args.out_channels,
            kernel_size=encoderSettings["kernel_size"],
            strides=encoderSettings["strides"],
            upsample_kernel_size=encoderSettings["upsample_kernel_size"],
            filters=filters,
        )

        
        # Define two separate output heads
        self.head1 = nn.Conv3d(args.out_channels, args.out_channels, kernel_size=1)
        self.head2 = nn.Conv3d(args.out_channels, args.out_channels, kernel_size=1)

    def forward(self, x):
        features = self.backbone(x)  # Shared encoder-decoder feature extraction
        out1 = self.head1(features)
        out2 = self.head2(features)
        return out1, out2  # Return both segmentation heads