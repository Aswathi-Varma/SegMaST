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

        self.backbone = DynUNet(
            spatial_dims=3,
            in_channels=args.in_chans,
            out_channels=2,  # Reduce feature map size
            kernel_size=encoderSettings["kernel_size"],
            strides=encoderSettings["strides"],
            upsample_kernel_size=encoderSettings["upsample_kernel_size"],
            filters=(16, 32, 64, 128, 128),  # Reduce deeper layers
        )

        # self.backbone.output_block = nn.Identity()

        # # Adjusting the heads to take half the channels each
        # self.head1 = nn.Conv3d(8, 1, kernel_size=1)
        # self.head2 = nn.Conv3d(8, 1, kernel_size=1)

    def forward(self, x):
        out = self.backbone(x)  # features shape: [B, C, D, H, W]
        # C = features.shape[1]  # Number of channels
        # features1, features2 = features[:, :C//2], features[:, C//2:]  # Split along channel dim
        # out1 = self.head1(features1)
        # out2 = self.head2(features2)
        return out
