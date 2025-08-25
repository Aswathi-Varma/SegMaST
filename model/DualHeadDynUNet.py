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
            out_channels=2,  
            kernel_size=encoderSettings["kernel_size"],
            strides=encoderSettings["strides"],
            upsample_kernel_size=encoderSettings["upsample_kernel_size"],
            filters=(32, 64, 128, 256, 256),  
        )

    def forward(self, x):
        out = self.backbone(x)  
        return out
