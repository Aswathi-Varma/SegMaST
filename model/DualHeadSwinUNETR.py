import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR


class DualHeadSwinUNETR(nn.Module):
    """
    Dual-head SwinUNETR:
      - Shared SwinUNETR backbone
      - Two separate 1x1x1 Conv3d heads for:
          * head1: e.g. whole lesion / tp2 mask
          * head2: e.g. diff / progression mask
    """

    def __init__(self, args):
        """
        Expected `args` attributes:
            args.in_chans      : int, input channels (e.g. 4 for 2 tp x 2 mods)
            args.out_channels  : int, number of output classes (e.g. 2)
            args.img_size      : tuple/list, e.g. (96, 96, 96)
            Optional:
            args.feature_size  : int, SwinUNETR base feature size (default 48)
            args.use_checkpoint: bool, gradient checkpointing (default False)
        """
        super().__init__()

        feature_size = getattr(args, "feature_size", 24)
        use_checkpoint = getattr(args, "use_checkpoint", True)

        # Shared backbone
        self.backbone = SwinUNETR(
            img_size=(args.patch_size, args.patch_size, args.patch_size),
            in_channels=args.in_chans,
            out_channels=args.out_channels,  # logits channels from backbone
            feature_size=feature_size,
            use_checkpoint=use_checkpoint,
        )

        # Two separate output heads (1x1x1 convs)
        # If you want different #classes per head, change these out_channels.
        self.head1 = nn.Conv3d(args.out_channels, args.out_channels, kernel_size=1)
        self.head2 = nn.Conv3d(args.out_channels, args.out_channels, kernel_size=1)

    def forward(self, x):
        """
        x: (B, C, H, W, D)
        Returns:
            out1: (B, out_channels, H, W, D)
            out2: (B, out_channels, H, W, D)
        """
        backbone_feats = self.backbone(x)   # (B, out_channels, H, W, D)
        out1 = self.head1(backbone_feats)
        out2 = self.head2(backbone_feats)
        return out1, out2
