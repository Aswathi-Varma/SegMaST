from transformers import SegformerForSemanticSegmentation, SegformerConfig
import torch.nn as nn
import torch

class SegFormer(nn.Module):
    def __init__(
        self,
        in_chans=3,
        num_classes=2,
        hidden_size: int = 256,
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size
        self.in_chans = in_chans
        self.num_classes = 2

        # Load SegFormer pre-trained model
        config = SegformerConfig(
            num_channels=in_chans,
            num_labels=num_classes,
            depths=[3, 4, 6, 3],           # B2
            hidden_sizes=[64, 128, 320, 512],  # B2 backbone channels
            decoder_hidden_size=256
        )
        # Initialize model with random weights
        backbone = SegformerForSemanticSegmentation(config)

        # backbone = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b1-finetuned-ade-512-512")
        backbone.segformer.encoder.patch_embeddings[0].proj = nn.Conv2d(in_chans, 64, kernel_size=(7, 7), stride=(4, 4), padding=(3, 3))
        backbone.decode_head.classifier = nn.Identity()
        
        # Define two separate segmentation heads
        self.segmentation_head_1 = nn.Conv2d(hidden_size, num_classes, kernel_size=1)
        self.segmentation_head_2 = nn.Conv2d(hidden_size, num_classes, kernel_size=1)

        self.backbone = backbone
        
    def forward(self, x):
        b, c, h, w = x.size()
        hidden_states = self.backbone(x)
        features = hidden_states.logits  # Extract features
        
        logits = self.segmentation_head_1(features)  # First segmentation output
        logits_diff = self.segmentation_head_2(features)  # Second segmentation output

        upsampled_logits = nn.functional.interpolate(
                logits, size=(h,w), mode="bilinear", align_corners=True
            ).reshape(b, self.num_classes, h, w)
        upsampled_logits_diff = nn.functional.interpolate(
                logits_diff, size=(h,w), mode="bilinear", align_corners=True
            ).reshape(b, self.num_classes, h, w)
        
        return upsampled_logits, upsampled_logits_diff