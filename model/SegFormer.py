from transformers import SegformerForSemanticSegmentation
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
        backbone = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b1-finetuned-ade-512-512")
        backbone.segformer.encoder.patch_embeddings[0].proj = nn.Conv2d(in_chans, 64, kernel_size=(7, 7), stride=(4, 4), padding=(3, 3))
        backbone.decode_head.classifier = nn.Conv2d(self.hidden_size, self.num_classes, kernel_size=(1, 1), stride=(1, 1))
        self.backbone = backbone
    
    def forward(self, x):
        b, c, h, w = x.size()
        hidden_states = self.backbone(x)
        logits_diff = hidden_states.logits  # Extract features

        upsampled_logits_diff = nn.functional.interpolate(
                logits_diff, size=(h,w), mode="bilinear", align_corners=True
            ).reshape(b, 1, self.num_classes, h, w)

        return upsampled_logits_diff