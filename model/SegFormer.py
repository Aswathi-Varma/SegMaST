from transformers import SegformerForSemanticSegmentation
import torch.nn as nn
import torch.nn.functional as F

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
        self.out_chans = num_classes

        # Load SegFormer pre-trained model
        backbone = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
        backbone.segformer.encoder.patch_embeddings[0].proj = nn.Conv2d(in_chans, 32, kernel_size=(7, 7), stride=(4, 4), padding=(3, 3))
        backbone.decode_head.classifier = nn.Conv2d(hidden_size, num_classes, kernel_size=1)

        # # Ensure all parameters require gradients
        # for param in backbone.parameters():
        #     param.requires_grad = True

        # Assign to your class or use it directly
        self.backbone = backbone

    def forward(self, x_in):
        bz, nc, h, w = x_in.shape
        outs = self.backbone(x_in)["logits"]
        # upsampled_outs = nn.functional.interpolate(
        #         outs, size=(h,w), mode="bilinear", align_corners=False
        #     ).reshape(bz, self.out_chans, h, w)


        # Calculate padding for each dimension
        padding_height = (240 - 60) // 2  # Padding needed on height (before and after)
        padding_width = (240 - 60) // 2   # Padding needed on width (before and after)

        # Ensure even padding for both sides
        padding = (padding_width, padding_width, padding_height, padding_height)

        # Pad the tensor
        padded_tensor = F.pad(outs, padding, mode='constant', value=0)

        return padded_tensor