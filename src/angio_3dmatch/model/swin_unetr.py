import torch.nn as nn

from monai.networks.nets import SwinUNETR


class ClassicalSwinUNETR(nn.Module):
    def __init__(self, in_channels: int = 3, out_classes: int = 17, img_size=(512, 512)):
        super().__init__()
        self.model = SwinUNETR(
            in_channels=in_channels,
            out_channels=out_classes,
            feature_size=48,
            use_checkpoint=True,
            spatial_dims=2
        )

    def forward(self, x):
        logits = self.model(x)
        return logits, {}
