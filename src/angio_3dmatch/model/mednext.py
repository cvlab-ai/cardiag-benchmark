import torch.nn as nn
from monai.networks.nets import MedNeXt

class ClassicalMedNeXt(nn.Module):
    def __init__(self, in_channels: int = 3, out_classes: int = 16, img_size=(512, 512)):
        super().__init__()
        self.model = MedNeXt(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=out_classes,
            deep_supervision=False
        )

    def forward(self, x):
        logits = self.model(x)
        return logits, {}

