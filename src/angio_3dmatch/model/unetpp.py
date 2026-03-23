import torch.nn as nn
from monai.networks.nets import BasicUNetPlusPlus


class ClassicalUNetPP(nn.Module):
    def __init__(self, in_channels: int = 3, out_classes: int = 17):
        super().__init__()
        self.model = BasicUNetPlusPlus(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=out_classes,
            features=(96, 192, 384, 768, 768, 384),
            norm=("batch", {"affine": True}),
        )

    def forward(self, x):
        return self.model(x)[0], {}
