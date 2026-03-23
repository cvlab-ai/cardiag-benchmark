import torch.nn as nn
from monai.networks.nets import UNet


class ClassicalUNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_classes: int = 17):
        super().__init__()
        self.model = UNet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=out_classes,
            channels=(64, 128, 256, 512, 512, 512, 512, 512),
            strides=(2, 2, 2, 2, 2, 2, 2, 2),
            num_res_units=2,
            norm="BATCH",
        )

    def forward(self, x):
        return self.model(x), {}
