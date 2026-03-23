import torch.nn as nn
from monai.networks.nets import DynUNet


class ClassicalNNUNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_classes: int = 17):
        super().__init__()
        self.model = DynUNet(
            spatial_dims=2,
            in_channels=in_channels,
            out_channels=out_classes,
            kernel_size=[(3, 3), (3, 3), (3, 3), (3, 3), (3, 3), (3, 3), (3, 3), (3, 3)],
            strides=[(1, 1), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2)],
            upsample_kernel_size=[(2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2), (2, 2)],
            filters=[64, 128, 256, 512, 512, 512, 512, 512],
            norm_name="BATCH",
            deep_supervision=False,
            res_block=True,
        )

    def forward(self, x):
        return self.model(x), {}
