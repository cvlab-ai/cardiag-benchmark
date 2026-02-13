import torch
import torch.nn as nn
import torchvision.models.segmentation as segmentation


class DeepLabGenerator(nn.Module):
    def __init__(self, in_channels=3, out_classes=20):
        super().__init__()
        self.model = segmentation.deeplabv3_resnet101(pretrained=True)
        self.model.classifier = segmentation.deeplabv3.DeepLabHead(2048, out_classes)
    
    def forward(self, x):
        return self.model(x)["out"]

