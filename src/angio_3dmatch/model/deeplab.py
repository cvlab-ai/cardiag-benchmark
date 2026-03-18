import torch
import torch.nn as nn
import torchvision.models.segmentation as segmentation


class DeepLabGenerator(nn.Module):
    def __init__(self, in_channels=3, out_classes=20):
        super().__init__()
        self.model = segmentation.deeplabv3_resnet101(pretrained=True)
        self.model.classifier = segmentation.deeplabv3.DeepLabHead(2048, out_classes)
        self.features = {}
        def get_hook(name):
            def hook(module, input, output):
                self.features[name] = output
            return hook

        self.model.backbone.layer2.register_forward_hook(get_hook("feat_low"))
        self.model.backbone.layer3.register_forward_hook(get_hook("feat_mid"))
        self.model.classifier[0].project.register_forward_hook(get_hook("feat_high"))

    def forward(self, x):
        return self.model(x)["out"], self.features

