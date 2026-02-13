import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.blocks import Convolution, UpSample
import pytorch_lightning as pl
from monai.losses import FocalLoss, DiceLoss
import matplotlib.pyplot as plt
import numpy as np
from torchmetrics.classification import MultilabelF1Score

class CrissCrossAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.size()
        
        q = self.query_conv(x)
        k = self.key_conv(x)
        v = self.value_conv(x)

        energy_H = torch.einsum('bchw,bciw->bhwi', q, k)
        energy_W = torch.einsum('bchw,bchj->bhwj', q, k)
        
        attn = F.softmax(torch.cat([energy_H, energy_W], dim=-1), dim=-1)
        
        out_H = torch.einsum('bhwi,bciw->bchw', attn[..., :H], v)
        out_W = torch.einsum('bhwj,bchj->bchw', attn[..., H:], v)
        
        return self.gamma * (out_H + out_W) + x

class UCNetGenerator(nn.Module):
    def __init__(self, in_channels=2, out_channels=20, features=(64, 128, 256, 512, 512, 512, 512, 512)):
        super().__init__()
        self.encoder = nn.ModuleList()
        curr_in = in_channels
        
        for f in features:
            self.encoder.append(Convolution(2, curr_in, f, kernel_size=3, padding=1, act="RELU", norm="BATCH"))
            curr_in = f

        self.ccam = nn.Sequential(
            CrissCrossAttention(features[-1]),
            CrissCrossAttention(features[-1])
        )

        self.decoder_ups = nn.ModuleList()
        self.decoder_convs = nn.ModuleList()
        
        up_features = list(reversed(features))
        for i in range(len(up_features)):
            in_f = up_features[i]
            skip_f = up_features[i] 
            next_f = up_features[i+1] if i < len(up_features) - 1 else 64
            
            self.decoder_ups.append(UpSample(2, in_f, in_f, scale_factor=2, mode="deconv"))
            self.decoder_convs.append(
                Convolution(2, in_f + skip_f, next_f, kernel_size=3, padding=1, act="RELU", norm="BATCH")
            )

        self.final_conv = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
            
        x = self.ccam(x)
        
        for i in range(len(self.decoder_ups)):
            x = self.decoder_ups[i](x)
            x = torch.cat([x, skips[-(i+1)]], dim=1)
            x = self.decoder_convs[i](x)

        return self.final_conv(x)
