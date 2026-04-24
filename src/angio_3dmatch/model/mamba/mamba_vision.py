'''
Based on implementation from https://github.com/ziyangwang007/Mamba-UNet/blob/main/code/networks/vision_mamba.py
'''

# coding=utf-8
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import logging
import math

from os.path import join as pjoin

import torch
import torch.nn as nn
import numpy as np

from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from scipy import ndimage
from .mamba_sys import VSSM

logger = logging.getLogger(__name__)

class MambaUnet(nn.Module):
    def __init__(self, num_classes=27, zero_head=False, vis=False):
        super(MambaUnet, self).__init__()
        self.num_classes = num_classes
        self.zero_head = zero_head

        self.mamba_unet =  VSSM(
                                patch_size=4,
                                in_chans=3,
                                num_classes=self.num_classes,
                                depths=[2, 2, 2, 2],
                                drop_rate=0.0,
                                drop_path_rate=0.2,
                                patch_norm=True,
                                use_checkpoint=False)

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1,3,1,1)
        logits = self.mamba_unet(x)
        return logits
    
class VMUNet(nn.Module):
    def __init__(self, num_classes=27, input_channels=3):
        super().__init__()
        self.vmunet = VSSM(
            patch_size=4,
            in_chans=input_channels,
            num_classes=num_classes,
            depths=[2, 2, 9, 2], 
            dims=[96, 192, 384, 768],
            drop_path_rate=0.2,
        )

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1,3,1,1)
        return self.vmunet(x)
