import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp

# --- Importy architektur ---
from monai.networks.nets import UNet, SwinUNETR, SegResNet, AttentionUnet, MedNeXt, DynUNet
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.losses import DiceLoss, SoftclDiceLoss, FocalLoss, MaskedDiceLoss
from torchmetrics.classification import MulticlassF1Score
from torchmetrics.wrappers import BootStrapper
from dataclasses import dataclass
from typing import Literal
from torchmetrics.functional.classification import multiclass_stat_scores

from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from torchvision.models.segmentation.deeplabv3 import DeepLabHead
from torchvision.models.segmentation.fcn import FCNHead
from transformers import SegformerForSemanticSegmentation, SegformerConfig

from angio_3dmatch.model.mamba.mamba_vision import MambaUnet, VMUNet
from angio_3dmatch.model.mamba.damamba import DAMamba_UNet
from angio_3dmatch.model.mamba.mamba_swin import SwinUMamba

ANATOMY_GROUPS = {
    "RCA": [1, 2, 3, 4, 5, 6, 7, 8],
    "Left_Main": [9],
    "LAD": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
    "LCX": [21, 22, 23, 24, 25],
    "Left_Distals": [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
}


@dataclass
class GeoCoroConfig:
    # --- Backbone ---
    model_name: Literal[
        "unet", 
        "attention_unet", 
        "segresnet", 
        "deeplab", 
        "swinunetr", 
        "segformer", 
        "mednext",
        "deeplabv3plus",
        "convnext_deeplab",
        "convnextv2_deeplab",
        "pspnet",
        "fpn",
        "upernet",
        "convnext_upernet",
        "convnext_fpn",
        "xrayvision_unet",
        "radimagenet_deeplab",
        "nnunet",
        "mask2former",
        "replknet_deeplab",
        "segnext",
        "convnextv2_hamburger",
        "replknet_hamburger"
    ] = "unet"
    
    # --- Input Priors ---
    in_use_dsa: bool = False
    in_use_bg: bool = False
    in_use_vesselness: bool = False    
    in_use_side: bool = False            
    in_use_coords: bool = False          

    # --- Architectural / Hierarchical Priors ---
    prior_hierarchical_bgs: bool = True  
    
    # --- Shape & Topology Priors ---
    prior_topo_cldice: bool = True       
    prior_shape_boundary: bool = True    
    
    # --- Spatial / Graph Priors ---
    prior_spatial_adj: bool = True       

    # --- Regularization ---
    use_ema: bool = True
    use_mixup: bool = False
    use_small_loss_trick: bool = False
    use_uncertainty_masks: bool = False
    use_smooth_masking: bool = False
    
    # --- Output ---
    use_uncertainty_head: bool = False


class BalancedGroupSoftmaxLoss(nn.Module):
    def __init__(self, group_splits, bg_weight=0.01, ignore_index=-100):
        super().__init__()
        self.group_splits = group_splits
        self.bg_weight = bg_weight 
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        loss = 0.0
        valid_groups = 0

        for group in self.group_splits:
            group_tensor = torch.tensor(group, device=logits.device)
            mask = torch.isin(targets, group_tensor)
            
            if not mask.any():
                continue
                
            group_logits = logits[:, group, :, :]
            group_targets = torch.full_like(targets, self.ignore_index)
            
            weights = torch.ones(len(group), device=logits.device)
            weights[0] = self.bg_weight 
            
            for new_idx, orig_idx in enumerate(group):
                group_targets[targets == orig_idx] = new_idx
            
            group_loss = F.cross_entropy(group_logits, group_targets, weight=weights, ignore_index=self.ignore_index)
            loss += group_loss
            valid_groups += 1

        return loss / max(valid_groups, 1)


def get_coronary_adjacency_matrix(num_classes=27):
    adj = torch.ones((num_classes, num_classes))
    def allow_neighbors(i, j):
        adj[i, j] = 0.0
        adj[j, i] = 0.0
    adj.fill_diagonal_(0.0) 
    for i in range(num_classes):
        adj[i, 0] = 0.0
        adj[0, i] = 0.0
        adj[i, 26] = 0.0
        adj[26, i] = 0.0
    allow_neighbors(1, 2); allow_neighbors(2, 3); allow_neighbors(3, 4); allow_neighbors(4, 5)
    allow_neighbors(5, 6); allow_neighbors(6, 7); allow_neighbors(7, 8)
    allow_neighbors(9, 10) 
    allow_neighbors(9, 21) 
    allow_neighbors(10, 11); allow_neighbors(11, 12); allow_neighbors(12, 13); allow_neighbors(13, 14)
    allow_neighbors(14, 15); allow_neighbors(10, 16); allow_neighbors(11, 17) 
    allow_neighbors(21, 22); allow_neighbors(22, 23); allow_neighbors(23, 24); allow_neighbors(24, 25)
    return adj

def _build_smoothing_matrix(self):
        matrix = torch.eye(self.num_classes)
        connections = [
          (1, 2),
          (2, 3),
          (3, 5),
          (3, 4),
          (4, 5),
          (5, 6),
          (5, 7),
          (5, 8),
          (9, 17),
          (17, 18),
          (17, 21),
          (9, 18),
          (10, 18),
          (21, 22),
          (21, 23),
          (21, 24),
          (9, 10),
          (10, 13),
          (10, 11),
          (10, 14),
          (11, 14),
          (11, 15),
          (11, 16),
          (12, 16)
        ]
        
        # Apply the smoothing factor to physical neighbors
        for node_a, node_b in connections:
            if node_a < self.num_classes and node_b < self.num_classes:
                # Undirected graph: smoothing goes both ways
                matrix[node_a, node_b] = self.neighbor_smoothing
                matrix[node_b, node_a] = self.neighbor_smoothing
                
        # Normalize the rows so probabilities sum to 1.0
        row_sums = matrix.sum(dim=1, keepdim=True)
        matrix = matrix / row_sums
        
        return matrix


class SoftAdjacencyLoss(nn.Module):
    def __init__(self, adj_matrix):
        super().__init__()
        self.register_buffer("adj", adj_matrix)

    def forward(self, probs):
        neighbors = F.max_pool2d(probs, kernel_size=3, stride=1, padding=1)
        b, c, h, w = probs.shape
        p = probs.view(b, c, -1)
        n = neighbors.view(b, c, -1)
        co_occurrence = torch.bmm(p, n.transpose(1, 2))
        loss = (co_occurrence * self.adj.unsqueeze(0)).sum() 
        return (loss / (b * h * w)) * 10.0


class BoundaryLoss(nn.Module):
    def forward(self, probs, targets):
        pred_boundary = F.max_pool2d(probs, 3, stride=1, padding=1) - -F.max_pool2d(-probs, 3, stride=1, padding=1)
        target_boundary = F.max_pool2d(targets, 3, stride=1, padding=1) - -F.max_pool2d(-targets, 3, stride=1, padding=1)
        return F.mse_loss(pred_boundary, target_boundary)


class AnatomyAwareSoftCELoss(nn.Module):
    def __init__(self, num_classes=27, neighbor_smoothing=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.neighbor_smoothing = neighbor_smoothing
        self.register_buffer("smooth_matrix", _build_smoothing_matrix(self))

    def forward(self, logits, targets_idx, reduction='mean'):
        soft_targets = self.smooth_matrix[targets_idx]
        soft_targets = soft_targets.permute(0, 3, 1, 2)
        return F.cross_entropy(logits, soft_targets, reduction=reduction)


class GeoCoroModule(pl.LightningModule):
    def __init__(self, lr_g=1e-4, cfg=GeoCoroConfig()):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = 27 
        self.cfg = cfg
        
        self.in_channels = self._calculate_in_channels()
        
        self.generator = self._build_model()
        self.ema_generator = self._build_model()
        self.ema_generator.load_state_dict(self.generator.state_dict())
        for param in self.ema_generator.parameters():
            param.requires_grad = False
            
        self.register_buffer("ema_step", torch.tensor(0, dtype=torch.long))
        self.ema_decay = 0.999

        self.dice_loss = DiceLoss(softmax=True, batch=True, include_background=False)
        self.dice_masked_loss = MaskedDiceLoss(softmax=True, batch=True, include_background=False)
        self.focal_loss = FocalLoss(include_background=False, use_softmax=True)
        if self.cfg.use_smooth_masking:
            self.anatomy_ce = AnatomyAwareSoftCELoss()
        if self.cfg.prior_hierarchical_bgs:
            self.groups = [
                [0, 1, 2, 3, 4, 5, 6, 7, 8], 
                [0, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
            ]
            self.bgs_loss = BalancedGroupSoftmaxLoss(self.groups)
            
        if self.cfg.prior_topo_cldice:
            self.cldice_loss = SoftclDiceLoss(iter_=6)
            
        if self.cfg.prior_shape_boundary:
            self.boundary_loss = BoundaryLoss()
            
        if self.cfg.prior_spatial_adj:
            self.adj_loss = SoftAdjacencyLoss(get_coronary_adjacency_matrix(self.num_classes))

        self.val_f1 = MulticlassF1Score(num_classes=self.num_classes, average='weighted', ignore_index=0)
        self.val_f1_perclass = MulticlassF1Score(num_classes=self.num_classes, average=None)
        self.test_f1 = MulticlassF1Score(num_classes=self.num_classes, average='weighted', ignore_index=0)
        self.test_f1_perclass = MulticlassF1Score(num_classes=self.num_classes, average=None)
        self.raw_test_stats = []

    def _calculate_in_channels(self):
        c = 1
        if self.cfg.in_use_dsa: c += 1
        if self.cfg.in_use_bg: c += 1
        if self.cfg.in_use_vesselness: c += 1
        if self.cfg.in_use_side: c += 1
        if self.cfg.in_use_coords: c += 2
        return c

    def _build_model(self):
        out_ch = self.num_classes + 1 if self.cfg.use_uncertainty_head else self.num_classes
        
        if self.cfg.model_name == "unet":
            return UNet(
                spatial_dims=2, in_channels=self.in_channels, out_channels=out_ch,
                channels=(64, 128, 256, 512, 1024), strides=(2, 2, 2, 2), num_res_units=2
            )
        elif self.cfg.model_name == "attention_unet":
            return AttentionUnet(
                spatial_dims=2, in_channels=self.in_channels, out_channels=out_ch,
                channels=(64, 128, 256, 512, 1024), strides=(2, 2, 2, 2)
            )
        elif self.cfg.model_name == "segresnet":
            return SegResNet(
                spatial_dims=2, in_channels=self.in_channels, out_channels=out_ch
            )
        elif self.cfg.model_name == "deeplab":
            weights = DeepLabV3_ResNet50_Weights.DEFAULT
            model = deeplabv3_resnet50(weights=weights)
            
            if self.in_channels != 3:
                old_conv = model.backbone.conv1
                model.backbone.conv1 = nn.Conv2d(
                    self.in_channels, old_conv.out_channels, 
                    kernel_size=old_conv.kernel_size, stride=old_conv.stride, 
                    padding=old_conv.padding, bias=False
                )
            
            model.classifier = DeepLabHead(2048, out_ch)
            if hasattr(model, 'aux_classifier') and model.aux_classifier is not None:
                model.aux_classifier = FCNHead(1024, out_ch)
                
            return model
        elif self.cfg.model_name == "swinunetr":
            return SwinUNETR(
                in_channels=self.in_channels, out_channels=out_ch,
                feature_size=24, spatial_dims=2
            )
        elif self.cfg.model_name == "segformer":
            config = SegformerConfig(num_channels=self.in_channels, num_labels=out_ch)
            return SegformerForSemanticSegmentation(config)
        elif self.cfg.model_name == "mednext":
            return MedNeXt(
                spatial_dims=2, 
                in_channels=self.in_channels,
                out_channels=out_ch,
            )
        elif self.cfg.model_name == "deeplabv3plus":
            return smp.DeepLabV3Plus(
                encoder_name="resnet50",
                encoder_weights="imagenet",
                in_channels=self.in_channels,
                classes=out_ch,
            )
        elif self.cfg.model_name == "convnext_deeplab":
            return smp.DeepLabV3Plus(
                encoder_name="tu-convnext_base", 
                encoder_weights="imagenet",
                in_channels=self.in_channels,
                classes=out_ch,
            )
        elif self.cfg.model_name == "convnextv2_deeplab":
            return smp.DeepLabV3Plus(
                encoder_name="tu-convnextv2_base", 
                encoder_weights="imagenet",
                in_channels=self.in_channels,
                classes=out_ch,
            )
        elif self.cfg.model_name == "pspnet":
            return smp.PSPNet(
                encoder_name="resnet50",
                encoder_weights="imagenet",
                in_channels=self.in_channels,
                classes=out_ch,
            )
        elif self.cfg.model_name == "fpn":
            return smp.FPN(
                encoder_name="resnet50",
                encoder_weights="imagenet",
                in_channels=self.in_channels,
                classes=out_ch,
            )
        elif self.cfg.model_name == "upernet":
            from transformers import UperNetForSemanticSegmentation, UperNetConfig
            config = UperNetConfig(
                backbone="resnet50",
                backbone_kwargs={
                    "out_indices": (0, 1, 2, 3),
                    "num_channels": self.in_channels
                },
                num_labels=out_ch,
                num_channels=self.in_channels
            )
            return UperNetForSemanticSegmentation(config)
        elif self.cfg.model_name == "convnext_upernet":
            from transformers import UperNetForSemanticSegmentation, UperNetConfig
            config = UperNetConfig(
                backbone="convnext_base",
                backbone_kwargs={
                    "out_indices": (0, 1, 2, 3),
                    "num_channels": self.in_channels
                },
                num_labels=out_ch,
                num_channels=self.in_channels
            )
            return UperNetForSemanticSegmentation(config)
        elif self.cfg.model_name == "convnext_fpn":
            from transformers import UperNetForSemanticSegmentation, UperNetConfig
            return smp.FPN(
                encoder_name="tu-convnext_base",
                encoder_weights="imagenet",
                in_channels=self.in_channels,
                classes=out_ch,
            )
        elif self.cfg.model_name == "xrayvision_unet":
            import torchxrayvision as xrv
            model = smp.Unet(
                encoder_name="densenet121",
                encoder_weights=None,
                in_channels=self.in_channels,
                classes=out_ch,
            )
            xrv_model = xrv.models.DenseNet(weights="densenet121-res224-all")
            xrv_state_dict = xrv_model.features.state_dict()
            model.encoder.load_state_dict({f"features.{k}": v for k, v in xrv_state_dict.items()})
            return model
        elif self.cfg.model_name == "radimagenet_deeplab":
            model = smp.DeepLabV3Plus(
                encoder_name="resnet50",
                encoder_weights=None,
                in_channels=self.in_channels,
                classes=out_ch,
            )
            weights_path = "./RadResNet50.pt"
            rad_weights = torch.load(weights_path, map_location="cpu")
            mapped_weights = {}
            for k, v in rad_weights.items():
                k = k.replace('module.', '')
                k = k.replace('backbone.0', 'conv1')
                k = k.replace('backbone.1', 'bn1')
                k = k.replace('backbone.4', 'layer1')
                k = k.replace('backbone.5', 'layer2')
                k = k.replace('backbone.6', 'layer3')
                k = k.replace('backbone.7', 'layer4')
                if k.startswith(('conv1', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4')):
                    mapped_weights[k] = v

            if 'conv1.weight' in mapped_weights:
                ckpt_conv1 = mapped_weights['conv1.weight']
                if ckpt_conv1.shape[1] != self.in_channels:
                    if self.in_channels == 1:
                        mapped_weights['conv1.weight'] = ckpt_conv1.sum(dim=1, keepdim=True)
                    else:
                        new_conv1 = torch.zeros((ckpt_conv1.shape[0], self.in_channels, 7, 7), dtype=ckpt_conv1.dtype)
                        min_c = min(ckpt_conv1.shape[1], self.in_channels)
                        new_conv1[:, :min_c, :, :] = ckpt_conv1[:, :min_c, :, :]
                        if self.in_channels > 3:
                            new_conv1[:, 3:, :, :] = ckpt_conv1.mean(dim=1, keepdim=True).repeat(1, self.in_channels - 3, 1, 1)
                        mapped_weights['conv1.weight'] = new_conv1

            model.encoder.load_state_dict(mapped_weights)
            return model
        elif self.cfg.model_name == "nnunet":
            strides = [[1, 1], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]]
            kernels = [[3, 3], [3, 3], [3, 3], [3, 3], [3, 3], [3, 3]]
            upsample_kernels = strides[1:]
            return DynUNet(
                spatial_dims=2,
                in_channels=self.in_channels,
                out_channels=out_ch,
                kernel_size=kernels,
                strides=strides,
                upsample_kernel_size=upsample_kernels,
                filters=[64, 128, 256, 512, 1024, 1024],
                norm_name=("INSTANCE", {"affine": True}),
                act_name=("leakyrelu", {"inplace": True, "negative_slope": 0.01}),
                deep_supervision=False,
                deep_supr_num=1,
                res_block=False
            )
        
        elif self.cfg.model_name == "mask2former":
            from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerConfig
            
            class Mask2FormerWrapper(nn.Module):
                def __init__(self, in_channels, out_classes):
                    super().__init__()
                    # We use the Swin-base config
                    self.config = Mask2FormerConfig(
                        backbone_config={
                            "model_type": "swin", 
                            "embed_dim": 96, 
                            "depths": [2, 2, 6, 2], 
                            "num_heads": [3, 6, 12, 24],
                            "out_indices": [1, 2, 3],
                        },
                        num_queries=100,
                        num_labels=out_classes,
                    )
                    self.model = Mask2FormerForUniversalSegmentation(self.config)
                    
                    if in_channels != 3:
                        # Patching Swin Embeddings
                        old_conv = self.model.model.pixel_level_module.encoder.embeddings.patch_embeddings.projection
                        self.model.model.pixel_level_module.encoder.embeddings.patch_embeddings.projection = nn.Conv2d(
                            in_channels, old_conv.out_channels, 
                            kernel_size=old_conv.kernel_size, stride=old_conv.stride, 
                            padding=old_conv.padding, bias=True
                        )
                        
                def forward(self, x):
                    if hasattr(x, "as_tensor"):
                        x = x.as_tensor()
                    else:
                        x = x.contiguous()

                    outputs = self.model(x)
                    class_queries = outputs.class_queries_logits[:, :, :-1] # [B, Q, C]
                    masks_queries = outputs.masks_queries_logits           # [B, Q, H, W]
                    class_probs = F.softmax(class_queries, dim=-1)
                    
                    semantic_logits = torch.einsum("bqc,bqhw->bchw", class_probs, masks_queries)
                    if semantic_logits.shape[-2:] != x.shape[-2:]:
                        semantic_logits = F.interpolate(
                            semantic_logits, size=x.shape[-2:], mode="bilinear", align_corners=False
                        )
                        
                    return semantic_logits
            return Mask2FormerWrapper(self.in_channels, out_ch)

        elif self.cfg.model_name == "replknet_deeplab":
            from .unireplknet import unireplknet_b, LayerNorm

            class RepLKNetDeepLab(nn.Module):
                def __init__(self, in_channels, out_classes):
                    super().__init__()
                    self.encoder = unireplknet_b(
                        in_chans=in_channels,
                        num_classes=1000, 
                        init_cfg=None 
                    )
                    
                    self.encoder.output_mode = 'features'
                    dims = (128, 256, 512, 1024)
                    for i_layer in range(4):
                        layer = LayerNorm(dims[i_layer], eps=1e-6, data_format="channels_first")
                        self.encoder.add_module(f'norm{i_layer}', layer)
                    
                    self.classifier = DeepLabHead(1024, out_classes)
                    
                def forward(self, x):
                    input_shape = x.shape[-2:]
                    features = self.encoder(x)
                    x = self.classifier(features[-1])
                    return F.interpolate(x, size=input_shape, mode='bilinear', align_corners=False)
                    
            return RepLKNetDeepLab(self.in_channels, out_ch)

        elif self.cfg.model_name == "segnext":
            from mmseg.models import build_segmentor
            from mmengine.config import Config
            cfg = Config.fromfile('configs/segnext.py')
            cfg.model.decode_head.num_classes = out_ch
            model = build_segmentor(cfg.model)
            
            if self.in_channels != 3:
                target_block = model.backbone.patch_embed1
                proj_module = target_block.proj
                
                if isinstance(proj_module, nn.Sequential):
                    old_conv = proj_module[0]
                else:
                    old_conv = proj_module

                new_conv = nn.Conv2d(
                    in_channels=self.in_channels,
                    out_channels=old_conv.out_channels,
                    kernel_size=old_conv.kernel_size,
                    stride=old_conv.stride,
                    padding=old_conv.padding,
                    bias=(old_conv.bias is not None)
                )

                if isinstance(proj_module, nn.Sequential):
                    proj_module[0] = new_conv
                else:
                    target_block.proj = new_conv
            
            return model
        elif self.cfg.model_name == "convnextv2_hamburger":
            from mmseg.models import build_segmentor
            # Build a custom dict for mmseg
            model_cfg = dict(
                type='EncoderDecoder',
                backbone=dict(
                    type='mmpretrain.ConvNeXt',
                    arch='base',
                    out_indices=[0, 1, 2, 3],
                    drop_path_rate=0.4,
                    layer_scale_init_value=0.,
                    use_grn=True, 
                    gap_before_final_norm=False
                ),
                decode_head=dict(
                    type='LightHamHead',
                    in_channels=[256, 512, 1024],
                    in_index=[1, 2, 3],
                    channels=512,
                    ham_channels=512,
                    dropout_ratio=0.1,
                    num_classes=out_ch,
                    align_corners=False,
                    ham_kwargs=dict(MD_S=1, MD_R=16, train_steps=6, eval_steps=7, inv_t=100, rand_init=True)
                ),
                train_cfg=dict(),
                test_cfg=dict(mode='whole')
            )
            model = build_segmentor(model_cfg)
            
            if self.in_channels != 3:
                model.backbone.downsample_layers[0][0] = nn.Conv2d(self.in_channels, 128, kernel_size=4, stride=4)
            return model
        
        elif self.cfg.model_name == "replknet_hamburger":
            from .unireplknet import unireplknet_b, LayerNorm
            from mmseg.registry import MODELS

            class RepLKNetHamburger(nn.Module):
                def __init__(self, in_channels, out_classes):
                    super().__init__()
                    self.encoder = unireplknet_b(
                        in_chans=in_channels,
                        num_classes=1000, 
                        init_cfg=None 
                    )
                    self.encoder.output_mode = 'features'
                    dims = (128, 256, 512, 1024)
                    for i_layer in range(4):
                        layer = LayerNorm(dims[i_layer], eps=1e-6, data_format="channels_first")
                        self.encoder.add_module(f'norm{i_layer}', layer)
                    head_cfg = dict(
                        type='LightHamHead',
                        in_channels=[256, 512, 1024], # UniRepLKNet-B last 3 stages
                        in_index=[1, 2, 3],
                        channels=512,
                        ham_channels=512,
                        dropout_ratio=0.1,
                        num_classes=out_classes,
                        align_corners=False,
                        ham_kwargs=dict(MD_S=1, MD_R=16, train_steps=6, eval_steps=7, inv_t=100, rand_init=True)
                    )
                    self.decoder = MODELS.build(head_cfg)
                    
                def forward(self, x):
                    input_shape = x.shape[-2:]
                    features = self.encoder(x)
                    x = self.decoder(features)
                    return F.interpolate(x, size=input_shape, mode='bilinear', align_corners=False)
                    
            return RepLKNetHamburger(self.in_channels, out_ch)
        elif self.cfg.model_name == "mambaunet":
            return MambaUnet(num_classes=out_ch)
        elif self.cfg.model_name == "vmunet":
            return VMUNet(num_classes=out_ch)
        elif self.cfg.model_name == "swinumamba":
            return SwinUMamba(num_classes=out_ch)
        elif self.cfg.model_name == "damamba":
            return DAMamba_UNet(num_classes=out_ch)
        elif self.cfg.model_name == "segformer_big":
            size = "nvidia/mit-b4" 
            config = SegformerConfig.from_pretrained(
                size, 
                num_channels=self.in_channels, 
                num_labels=out_ch
            )
            return SegformerForSemanticSegmentation(config)
        else:
            raise ValueError(f"Unknown model: {self.cfg.model_name}")

    def _append_coords(self, x):
        B, _, H, W = x.shape
        y_coords = torch.linspace(-1, 1, steps=H, device=x.device, dtype=x.dtype)
        x_coords = torch.linspace(-1, 1, steps=W, device=x.device, dtype=x.dtype)
        y_grid = y_coords.view(1, 1, H, 1).expand(B, 1, H, W)
        x_grid = x_coords.view(1, 1, 1, W).expand(B, 1, H, W)
        return torch.cat([x, x_grid, y_grid], dim=1)

    def _prepare_input(self, batch):
        components = []
        
        components.append(batch["image"])

        if self.cfg.in_use_dsa and "dsa" in batch:
            components.append(batch["dsa"])
            
        if self.cfg.in_use_bg and "bg" in batch:
            components.append(batch["bg"])
            
        if self.cfg.in_use_vesselness and "image_vesselness" in batch:
            components.append(batch["image_vesselness"])
            
        if self.cfg.in_use_side and "side" in batch:
            B, _, H, W = batch["image"].shape
            side_map = batch["side"].view(B, 1, 1, 1).expand(B, 1, H, W).float()
            components.append(side_map)
            
        x = torch.cat(components, dim=1)
        
        if self.cfg.in_use_coords:
            x = self._append_coords(x)
            
        return x, batch["label"]

    def _update_ema(self):
        self.ema_step += 1
        decay = min(self.ema_decay, 1.0 - 1.0 / self.ema_step.item())
        with torch.no_grad():
            for ema_v, model_v in zip(self.ema_generator.parameters(), self.generator.parameters()):
                ema_v.lerp_(model_v, weight=1.0 - decay)
            for ema_b, model_b in zip(self.ema_generator.buffers(), self.generator.buffers()):
                if ema_b is self.ema_step: continue
                if ema_b.is_floating_point():
                    ema_b.lerp_(model_b, weight=1.0 - decay)
                else:
                    ema_b.copy_(model_b)

    def forward(self, x, use_ema=False):
        model = self.ema_generator if use_ema and self.cfg.use_ema else self.generator
        out = model(x)
        
        if hasattr(out, "logits"):
            logits = out.logits
        elif isinstance(out, dict):
            logits = out['out']
        elif isinstance(out, (list, tuple)):
            logits = out[0]
        else:
            logits = out
            
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(
                logits, 
                size=x.shape[-2:], 
                mode="bilinear", 
                align_corners=False
            )
            
        return logits

    def training_step(self, batch, batch_idx):
        x, y = self._prepare_input(batch)
        y_indices = torch.argmax(y, dim=1)
        
        if self.cfg.use_mixup and torch.rand(1).item() > 0.5:
            B, C, H, W = x.shape
            lam = np.random.beta(0.5, 0.5)
            cut_w, cut_h = int(W * np.sqrt(1. - lam)), int(H * np.sqrt(1. - lam))
            cx, cy = np.random.randint(W), np.random.randint(H)
            bbx1, bby1 = np.clip(cx - cut_w // 2, 0, W), np.clip(cy - cut_h // 2, 0, H)
            bbx2, bby2 = np.clip(cx + cut_w // 2, 0, W), np.clip(cy + cut_h // 2, 0, H)
            
            rand_idx = torch.randperm(B).to(x.device)
            x[:, :, bby1:bby2, bbx1:bbx2] = x[rand_idx, :, bby1:bby2, bbx1:bbx2]
            y[:, :, bby1:bby2, bbx1:bbx2] = y[rand_idx, :, bby1:bby2, bbx1:bbx2]
            y_indices = torch.argmax(y, dim=1)

        logits = self.forward(x, use_ema=False)
        if self.cfg.use_uncertainty_head:
            logits_unc = logits[:, self.num_classes:, :, :]
            logits = logits[:, :self.num_classes, :, :]

        probs = F.softmax(logits, dim=1) 
        
        if self.cfg.use_smooth_masking:
            loss_ce = self.anatomy_ce(logits, y_indices)
        else:
            loss_ce = F.cross_entropy(logits, y_indices)
        
        if self.cfg.use_uncertainty_masks:
            loss_dice = self.dice_masked_loss(logits, y, batch["uncertainty"])
        else:
            loss_dice = self.dice_loss(logits, y)

        log_metrics = {"train/ce": loss_ce, "train/dice": loss_dice}

        if self.cfg.use_small_loss_trick and self.current_epoch < 20:
            loss_ce_flat = loss_ce.view(-1)
            keep_ratio = 0.7 
            num_keep = int(keep_ratio * loss_ce_flat.shape[0])
            small_losses, _ = torch.topk(loss_ce_flat, num_keep, largest=False)
            loss_ce = small_losses.mean()
    
        loss_g = loss_dice
        
        if self.cfg.prior_hierarchical_bgs:
            loss_bgs = self.bgs_loss(logits, y_indices)
            loss_g += loss_bgs
            log_metrics["train/bgs"] = loss_bgs
        else:
            loss_g += loss_ce

        if self.cfg.prior_topo_cldice:
            if self.current_epoch > 10:
                fg_probs = torch.sum(probs[:, 1:], dim=1, keepdim=True)
                fg_y = torch.sum(y[:, 1:], dim=1, keepdim=True)
                loss_cldice = self.cldice_loss(fg_probs, fg_y)
                loss_g += 0.5 * loss_cldice
                log_metrics["train/cldice"] = loss_cldice
                    
        if self.cfg.prior_shape_boundary:
            loss_boundary = self.boundary_loss(probs, y)
            loss_g += 1.0 * loss_boundary
            log_metrics["train/boundary"] = loss_boundary

        if self.cfg.prior_spatial_adj:
            loss_adj = self.adj_loss(probs)
            loss_g += 0.1 * loss_adj
            log_metrics["train/adjacency"] = loss_adj

        if self.cfg.use_uncertainty_head:
            gt_unc = batch["uncertainty"].float()
            loss_unc = F.binary_cross_entropy_with_logits(logits_unc, gt_unc)
            loss_g += 0.5 * loss_unc
            log_metrics["train/unc_bce"] = loss_unc

        self.log_dict(log_metrics, on_step=False, on_epoch=True)
        return loss_g

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.cfg.use_ema:
            self._update_ema()

    def validation_step(self, batch, batch_idx):
        self.ema_generator.eval()
        x, y = self._prepare_input(batch)
        y_indices = torch.argmax(y, dim=1)
        
        logits = self.forward(x, use_ema=True)
        if self.cfg.use_uncertainty_head:
            logits = logits[:, :self.num_classes, :, :]


        preds = F.softmax(logits, dim=1)
        pred_indices = torch.argmax(preds, dim=1)
        
        self.val_f1.update(pred_indices, y_indices)
        self.val_f1_perclass.update(pred_indices, y_indices)
        self.log("val/f1", self.val_f1, on_epoch=True)
        
        val_dice = self.dice_loss(logits, y)
        self.log("val/dice", val_dice, on_epoch=True, prog_bar=True)
        
        if batch_idx == 0:
            orig_img = batch.get("image", x)[:, 0:1]
            if self.current_epoch % 5 == 0:
                def get_side(ix):
                    if "side" in batch:
                        return "left" if batch["side"][ix, 0, 0, 0].item() == 0 else "right"
                    return "unknown"
                
                num_vis = min(3, x.size(0))
                for i in range(num_vis):
                    self._visualize_overlay(orig_img[i:i+1], y[i:i+1], preds[i:i+1], get_side(i))
                    

    def on_validation_epoch_end(self):
        per_class_scores = self.val_f1_perclass.compute()
        fg_scores = per_class_scores[1:]

        valid_fg_scores = fg_scores[~torch.isnan(fg_scores)]
        if valid_fg_scores.numel() > 0:
            self.log("val/f1_fg_mean", valid_fg_scores.mean())

        for i, score in enumerate(per_class_scores):
            if i == 0: continue
            self.log(f"val/per_class_f1/cls_{i}", score)

        for group_name, channels in ANATOMY_GROUPS.items():
            valid_scores = [per_class_scores[c] for c in channels if not torch.isnan(per_class_scores[c])]
            if valid_scores:
                group_f1 = torch.stack(valid_scores).mean()
                self.log(f"val/grouped_f1/{group_name}", group_f1)

        self.val_f1_perclass.reset()

    def test_step(self, batch, batch_idx):
        self.ema_generator.eval()
        x, y = self._prepare_input(batch)
        y_indices = torch.argmax(y, dim=1)

        logits = self.forward(x, use_ema=True)
        if self.cfg.use_uncertainty_head:
            logits = logits[:, :self.num_classes, :, :]
        preds = F.softmax(logits, dim=1)
        pred_indices = torch.argmax(preds, dim=1)
        
        # ---------------------------------------------------------
        for i in range(x.size(0)):
            sample_pred = pred_indices[i:i+1]
            sample_y = y_indices[i:i+1]

            # Returns shape [27, 5] -> [tp, fp, tn, fn, support]
            stats = multiclass_stat_scores(
                sample_pred, sample_y, num_classes=self.num_classes, average=None
            )
            
            # Extract just TP (0), FP (1), and FN (3)
            # Move to CPU to prevent DDP out-of-memory or sync crashes
            tp_fp_fn = stats[:, [0, 1, 3]].cpu() 
            self.raw_test_stats.append(tp_fp_fn)

        self.test_f1.update(pred_indices, y_indices)
        self.test_f1_perclass.update(pred_indices, y_indices)
        self.log("test/f1", self.test_f1, on_epoch=True)

        test_dice_loss = self.dice_loss(logits, y)
        self.log("test/dice_loss", test_dice_loss, on_epoch=True)

        preds_onehot = F.one_hot(pred_indices, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        if self.cfg.prior_topo_cldice:
            test_cldice_loss = self.cldice_loss(preds_onehot[:, 1:], y[:, 1:])
            test_cldice_score = 1.0 - test_cldice_loss
            self.log("test/cldice_score", test_cldice_score, on_epoch=True)

        dice_metric = DiceMetric(include_background=False, reduction="mean")
        dice_score = dice_metric(y_pred=preds_onehot, y=y)
        self.log("test/dice_score", torch.nanmean(dice_score), on_epoch=True)

        hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="mean")
        hd95_score = hd95_metric(y_pred=preds_onehot, y=y)
        self.log("test/hd95", torch.nanmean(hd95_score), on_epoch=True)

    def on_test_epoch_end(self):
        if len(self.raw_test_stats) > 0:
            all_stats = torch.stack(self.raw_test_stats, dim=0).float()
            
            sum_stats = all_stats.sum(dim=0) # [27, 3]
            tp, fp, fn = sum_stats[:, 0], sum_stats[:, 1], sum_stats[:, 2]
            
            global_f1_per_class = 2 * tp / (2 * tp + fp + fn + 1e-7)
            
            fg_f1 = global_f1_per_class[1:]
            valid_mask = (tp[1:] + fn[1:]) > 0
            exact_fg_mean = fg_f1[valid_mask].mean().item()
            
            n_samples = all_stats.shape[0]
            n_bootstraps = 1000
            boot_fg_means = []
            boot_class_f1s = []
            save_dir = "stats"
            import uuid
            import os
            filename = f"{save_dir}/{uuid.uuid4()}_stats.pt"
            os.makedirs(save_dir, exist_ok=True)
            print(f"saving as {filename}")
            torch.save(all_stats, filename)
            for _ in range(n_bootstraps):
                indices = torch.randint(0, n_samples, (n_samples,))
                boot_sample = all_stats[indices]
                
                b_sum = boot_sample.sum(dim=0)
                b_tp, b_fp, b_fn = b_sum[:, 0], b_sum[:, 1], b_sum[:, 2]
                
                b_f1 = 2 * b_tp / (2 * b_tp + b_fp + b_fn + 1e-7)
                boot_class_f1s.append(b_f1)
                
                b_fg_f1 = b_f1[1:]
                b_valid = (b_tp[1:] + b_fn[1:]) > 0
                boot_fg_means.append(b_fg_f1[b_valid].mean().item())
                
            boot_fg_tensor = torch.tensor(boot_fg_means)
            fg_std = boot_fg_tensor.std().item()
            ci95_fg = 1.96 * fg_std
            
            self.log("test/f1_fg_mean_stat", exact_fg_mean)
            self.log("test/f1_fg_mean_ci", ci95_fg)
            print(f"Total FG Mean F1 : {exact_fg_mean:.4f} ± {ci95_fg:.4f}")
            print("-" * 55)
            
            # Per-class CIs
            boot_class_tensor = torch.stack(boot_class_f1s, dim=0) # [1000, 27]
            for i in range(1, self.num_classes):
                c_mean = global_f1_per_class[i].item()
                c_std = boot_class_tensor[:, i].std().item()
                c_ci95 = 1.96 * c_std
                
                self.log(f"test/per_class_f1/cls_{i}_mean", c_mean)
                self.log(f"test/per_class_f1/cls_{i}_ci95", c_ci95)
                
                if (tp[i] + fn[i]) > 0:
                    print(f"Class {i:02d} F1       : {c_mean:.4f} ± {c_ci95:.4f}")

        print("="*55 + "\n")

        per_class_scores = self.test_f1_perclass.compute()
        if hasattr(self, 'ANATOMY_GROUPS'):
            for group_name, channels in ANATOMY_GROUPS.items():
                valid_scores = [per_class_scores[c] for c in channels if c < len(per_class_scores) and not torch.isnan(per_class_scores[c])]
                if valid_scores:
                    group_f1 = torch.stack(valid_scores).mean()
                    self.log(f"test/grouped_f1/{group_name}", group_f1)
        self.test_f1.reset()
        self.test_f1_perclass.reset()

    def _visualize_overlay(self, img, gt, pred, side, title_suffix=""):
        img_np = img[0, 0].cpu().numpy()
        
        def to_map(tensor):
            m = torch.argmax(tensor[0], dim=0) 
            max_probs = tensor[0].max(dim=0)[0]
            mask = (max_probs > 0.5) 
            return (m * mask).cpu().numpy()

        gt_map, pred_map = to_map(gt), to_map(pred)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        num_vessels = self.num_classes - 1

        for ax, m, title in zip(axes, [gt_map, pred_map], ["Ground Truth", f"Prediction {side} {title_suffix}"]):
            ax.imshow(img_np, cmap='gray')
            ax.imshow(
                np.ma.masked_where(m == 0, m), 
                cmap='tab20', 
                alpha=0.5, 
                vmin=1, 
                vmax=num_vessels
            )
            ax.set_title(title)
            ax.axis('off')
        
        plt.show() 
        plt.close()

    def configure_optimizers(self):
        opt_g = torch.optim.AdamW(self.generator.parameters(), lr=self.hparams.lr_g, betas=(0.5, 0.999))
        sch_g = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_g, T_0=20, T_mult=1, eta_min=1e-6)
        return [opt_g], [sch_g]