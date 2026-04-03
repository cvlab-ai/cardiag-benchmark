import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import matplotlib.pyplot as plt
import numpy as np
import copy
import torch.nn.utils.spectral_norm as spectral_norm

from monai.networks.nets import UNet
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.losses import DiceLoss, SoftclDiceLoss, FocalLoss, TverskyLoss
from torchmetrics.classification import MulticlassF1Score 
from .deeplab import DeepLabGenerator
from .contrastive import *
from pytorch_metric_learning import losses
from ..data.arcade import ANATOMY_GROUPS
from dataclasses import dataclass
from typing import Literal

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
            
            group_loss = F.cross_entropy(
                group_logits, 
                group_targets, 
                weight=weights, 
                ignore_index=self.ignore_index
            )
            
            loss += group_loss
            valid_groups += 1

        return loss / max(valid_groups, 1)



def get_coronary_adjacency_matrix(num_classes=17):
    adj = torch.ones((num_classes, num_classes))
    
    def add(i, j):
        adj[i,j] = 0
        adj[j,i] = 0

    adj.fill_diagonal_(0)
    for i in range(num_classes):
        adj[i, 0] = 0.0
        adj[0, i] = 0.0

    add(1, 2); add(2, 3); add(3, 4); add(4, 5); add(3, 5) # RCA
    add(6, 7); add(6, 12); add(6, 13) # LM neighbors
    add(12, 13); add(12, 15); add(12, 14); add(15, 16) # LCX
    add(7, 10); add(7, 8); add(8, 10); add(8, 11); add(8, 9); add(9, 11) # LAD
    return adj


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


@dataclass
class GeoCoroConfig:
    use_ctrs_loss: bool = True
    use_bgs: bool = True
    use_vesselness: bool = True
    use_cldice: bool = True
    use_side: bool = True
    use_ema: bool = True
    use_ema_supervision: bool = True
    use_small_loss_trick: bool = True
    use_boundary_masking: bool = True
    use_mixup: bool = True
    use_binary_prior: bool = True
    model: Literal["deeplab", "unet"] = "deeplab"


class GeoCoroModule(pl.LightningModule):
    def __init__(self, lam=1.0, lr_g=1e-4, lr_d=1e-5, cfg=GeoCoroConfig()):
        super().__init__()
        self.save_hyperparameters()
        self.embedding_dim=64
        self.num_classes = 25 + 1 # fg + bg
        self.cfg = cfg
        
        if self.cfg.model == "deeplab":
            self.generator = DeepLabGenerator(out_classes=self.num_classes) 
            self.ema_generator = DeepLabGenerator(out_classes=self.num_classes)
            self.ema_generator.load_state_dict(self.generator.state_dict())
        elif self.cfg.model == "unet":
            unet_params = {
                "spatial_dims":2,
                "in_channels":3,
                "out_channels": self.num_classes,
                "channels": (64, 128, 256, 512, 1024),
                "strides": (2, 2, 2, 2),
                "num_res_units": 2,
            }
            self.generator = UNet(
                **unet_params
            )
            self.ema_generator = UNet(
                **unet_params
            )
            if self.cfg.use_ctrs_loss:
                raise ValueError("Model type unet is not compatible with contrastive loss")
        else:
            raise ValueError(f"Unsupported model architecture: {self.cfg.model}")

        self.groups = [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 14],
            [0, 10, 12, 13, 15],
        ]
        self.bgs_loss = BalancedGroupSoftmaxLoss(self.groups)
        
        self.cldice_loss = SoftclDiceLoss()
        self.dice_loss = DiceLoss(softmax=True, batch=True, include_background=False)
        self.focal_loss = FocalLoss(include_background=False, use_softmax=True)
        self.supcon_loss = losses.SupConLoss(temperature=0.1)
        self.adj_loss = SoftAdjacencyLoss(get_coronary_adjacency_matrix())
        self.val_f1 = MulticlassF1Score(num_classes=self.num_classes, average='weighted', ignore_index=0)
        self.val_f1_perclass = MulticlassF1Score(num_classes=self.num_classes, average=None)
        self.test_f1 = MulticlassF1Score(num_classes=self.num_classes, average='weighted', ignore_index=0)
        self.test_f1_perclass = MulticlassF1Score(num_classes=self.num_classes, average=None)

       
        for param in self.ema_generator.parameters():
            param.requires_grad = False
        self.register_buffer("ema_step", torch.tensor(0, dtype=torch.long))
        self.ema_decay = 0.999
        
        self.cldice_weight = 0.0
        self.max_cldice_weight = 0.5
        self.warmup_epochs = 20

        self.projections = nn.ModuleDict({
            "feat_low": nn.Sequential(
                nn.Conv2d(512, 256, 1),
                nn.GroupNorm(8, 256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, self.embedding_dim, 1)
            ),
            "feat_mid": nn.Sequential(
                nn.Conv2d(1024, 256, 1),
                nn.GroupNorm(8, 256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, self.embedding_dim, 1)
            ),
            "feat_high": nn.Sequential(
                nn.Conv2d(256, 128, 1),
                nn.GroupNorm(8, 128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, self.embedding_dim, 1)
            )
        })
    def forward_nonema(self, x):
        if self.cfg.model == "deeplab":
            return self.generator(x)
        else:
            return self.generator(x), {}
    def forward_ema(self, x):
        if not self.cfg.use_ema: return self.forward_nonema(x)
        if self.cfg.model == "deeplab":
            return self.ema_generator(x)
        else:
            return self.ema_generator(x), {}
    def _append_coords(self, x):
            B, C, H, W = x.shape
            y_coords = torch.linspace(-1, 1, steps=H, device=x.device, dtype=x.dtype)
            x_coords = torch.linspace(-1, 1, steps=W, device=x.device, dtype=x.dtype)
            y_grid = y_coords.view(1, 1, H, 1).expand(B, 1, H, W)
            x_grid = x_coords.view(1, 1, 1, W).expand(B, 1, H, W)
            return torch.cat([x, x_grid, y_grid], dim=1)

    def contrastive_loss(self, features, y):
        weights = {"feat_low": 0.1, "feat_mid": 0.3, "feat_high": 0.6}
        l_contrast = 0.0
        for name, weight in weights.items():
            if name in features:
                samples = 50 if name == "feat_high" else 25

                z = self.projections[name](features[name])
                l_scale = compute_pixel_contrastive_uniform(
                    self, 
                    z, 
                    y, 
                    num_samples=samples
                )
                l_contrast += weight * l_scale
        return l_contrast

    def _update_ema(self):
        self.ema_step += 1
        decay = min(self.ema_decay, 1.0 - 1.0 / self.ema_step.item())
        
        with torch.no_grad():
            for ema_v, model_v in zip(self.ema_generator.parameters(), self.generator.parameters()):
                ema_v.lerp_(model_v, weight=1.0 - decay)
            for ema_b, model_b in zip(self.ema_generator.buffers(), self.generator.buffers()):
                if ema_b is self.ema_step:
                    continue
                if ema_b.is_floating_point():
                    ema_b.lerp_(model_b, weight=1.0 - decay)
                else:
                    ema_b.copy_(model_b)

    def _prepare_input(self, batch):
        x = batch["conditioned_input"].clone()
        if not self.cfg.use_vesselness:
            x[:, 1:2, :, :] = x[:, 0:1, :, :]
        if not self.cfg.use_side:
            x[:, 2:3, :, :] = x[:, 0:1, :, :]
        return x, batch["label"]


    def training_step(self, batch, batch_idx):
        x, y = self._prepare_input(batch)

        use_cutmix_now = torch.rand(1).item() > 0.5 and self.cfg.use_mixup
        if use_cutmix_now:
            lam = np.random.beta(0.5, 0.5)
            B, C, H, W = x.shape
            cut_rat = np.sqrt(1. - lam)
            cut_w = int(W * cut_rat)
            cut_h = int(H * cut_rat)
            cx = np.random.randint(W)
            cy = np.random.randint(H)
            bbx1 = np.clip(cx - cut_w // 2, 0, W)
            bby1 = np.clip(cy - cut_h // 2, 0, H)
            bbx2 = np.clip(cx + cut_w // 2, 0, W)
            bby2 = np.clip(cy + cut_h // 2, 0, H)
            rand_index = torch.randperm(B).to(x.device)
            x[:, :, bby1:bby2, bbx1:bbx2] = x[rand_index, :, bby1:bby2, bbx1:bbx2]
            y[:, :, bby1:bby2, bbx1:bbx2] = y[rand_index, :, bby1:bby2, bbx1:bbx2]
        y_indices = torch.argmax(y, dim=1)
        logits, features = self.forward_nonema(x)
        probs = F.softmax(logits, dim=1) 
        loss_ce = F.cross_entropy(logits, y_indices)
        loss_dice = self.dice_loss(logits, y)
        log_metrics = {"train/ce": loss_ce, "train/dice": loss_dice}

        if self.cfg.use_small_loss_trick and self.current_epoch < 20:
            loss_ce_flat = loss_ce.view(-1)
            keep_ratio = 0.7 
            num_keep = int(keep_ratio * loss_ce_flat.shape[0])
            small_losses, _ = torch.topk(loss_ce_flat, num_keep, largest=False)
            loss_ce = small_losses.mean()

        loss_g = loss_dice

        if self.cfg.use_bgs:
            loss_bgs = self.bgs_loss(logits, y_indices)
            loss_g += loss_bgs
            log_metrics["train/bgs"] = loss_bgs
        else:
            loss_g += loss_ce
        # TODO: boundary masking
        # TODO: binary mask loss

        if self.cfg.use_ema_supervision: 
            with torch.no_grad():
                self.ema_generator.eval() 
                ema_logits, _ = self.forward_ema(x)
                ema_probs = F.softmax(ema_logits, dim=1)
            loss_consistency = F.mse_loss(probs, ema_probs)
            max_consistency_weight = 10.0 
            rampup_length = 20 
            
            rampup_factor = min(self.current_epoch / rampup_length, 1.0)
            consistency_weight = max_consistency_weight * rampup_factor
            loss_g += (consistency_weight * loss_consistency)
            log_metrics["train/consistency"] = loss_consistency
            log_metrics["train/consist_weight"] = torch.tensor(consistency_weight)
      
        if self.cfg.use_cldice and not use_cutmix_now:
            max_probs, _ = torch.max(probs, dim=1, keepdim=True)
            conf_mask = (max_probs > 0.8).float()
            masked_probs = probs[:, 1:] * conf_mask
            masked_y = y[:, 1:] * conf_mask
            
            loss_cldice = self.cldice_loss(masked_probs, masked_y)
            loss_g += 0.1 * loss_cldice
            log_metrics["train/cldice"] = loss_cldice
        if self.cfg.use_ctrs_loss:
            loss_contrastive = self.contrastive_loss(features, y)
            loss_g += 0.5 * loss_contrastive
            log_metrics["train/contrastive"] = loss_contrastive
        return loss_g

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.cfg.use_ema:
            self._update_ema()

    def on_validation_epoch_start(self):
        self.val_worst_cases = []

    def validation_step(self, batch, batch_idx):
        self.ema_generator.eval()
        x, y = self._prepare_input(batch)
        y_indices = torch.argmax(y, dim=1)
        
        logits, _ = self.forward_ema(x)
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
                    return "left" if batch["side"][ix, 0, 0, 0] == 0 else "right"
                self._visualize_overlay(orig_img[0], y[0], preds[0], get_side(0))
                self._visualize_overlay(orig_img[1], y[1], preds[1], get_side(1))
                self._visualize_overlay(orig_img[2], y[2], preds[2], get_side(2))    
                for rank, (score, img, gt, pred, side) in enumerate(self.val_worst_cases):
                    title_suffix = f"(Rank {rank+1} Worst - Dice: {score:.3f})"
                    self._visualize_overlay(img, gt, pred, side, title_suffix)

        # WORST CASES
        orig_img = batch.get("image", x)[:, 0:1]
        for i in range(x.size(0)):
            p = pred_indices[i]
            g = y_indices[i]
            
            fg_mask_g = g > 0
            fg_mask_p = p > 0
            
            intersection = (p[fg_mask_g] == g[fg_mask_g]).sum().float()
            union = fg_mask_p.sum() + fg_mask_g.sum() + 1e-8
            sample_dice = (2.0 * intersection / union).item()
            
            side_str = "left" if batch["side"][i, 0, 0, 0] == 0 else "right"
            
            self.val_worst_cases.append((
                sample_dice, 
                orig_img[i].cpu().clone(), 
                y[i].cpu().clone(), 
                preds[i].cpu().clone(), 
                side_str
            ))
            
        self.val_worst_cases.sort(key=lambda item: item[0])
        self.val_worst_cases = self.val_worst_cases[:3]

    def on_validation_epoch_end(self):
        per_class_scores = self.val_f1_perclass.compute()
        fg_scores = per_class_scores[1:]

        valid_fg_scores = fg_scores[~torch.isnan(fg_scores)]
        if valid_fg_scores.numel() > 0:
            self.log("val/f1_fg_mean", valid_fg_scores.mean())

        for i, score in enumerate(per_class_scores):
            if i == 0: continue
            self.log(f"val/per_class_f1/cls_{i-1}", score)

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

        logits, _ = self.forward_ema(x)
        preds = F.softmax(logits, dim=1)
        pred_indices = torch.argmax(preds, dim=1)

        self.test_f1.update(pred_indices, y_indices)
        self.test_f1_perclass.update(pred_indices, y_indices)
        self.log("test/f1", self.test_f1, on_epoch=True)

        test_dice_loss = self.dice_loss(logits, y)
        self.log("test/dice_loss", test_dice_loss, on_epoch=True)

        preds_onehot = F.one_hot(pred_indices, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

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
        per_class_scores = self.test_f1_perclass.compute()
        fg_scores = per_class_scores[1:]

        valid_fg_scores = fg_scores[~torch.isnan(fg_scores)]
        if valid_fg_scores.numel() > 0:
            self.log("test/f1_fg_mean", valid_fg_scores.mean())

        for i, score in enumerate(per_class_scores):
            self.log(f"test/per_class_f1/cls_{i}", score)

        for group_name, channels in ANATOMY_GROUPS.items():
            valid_scores = [per_class_scores[c] for c in channels if not torch.isnan(per_class_scores[c])]

            if valid_scores:
                group_f1 = torch.stack(valid_scores).mean()
                self.log(f"test/grouped_f1/{group_name}", group_f1)

        self.test_f1.reset()
        self.test_f1_perclass.reset()

    def _visualize_overlay(self, img, gt, pred, side):
        img_np = img[0].cpu().numpy()
        
        def to_map(tensor):
            m = torch.argmax(tensor, dim=0) 
            max_probs = tensor.max(dim=0)[0]
            mask = (max_probs > 0.5) 
            return (m * mask).cpu().numpy()

        gt_map, pred_map = to_map(gt), to_map(pred)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        num_vessels = 20 

        for ax, m, title in zip(axes, [gt_map, pred_map], ["Ground Truth", f"GAN Prediction {side}"]):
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
