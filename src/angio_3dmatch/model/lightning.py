import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import matplotlib.pyplot as plt
import numpy as np
import copy
import torch.nn.utils.spectral_norm as spectral_norm

from monai.networks.nets import UNet
from monai.losses import DiceLoss, SoftclDiceLoss, FocalLoss, TverskyLoss
from torchmetrics.classification import MulticlassF1Score 
from .deeplab import DeepLabGenerator
from .contrastive import *
from pytorch_metric_learning import losses
from ..data.arcade import ANATOMY_GROUPS
from dataclasses import dataclass
from typing import Literal


class UCNetDiscriminator(nn.Module):
    def __init__(self, in_channels=24): 
        super().__init__()
        def block(in_c, out_c, stride=2, use_spectral=True):
            conv = nn.Conv2d(in_c, out_c, 4, stride=stride, padding=1, bias=False)
            if use_spectral:
                conv = spectral_norm(conv)
            
            return nn.Sequential(
                conv,
                nn.InstanceNorm2d(out_c),
                nn.LeakyReLU(0.2, inplace=True)
            )

        self.model = nn.Sequential(
            block(in_channels, 64),
            block(64, 128),
            block(128, 256),
            block(256, 512, stride=1),
            spectral_norm(nn.Conv2d(512, 1, 4, padding=1))
        )

    def forward(self, x, labels):
        return self.model(torch.cat([x, labels], dim=1))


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


class MultiMarginProxyAnchor(nn.Module):
    def __init__(self, num_classes, embedding_size, margin=1.0, alpha=32):
        super().__init__()
        # Standard proxies
        self.proxies = nn.Parameter(torch.randn(num_classes, embedding_size))
        nn.init.kaiming_normal_(self.proxies, mode='fan_out')
        
        self.num_classes = num_classes
        self.alpha = alpha # Controls the 'sharpness' of the push
        
        self.register_buffer("margins", torch.full((num_classes,), margin))
        
        self.margins[11] = 3 * margin # Was 10
        self.margins[12] = 3 * margin # Was 11
        self.margins[10] = 2 * margin # Was 9
        self.margins[18] = 2 * margin # Was 17

    def forward(self, features, labels):
        features = nn.functional.normalize(features, p=2, dim=1)
        proxies = nn.functional.normalize(self.proxies, p=2, dim=1)
        
        cos = torch.matmul(features, proxies.t()) # [Batch, NumClasses]
        pos_mask = torch.zeros_like(cos)
        pos_mask.scatter_(1, labels.unsqueeze(1), 1)
        neg_mask = 1 - pos_mask
        pos_exp = torch.exp(-self.alpha * (cos - self.margins.unsqueeze(0)))
        pos_loss = torch.sum(pos_mask * pos_exp) / (torch.sum(pos_mask) + 1e-6)
        neg_exp = torch.exp(self.alpha * (cos + self.margins.unsqueeze(0)))
        neg_loss = torch.sum(neg_mask * neg_exp) / (torch.sum(neg_mask) + 1e-6)
        
        return torch.log(1 + pos_loss) + torch.log(1 + neg_loss)


@dataclass
class GeoCoroConfig:
    use_ctrs_loss: bool = True
    use_bgs: bool = True
    use_vesselness: bool = True
    use_cldice: bool = True
    use_adv: bool = True
    use_side: bool = True
    model: Literal["deeplab", "unet"] = "deeplab"


class GeoCoroModule(pl.LightningModule):
    def __init__(self, lam=1.0, lr_g=1e-3, lr_d=1e-5, cfg=GeoCoroConfig()):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False
        self.embedding_dim=64
        self.num_classes = 15 + 1 # fg + bg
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

        self.discriminator = UCNetDiscriminator(in_channels=self.num_classes + 3)
        self.groups = [
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11],
            [0, 10, 13, 14],
            [0, 12, 15],
        ]
        self.bgs_loss = BalancedGroupSoftmaxLoss(self.groups)
        
        self.cldice_loss = SoftclDiceLoss()
        self.dice_loss = DiceLoss(softmax=True, batch=True, include_background=False)
        self.focal_loss = FocalLoss(include_background=False, use_softmax=True)
        self.supcon_loss = losses.SupConLoss(temperature=0.1)
        self.adj_loss = SoftAdjacencyLoss(get_coronary_adjacency_matrix())
        self.val_f1 = MulticlassF1Score(num_classes=self.num_classes, average='weighted', ignore_index=0)
        self.val_f1_macro = MulticlassF1Score(num_classes=self.num_classes, average='macro', ignore_index=0)
        self.val_f1_perclass = MulticlassF1Score(num_classes=self.num_classes, average=None)
        self.test_f1 = MulticlassF1Score(num_classes=self.num_classes, average='weighted', ignore_index=0)
        self.test_f1_macro = MulticlassF1Score(num_classes=self.num_classes, average='macro', ignore_index=0)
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
        y_indices = torch.argmax(y, dim=1)
        
        opt_g, opt_d = self.optimizers()

        if batch_idx % 4 == 0 and self.cfg.use_adv:
            self.toggle_optimizer(opt_d)
            with torch.no_grad():
                if self.cfg.model == "deeplab":
                    fake_y = F.softmax(self.generator(x)[0], dim=1)
                else:
                    fake_y = F.softmax(self.generator(x), dim=1)
            pred_real = self.discriminator(x, y)
            pred_fake = self.discriminator(x, fake_y)
            loss_d_real = F.binary_cross_entropy_with_logits(pred_real, torch.full_like(pred_real, 0.9))
            loss_d_fake = F.binary_cross_entropy_with_logits(pred_fake, torch.zeros_like(pred_fake))
            loss_d = (loss_d_real + loss_d_fake) / 2
            
            opt_d.zero_grad()
            self.manual_backward(loss_d)
            self.configure_gradient_clipping(opt_d, gradient_clip_val=0.5, gradient_clip_algorithm="norm")
            opt_d.step()
            self.untoggle_optimizer(opt_d)
            self.log_dict({"train/loss_d": loss_d})

        self.toggle_optimizer(opt_g)
        
        if self.cfg.model == "deeplab":
            logits, features = self.generator(x)
        else:
            logits = self.generator(x)
        probs = F.softmax(logits, dim=1) 
        l_dice = 3 * torch.log(torch.cosh(self.dice_loss(logits, y)))
        loss_g = l_dice
        log_metrics = {"train/dice": l_dice}

        if self.cfg.use_adv:
            pred_fake_g = self.discriminator(x, probs)
            loss_g_adv = F.binary_cross_entropy_with_logits(pred_fake_g, torch.ones_like(pred_fake_g))
            loss_g += loss_g_adv * 0.05
            log_metrics["train/adv"] = loss_g_adv
        if self.cfg.use_bgs:
            l_bgs = self.bgs_loss(logits, y_indices)
            loss_g += l_bgs
            log_metrics["train/bgs"] = l_bgs
        if self.cfg.use_cldice:
            l_cldice = self.cldice_loss(probs[:, 1:], y[:, 1:])
            loss_g += l_cldice * 0.1
            log_metrics["train/cldice"] = l_cldice
        if self.cfg.use_ctrs_loss:
            l_contrastive= self.contrastive_loss(features, y)
            loss_g += 0.5 * l_contrastive
            log_metrics["train/contrastive"] = l_contrastive

        opt_g.zero_grad()
        self.manual_backward(loss_g)
        self.configure_gradient_clipping(opt_g, gradient_clip_val=0.5, gradient_clip_algorithm="norm")
        opt_g.step()
        self._update_ema()
        self.untoggle_optimizer(opt_g)
        self.log_dict(log_metrics, prog_bar=True)

    def on_train_epoch_start(self):
        if self.current_epoch < self.warmup_epochs:
            self.cldice_weight = (self.current_epoch / self.warmup_epochs) * self.max_cldice_weight + 0.1
        else:
            self.cldice_weight = self.max_cldice_weight + 0.1


    def on_validation_epoch_start(self):
        self.val_worst_cases = []

    def validation_step(self, batch, batch_idx):
        self.ema_generator.eval()
        x, y = self._prepare_input(batch)
        y_indices = torch.argmax(y, dim=1)
        
        if self.cfg.model == "deeplab":
            logits = self.ema_generator(x)[0]
        else:
            logits = self.ema_generator(x)
        preds = F.softmax(logits, dim=1)
        pred_indices = torch.argmax(preds, dim=1)
        
        self.val_f1.update(pred_indices, y_indices)
        self.val_f1_macro.update(pred_indices, y_indices)
        self.val_f1_perclass.update(pred_indices, y_indices)
        
        val_dice = self.dice_loss(logits, y)
        
        self.log("val/dice", val_dice, on_epoch=True, prog_bar=True)
        self.log("val/f1", self.val_f1, on_epoch=True)
        self.log("val/f1_macro", self.val_f1_macro, on_epoch=True)
        if batch_idx == 0:
            orig_img = batch.get("image", x)[:, 0:1]
            per_class_scores = self.val_f1_perclass.compute()
            for i, score in enumerate(per_class_scores):
                if i == 0: continue
                self.log(f"val/per_class_f1/cls_{i-1}", score)
            self.val_f1_perclass.reset()

            for group_name, channels in ANATOMY_GROUPS.items():
                valid_scores = [per_class_scores[c] for c in channels if not torch.isnan(per_class_scores[c])]
                
                if valid_scores:
                    group_f1 = torch.stack(valid_scores).mean()
                    self.log(f"val/grouped_f1/{group_name}", group_f1)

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

    def test_step(self, batch, batch_idx):
        self.ema_generator.eval()
        x, y = self._prepare_input(batch)
        y_indices = torch.argmax(y, dim=1)

        if self.cfg.model == "deeplab":
            logits = self.ema_generator(x)[0]
        else:
            logits = self.ema_generator(x)
        preds = F.softmax(logits, dim=1)
        pred_indices = torch.argmax(preds, dim=1)

        self.test_f1.update(pred_indices, y_indices)
        self.test_f1_macro.update(pred_indices, y_indices)
        self.test_f1_perclass.update(pred_indices, y_indices)

        test_dice = self.dice_loss(logits, y)

        self.log("test/dice", test_dice, on_epoch=True, prog_bar=True)
        self.log("test/f1", self.test_f1, on_epoch=True)
        self.log("test/f1_macro", self.test_f1_macro, on_epoch=True)

    def on_test_epoch_end(self):
        per_class_scores = self.test_f1_perclass.compute()

        for i, score in enumerate(per_class_scores):
            if i == 0:
                continue
            self.log(f"test/per_class_f1/cls_{i - 1}", score)

        for group_name, channels in ANATOMY_GROUPS.items():
            valid_scores = [per_class_scores[c] for c in channels if not torch.isnan(per_class_scores[c])]

            if valid_scores:
                group_f1 = torch.stack(valid_scores).mean()
                self.log(f"test/grouped_f1/{group_name}", group_f1)

        self.test_f1.reset()
        self.test_f1_macro.reset()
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
        opt_d = torch.optim.AdamW(self.discriminator.parameters(), lr=self.hparams.lr_d, betas=(0.5, 0.999))
        
        sch_g = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt_g, T_0=20, T_mult=1, eta_min=1e-6)
        # sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=50, eta_min=1e-6)
        sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=50, eta_min=1e-7)

        return [opt_g, opt_d], [sch_g, sch_d]