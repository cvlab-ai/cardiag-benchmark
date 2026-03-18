import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import matplotlib.pyplot as plt
import numpy as np
import copy
import torch.nn.utils.spectral_norm as spectral_norm

from monai.networks.nets import UNet
from monai.losses import DiceLoss, FocalLoss, SoftclDiceLoss
from torchmetrics.classification import MultilabelF1Score
from .deeplab import DeepLabGenerator
from .contrastive import *
from pytorch_metric_learning import losses


class UCNetDiscriminator(nn.Module):
    def __init__(self, in_channels=23): # 2 (input) + 20 (mask) + 1 (side)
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
            spectral_norm(nn.Conv2d(512, 1, 4, padding=1)) # PatchGAN
        )

    def forward(self, x, labels):
        return self.model(torch.cat([x, labels], dim=1))


class MultiMarginProxyAnchor(nn.Module):
    def __init__(self, num_classes, embedding_size, margin=1.0, alpha=32):
        super().__init__()
        # Standard proxies
        self.proxies = nn.Parameter(torch.randn(num_classes, embedding_size))
        nn.init.kaiming_normal_(self.proxies, mode='fan_out')
        
        self.num_classes = num_classes
        self.alpha = alpha # Controls the 'sharpness' of the push
        
        self.register_buffer("margins", torch.full((num_classes,), margin))
        self.margins[10] = 3 * margin
        self.margins[11] =  3 * margin
        self.margins[9] = 2 * margin
        self.margins[17] = 2 * margin

    def forward(self, features, labels):
        # Normalize features and proxies to the hypersphere
        features = nn.functional.normalize(features, p=2, dim=1)
        proxies = nn.functional.normalize(self.proxies, p=2, dim=1)
        
        # Cosine Similarity Matrix
        cos = torch.matmul(features, proxies.t()) # [Batch, NumClasses]
        
        # 2. Apply the Class-Specific Margins
        # Subtract margin from positive pairs, add to negative pairs
        pos_mask = torch.zeros_like(cos)
        pos_mask.scatter_(1, labels.unsqueeze(1), 1)
        neg_mask = 1 - pos_mask
        
        # Positive Loss: Pull features toward their class proxy
        # We subtract the specific margin for that class
        pos_exp = torch.exp(-self.alpha * (cos - self.margins.unsqueeze(0)))
        pos_loss = torch.sum(pos_mask * pos_exp) / (torch.sum(pos_mask) + 1e-6)
        
        # Negative Loss: Push features away from other proxies
        neg_exp = torch.exp(self.alpha * (cos + self.margins.unsqueeze(0)))
        neg_loss = torch.sum(neg_mask * neg_exp) / (torch.sum(neg_mask) + 1e-6)
        
        return torch.log(1 + pos_loss) + torch.log(1 + neg_loss)


class UNetModule(pl.LightningModule):
    def __init__(self, lam=1.0, lr_g=5e-4, lr_d=1e-5):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False
        self.embedding_dim=64
        self.generator = DeepLabGenerator()
        self.discriminator = UCNetDiscriminator(in_channels=23)
        self.cldice_loss = SoftclDiceLoss()
        self.focal_loss = FocalLoss(gamma=2.0)
        self.dice_loss = DiceLoss(sigmoid=True, batch=True)
        self.supcon_loss = MultiMarginProxyAnchor(num_classes=20, embedding_size=self.embedding_dim)
        self.val_f1 = MultilabelF1Score(num_labels=20, average='weighted')
        self.val_f1_perclass = MultilabelF1Score(num_labels=20, average=None)

        self.ema_generator = DeepLabGenerator()
        self.ema_generator.load_state_dict(self.generator.state_dict())
        for param in self.ema_generator.parameters():
            param.requires_grad = False
        self.register_buffer("ema_step", torch.tensor(0, dtype=torch.long))
        self.ema_decay = 0.999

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
        """Update the EMA weights and buffers with safe typing."""
        self.ema_step += 1
        # Use our custom step counter to avoid PL manual optimization quirks
        decay = min(self.ema_decay, 1.0 - 1.0 / self.ema_step.item())
        
        with torch.no_grad():
            # Update Parameters (Weights & Biases)
            for ema_v, model_v in zip(self.ema_generator.parameters(), self.generator.parameters()):
                ema_v.lerp_(model_v, weight=1.0 - decay)
            
            # Update Buffers (BatchNorm/InstanceNorm stats)
            for ema_b, model_b in zip(self.ema_generator.buffers(), self.generator.buffers()):
                # Skip our custom step tracker
                if ema_b is self.ema_step:
                    continue
                
                # Smooth the floating point stats (mean/var)
                if ema_b.is_floating_point():
                    ema_b.lerp_(model_b, weight=1.0 - decay)
                # Hard-copy integer stats (num_batches_tracked)
                else:
                    ema_b.copy_(model_b)

    def training_step(self, batch, batch_idx):
        x, y = batch["conditioned_input"], batch["label"]
        indices = batch["image_id"]
        opt_g, opt_d = self.optimizers()


        if batch_idx % 2 == 0:
            self.toggle_optimizer(opt_d)
            with torch.no_grad():
                fake_y = torch.sigmoid(self.generator(x)[0])
            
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
            self.log_dict({
                "train/loss_d": loss_d
            })

        self.toggle_optimizer(opt_g)
        
        logits, features = self.generator(x)
        probs = torch.sigmoid(logits)
        # l_contrast = self.contrastive_loss(features, y)
        
        pred_fake_g = self.discriminator(x, probs)
        loss_g_adv = F.binary_cross_entropy_with_logits(pred_fake_g, torch.ones_like(pred_fake_g))
        
        l_focal = self.focal_loss(logits, y)
        l_cldice = self.cldice_loss(probs, y)
        l_dice = 3 * torch.log(torch.cosh(self.dice_loss(logits, y)))

        loss_g = (loss_g_adv * 0.05) + (l_dice + l_focal) * self.hparams.lam + 0.1 * l_cldice 
        # + 0.5 * l_contrast  
        opt_g.zero_grad()
        self.manual_backward(loss_g)
        self.configure_gradient_clipping(opt_g, gradient_clip_val=0.5, gradient_clip_algorithm="norm")
        opt_g.step()
        self._update_ema()
        self.untoggle_optimizer(opt_g)
        self.log_dict({
            "train/loss_g": loss_g, 
            "train/dice": l_dice,
            "train/cldice": l_cldice,
            "train/focal": l_focal,
            # "train/contrast": l_contrast,
        }, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        self.ema_generator.eval()
        x, y = batch["conditioned_input"], batch["label"]
        logits = self.ema_generator(x)[0]
        preds = torch.sigmoid(logits)
        
        self.val_f1.update(preds, y.long())
        val_dice = self.dice_loss(logits, y)
        
        self.log("val/dice", val_dice, on_epoch=True, prog_bar=True)
        self.log("val/f1", self.val_f1, on_epoch=True)

        self.val_f1_perclass.update(preds, y.long())
      

        if batch_idx == 0 and self.current_epoch % 5 == 0:
            orig_img = batch.get("image", x)[:, 0:1]
            per_class_scores = self.val_f1_perclass.compute()
            for i, score in enumerate(per_class_scores):
                self.log(f"val/per_class_f1/cls_{i}", score)
            self.val_f1_perclass.reset()

            def get_side(ix):
                return "left" if batch["side"][ix, 0, 0, 0] == 0 else "right"
            self._visualize_overlay(orig_img[0], y[0], preds[0], get_side(0))
            self._visualize_overlay(orig_img[1], y[1], preds[1], get_side(1))
            self._visualize_overlay(orig_img[2], y[2], preds[2], get_side(2))


    def _visualize_overlay(self, img, gt, pred, side):
        img_np = img[0].cpu().numpy()
        
        def to_map(tensor):
            m = torch.argmax(tensor, dim=0) + 1
            mask = (tensor.max(dim=0)[0] > 0.5)
            return (m * mask).cpu().numpy()

        gt_map, pred_map = to_map(gt), to_map(pred)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        num_classes = 20

        for ax, m, title in zip(axes, [gt_map, pred_map], ["Ground Truth", f"GAN Prediction {side}"]):
            ax.imshow(img_np, cmap='gray')
            
            ax.imshow(
                np.ma.masked_where(m == 0, m), 
                cmap='tab20', 
                alpha=0.5, 
                vmin=1, 
                vmax=num_classes
            )
            
            ax.set_title(title)
            ax.axis('off')
        
        plt.show() 
        plt.close()

    def configure_optimizers(self):
        opt_g = torch.optim.Adam(self.generator.parameters(), lr=self.hparams.lr_g, betas=(0.5, 0.999))
        opt_d = torch.optim.AdamW(self.discriminator.parameters(), lr=self.hparams.lr_d, betas=(0.5, 0.999))
        
        # sch_g = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        #     opt_g, T_0=50, T_mult=2, eta_min=1e-6
        # )
        # sch_d = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        #     opt_d, T_0=50, T_mult=2, eta_min=1e-7
        # )
        
        sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=50, eta_min=1e-6)
        sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=50, eta_min=1e-7)

        return [opt_g, opt_d], [sch_g, sch_d]
