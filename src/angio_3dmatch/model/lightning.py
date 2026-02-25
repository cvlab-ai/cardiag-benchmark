import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import matplotlib.pyplot as plt
import numpy as np

from monai.networks.nets import UNet
from monai.losses import DiceLoss, FocalLoss, SoftclDiceLoss
from torchmetrics.classification import MultilabelF1Score
from .deeplab import DeepLabGenerator
import torch.nn.utils.spectral_norm as spectral_norm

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

class UNetModule(pl.LightningModule):
    def __init__(self, lam=1.0, lr_g=5e-4, lr_d=1e-5):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False

        # self.generator = UNet(
        #     spatial_dims=2,
        #     in_channels=3,
        #     out_channels=20,
        #     channels=(64, 128, 256, 512, 512, 512, 512, 512),
        #     strides=(2, 2, 2, 2, 2, 2, 2),
        #     num_res_units=2,
        #     norm="INSTANCE"
        # )
        self.generator = DeepLabGenerator()
        
        self.cldice_loss = SoftclDiceLoss()
        self.discriminator = UCNetDiscriminator(in_channels=23)
        self.dice_loss = DiceLoss(sigmoid=True, batch=True)
        self.focal_loss = FocalLoss(gamma=2.0)
        self.val_f1 = MultilabelF1Score(num_labels=20, average='weighted')
        
        # self.register_buffer("feature_bank", torch.zeros(self.dataset_size, self.feature_dim))
        # self.register_buffer("sample_weights", torch.ones(self.dataset_size))
        # self.contamination = 0.02

    def training_step(self, batch, batch_idx):
        x, y = batch["conditioned_input"], batch["label"]
        indices = batch["image_id"]
        opt_g, opt_d = self.optimizers()


        if batch_idx % 2 == 0:
            self.toggle_optimizer(opt_d)
            with torch.no_grad():
                fake_y = torch.sigmoid(self.generator(x))
            
            pred_real = self.discriminator(x, y)
            pred_fake = self.discriminator(x, fake_y)
            
            # self.feature_bank[indices] = feat_real.detach()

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
        
        logits = self.generator(x)
        probs = torch.sigmoid(logits)
        
        pred_fake_g = self.discriminator(x, probs)
        loss_g_adv = F.binary_cross_entropy_with_logits(pred_fake_g, torch.ones_like(pred_fake_g))
        
        l_focal = self.focal_loss(logits, y)
        l_cldice = self.cldice_loss(probs, y)
        l_dice = 3 * torch.log(torch.cosh(self.dice_loss(logits, y)))

        loss_g = (loss_g_adv * 0.05) + (l_dice + l_focal) * self.hparams.lam + 0.1 * l_cldice     
        opt_g.zero_grad()
        self.manual_backward(loss_g)
        self.configure_gradient_clipping(opt_g, gradient_clip_val=0.5, gradient_clip_algorithm="norm")
        opt_g.step()
        self.untoggle_optimizer(opt_g)
        self.log_dict({
            "train/loss_g": loss_g, 
            "train/dice": l_dice,
            "train/cldice": l_cldice,
            "train/focal": l_focal,
        }, prog_bar=True)

    def validation_step(self, batch, batch_idx):
        x, y = batch["conditioned_input"], batch["label"]
        logits = self.generator(x)
        preds = torch.sigmoid(logits)
        
        self.val_f1.update(preds, y.long())
        val_dice = self.dice_loss(logits, y)
        
        self.log("val/dice", val_dice, on_epoch=True, prog_bar=True)
        self.log("val/f1", self.val_f1, on_epoch=True)

        if batch_idx == 0 and self.current_epoch % 5 == 0:
            orig_img = batch.get("image", x)[:, 0:1]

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
    
    # def on_train_epoch_end(self):
    #     from sklearn.neighbors import LocalOutlierFactor
    #     if self.current_epoch % 5 == 0 and self.current_epoch > 0:
    #         feats = self.feature_bank.cpu().numpy()
    #         lof = LocalOutlierFactor(n_neighbors=20, contamination=self.contamination)
    #         is_inlier = lof.fit_predict(feats)
    #         new_weights = torch.where(torch.from_numpy(is_inlier) == 1, 1.0, 0.1).float()
    #         self.sample_weights.copy_(new_weights.to(self.device))
    #         print(f"LOF Update: Found {torch.sum(new_weights == 0.1)} outliers.")
       