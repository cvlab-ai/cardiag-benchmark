import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.blocks import Convolution, UpSample
import pytorch_lightning as pl
from monai.losses import FocalLoss, DiceLoss

class CrissCrossAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.query_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key_conv = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value_conv = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.size()
        
        proj_query = self.query_conv(x).view(B, -1, H * W).permute(0, 2, 1) # [B, HW, C']
        proj_key = self.key_conv(x).view(B, -1, H * W)                     # [B, C', HW]
        
        energy = torch.bmm(proj_query, proj_key) # [B, HW, HW]
        attention = F.softmax(energy, dim=-1)
        
        proj_value = self.value_conv(x).view(B, -1, H * W)                 # [B, C, HW]
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(B, C, H, W)
        
        return self.gamma * out + x
    

class UCNetGenerator(nn.Module):
    def __init__(self, in_channels=2, out_channels=20, features=(64, 128, 256, 512, 512, 512, 512, 512)):
        super().__init__()
        self.encoder = nn.ModuleList()
        curr_in = in_channels
        
        for f in features:
            self.encoder.append(Convolution(2, curr_in, f, kernel_size=3, padding=1, act="RELU", norm="BATCH"))
            curr_in = f

        self.ccam = nn.Sequential(CrissCrossAttention(512), CrissCrossAttention(512))

        self.decoder = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        for f in reversed(features[:-1]):
            self.upsamples.append(UpSample(2, 512, f, scale_factor=2, mode="deconv"))
            self.decoder.append(Convolution(2, f * 2, f, kernel_size=3, padding=1, act="RELU", norm="BATCH"))

        self.final_upsample = UpSample(2, 64, 64, scale_factor=2, mode="deconv")
        self.final_conv = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
            x = F.max_pool2d(x, 2) if len(skips) < 8 else x
        
        x = self.ccam(x)
        
        for i in range(len(self.decoder)):
            x = self.upsamples[i](x)
            x = torch.cat([x, skips[-(i+2)]], dim=1)
            x = self.decoder[i](x)
            
        x = self.final_upsample(x)
        return torch.sigmoid(self.final_conv(x))
    
class UCNetDiscriminator(nn.Module):
    def __init__(self, in_channels=22):
        super().__init__()
        def block(in_c, out_c, stride=2):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 4, stride=stride, padding=1),
                nn.BatchNorm2d(out_c),
                nn.LeakyReLU(0.2, inplace=True)
            )

        self.model = nn.Sequential(
            block(in_channels, 64),
            block(64, 128),
            block(128, 256),
            block(256, 512, stride=1),
            nn.Conv2d(512, 1, 4, padding=1)
        )

    def forward(self, x, labels):
        return self.model(torch.cat([x, labels], dim=1))
    
class SegmentLoss(nn.Module):
    """L_seg = M/N, where M is segments with <90% overlap[cite: 185, 186]."""
    def forward(self, y_pred, y_true):
        B, N, H, W = y_true.shape
        m_count = 0
        for n in range(N):
            intersection = torch.sum((y_pred[:, n] > 0.5).float() * y_true[:, n])
            gt_area = torch.sum(y_true[:, n])
            if gt_area > 0 and (intersection / gt_area) < 0.90:
                m_count += 1
        return torch.tensor(m_count / N, device=y_pred.device, requires_grad=True)

class UCNetModule(pl.LightningModule):
    def __init__(self, alpha=1.0, beta=1.0, lam=100.0, gamma=1.0):
        super().__init__()
        self.save_hyperparameters()
        self.generator = UCNetGenerator()
        self.discriminator = UCNetDiscriminator()
        
        self.l1_loss = nn.L1Loss()
        self.focal_loss = FocalLoss()
        self.dice_loss = DiceLoss(sigmoid=False)
        self.segment_loss = SegmentLoss()

    def training_step(self, batch, batch_idx, optimizer_idx):
        x = batch["conditioned_input"]
        y = batch["label"]

        if optimizer_idx == 0:
            fake_y = self.generator(x)
            pred_fake = self.discriminator(x, fake_y)
            
            loss_g_adv = F.binary_cross_entropy_with_logits(pred_fake, torch.ones_like(pred_fake))
            
            loss_seg = self.segment_loss(fake_y, y)
            loss_focal = self.focal_loss(fake_y, y)
            loss_l1 = self.l1_loss(fake_y, y)
            loss_dice = self.dice_loss(fake_y, y)
            
            total_g_loss = loss_g_adv + (self.hparams.alpha * loss_seg + 
                                         self.hparams.beta * loss_focal + 
                                         self.hparams.lam * loss_l1 + 
                                         self.hparams.gamma * loss_dice)
            return total_g_loss

        if optimizer_idx == 1:
            fake_y = self.generator(x).detach()
            pred_real = self.discriminator(x, y)
            pred_fake = self.discriminator(x, fake_y)
            
            loss_real = F.binary_cross_entropy_with_logits(pred_real, torch.ones_like(pred_real))
            loss_fake = F.binary_cross_entropy_with_logits(pred_fake, torch.zeros_like(pred_fake))
            return (loss_real + loss_fake) / 2

    def configure_optimizers(self):
        lr = 0.0002
        opt_g = torch.optim.Adam(self.generator.parameters(), lr=lr)
        opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=lr)
        return [opt_g, opt_d], []
