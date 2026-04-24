import torch.nn as nn
import torch

from .mamba_sys import VSSBlock, PatchMerging2D


class ConvBlock(nn.Module):
    """Standard CNN block used in Swin-UMamba decoder"""
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_c),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_c),
            nn.LeakyReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class SwinUMamba(nn.Module):
    def __init__(self, in_chans=3, num_classes=27, embed_dim=96, depths=[2, 2, 2, 2]):
        super().__init__()
        
        # Encoder (Mamba)
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=4, stride=4)
        
        self.encoder1 = nn.Sequential(*[VSSBlock(embed_dim) for _ in range(depths[0])])
        self.down1 = PatchMerging2D(embed_dim)
        
        self.encoder2 = nn.Sequential(*[VSSBlock(embed_dim*2) for _ in range(depths[1])])
        self.down2 = PatchMerging2D(embed_dim*2)
        
        self.encoder3 = nn.Sequential(*[VSSBlock(embed_dim*4) for _ in range(depths[2])])
        self.down3 = PatchMerging2D(embed_dim*4)
        
        # Bottleneck (Mamba)
        self.bottleneck = nn.Sequential(*[VSSBlock(embed_dim*8) for _ in range(depths[3])])
        
        # Decoder (CNN - as per Swin-UMamba paper for efficiency)
        self.up3 = nn.ConvTranspose2d(embed_dim*8, embed_dim*4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(embed_dim*8, embed_dim*4) # *8 because of skip connection
        
        self.up2 = nn.ConvTranspose2d(embed_dim*4, embed_dim*2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(embed_dim*4, embed_dim*2)
        
        self.up1 = nn.ConvTranspose2d(embed_dim*2, embed_dim, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(embed_dim*2, embed_dim)
        
        self.final_up = nn.ConvTranspose2d(embed_dim, embed_dim, kernel_size=4, stride=4)
        self.final_conv = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1,3,1,1)
        # Embed
        x_emb = self.patch_embed(x)
        x_emb = x_emb.permute(0, 2, 3, 1) # B, H, W, C for VSSBlock
        
        # Encode
        e1 = self.encoder1(x_emb)
        e2 = self.encoder2(self.down1(e1))
        e3 = self.encoder3(self.down2(e2))
        
        # Bottleneck
        b = self.bottleneck(self.down3(e3))
        
        # Permute back to B, C, H, W for CNN Decoder
        e1 = e1.permute(0, 3, 1, 2)
        e2 = e2.permute(0, 3, 1, 2)
        e3 = e3.permute(0, 3, 1, 2)
        b = b.permute(0, 3, 1, 2)
        
        # Decode
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        
        out = self.final_conv(self.final_up(d1))
        return out