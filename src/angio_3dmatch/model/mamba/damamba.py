import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    dtype_in = u.dtype
    u = u.float(); delta = delta.float()
    
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
        
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    L = u.shape[2]
    
    B = B.float()
    C = C.float()
    x = A.new_zeros((batch, dim, dstate))
    ys = []
    
    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
    
    if B.dim() == 3:
        deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)
    else:
        B_rep = B.repeat(1, dim // B.shape[1], 1, 1)
        deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B_rep, u)

    if C.dim() == 4:
        C = C.repeat(1, dim // C.shape[1], 1, 1)
        
    for i in range(L):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        if C.dim() == 3:
            y = torch.einsum('bdn,bn->bd', x, C[:, :, i])
        else:
            y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
        ys.append(y)
        
    y = torch.stack(ys, dim=2) 
    out = y if D is None else y + u * D.unsqueeze(-1)
    if z is not None:
        out = out * F.silu(z.float())
        
    return out.to(dtype=dtype_in)

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Prevent ratio from dropping channels below 1
        reduced_planes = max(1, in_planes // ratio)
           
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, reduced_planes, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(reduced_planes, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x_cat))

class DualAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.ca = ChannelAttention(in_channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)  # Channel re-weighting
        x = x * self.sa(x)  # Spatial boundary highlighting
        return x

# ==========================================
# 3. 1D MAMBA CORE
# ==========================================
class MambaLayer(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(self.d_model / 16)
        
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner, out_channels=self.d_inner,
            bias=True, kernel_size=d_conv, groups=self.d_inner, padding=d_conv - 1
        )
        self.activation = nn.SiLU()
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        
        A = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)

    def forward(self, hidden_states):
        batch, seqlen, dim = hidden_states.shape
        xz = self.in_proj(hidden_states)
        x, z = xz.chunk(2, dim=-1)
        
        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :seqlen]
        x = self.activation(x).transpose(1, 2)
        
        x_dbl = self.x_proj(x)
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj(dt)
        
        y = selective_scan_ref(
            x.transpose(1, 2), dt.transpose(1, 2), -torch.exp(self.A_log), 
            B.transpose(1, 2), C.transpose(1, 2), self.D, z=z.transpose(1, 2), 
            delta_bias=self.dt_proj.bias, delta_softplus=True
        )
        return self.out_proj(y.transpose(1, 2))


class DAMambaBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.dual_attn = DualAttention(in_channels)
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.InstanceNorm2d(out_channels),
            nn.LeakyReLU(inplace=True)
        )
        
        self.mamba = MambaLayer(d_model=out_channels)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        
        x_attn = self.dual_attn(x)
        local_feat = self.conv(x_attn)
        B, C, H, W = local_feat.shape
        flat_feat = local_feat.view(B, C, -1).transpose(1, 2)
        mamba_out = self.mamba(flat_feat)
        out = mamba_out.transpose(1, 2).view(B, C, H, W)
        return out + residual


class DAMamba_UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=27, base_c=32):
        super().__init__()
        
        self.enc1 = DAMambaBlock(in_channels, base_c)
        self.down1 = nn.MaxPool2d(2)
        
        self.enc2 = DAMambaBlock(base_c, base_c * 2)
        self.down2 = nn.MaxPool2d(2)
        
        self.bottleneck = DAMambaBlock(base_c * 2, base_c * 4)
        
        self.up2 = nn.ConvTranspose2d(base_c * 4, base_c * 2, kernel_size=2, stride=2)
        self.dec2 = DAMambaBlock(base_c * 4, base_c * 2) # *4 because of concat
        
        self.up1 = nn.ConvTranspose2d(base_c * 2, base_c, kernel_size=2, stride=2)
        self.dec1 = DAMambaBlock(base_c * 2, base_c) # *2 because of concat
        
        self.final = nn.Conv2d(base_c, num_classes, kernel_size=1)

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1,3,1,1)
        # Encode
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        
        # Bottleneck
        b = self.bottleneck(self.down2(e2))
        
        # Decode (with skip connections)
        d2 = self.up2(b)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        
        return self.final(d1)
