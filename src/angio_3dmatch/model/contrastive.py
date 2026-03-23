import torch
import torch.nn.functional as F
import torch
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import label as label_cc


def compute_pixel_contrastive_uniform(self, features, y_onehot, num_samples=50):
    B, C, Hf, Wf = features.shape
    y_down = F.interpolate(y_onehot.float(), size=(Hf, Wf), mode='nearest')
    y_indices = torch.argmax(y_down, dim=1)
    
    features = F.normalize(features, p=2, dim=1)
    features = features.view(B, C, -1).transpose(1, 2)
    y_indices = y_indices.view(B, -1)
    
    loss = 0.0
    valid_batches = 0
    
    for b in range(B):
        feat_b = features[b]
        y_b = y_indices[b]
        unique_classes = torch.unique(y_b)
        unique_classes = unique_classes[unique_classes != 0]
        
        sampled_feats = []
        sampled_labels = []
        
        for cls in unique_classes:
            cls_mask = (y_b == cls).nonzero(as_tuple=True)[0]
            
            if len(cls_mask) > num_samples:
                idx = torch.randperm(len(cls_mask), device=self.device)[:num_samples]
                cls_mask = cls_mask[idx]
            
            if len(cls_mask) > 0:
                sampled_feats.append(feat_b[cls_mask])
                sampled_labels.append(y_b[cls_mask])
            
        if len(sampled_feats) < 2:
            continue 
            
        sampled_feats = torch.cat(sampled_feats, dim=0)
        sampled_labels = torch.cat(sampled_labels, dim=0)
        
        loss += self.supcon_loss(sampled_feats, sampled_labels)
        valid_batches += 1
        
    return loss / valid_batches if valid_batches > 0 else torch.tensor(0.0, device=self.device, requires_grad=True)


def compute_pixel_contrastive_boundary(self, features, y_onehot, num_samples=50):
    B, C, Hf, Wf = features.shape
    y_down = F.interpolate(y_onehot.float(), size=(Hf, Wf), mode='nearest')
    y_indices = torch.argmax(y_down, dim=1)
    y_indices_f = y_indices.float().unsqueeze(1)
    max_p = F.max_pool2d(y_indices_f, kernel_size=3, stride=1, padding=1)
    min_p = -F.max_pool2d(-y_indices_f, kernel_size=3, stride=1, padding=1)
    boundary_mask = (max_p != min_p).squeeze(1) # True where there's a transition
    
    features = F.normalize(features, p=2, dim=1).view(B, C, -1).transpose(1, 2)
    y_indices = y_indices.view(B, -1)
    boundary_mask = boundary_mask.view(B, -1)
    
    loss, valid_batches = 0.0, 0
    for b in range(B):
        feat_b, y_b, mask_b = features[b], y_indices[b], boundary_mask[b]
        unique_classes = torch.unique(y_b)
        sampled_feats, sampled_labels = [], []

        for cls in unique_classes:
            cls_mask = (y_b == cls)
            important_indices = (cls_mask & mask_b).nonzero(as_tuple=True)[0]
            
            if len(important_indices) < num_samples:
                all_indices = cls_mask.nonzero(as_tuple=True)[0]
                idx = torch.randperm(len(all_indices), device=self.device)[:num_samples]
                cls_indices = all_indices[idx]
            else:
                idx = torch.randperm(len(important_indices), device=self.device)[:num_samples]
                cls_indices = important_indices[idx]
                
            sampled_feats.append(feat_b[cls_indices])
            sampled_labels.append(y_b[cls_indices])
            
        if len(sampled_feats) < 2: continue 
        loss += self.supcon_loss(torch.cat(sampled_feats), torch.cat(sampled_labels))
        valid_batches += 1
        
    return loss / valid_batches if valid_batches > 0 else torch.tensor(0.0, device=self.device, requires_grad=True)


def compute_pixel_contrastive_hard(self, features, y_onehot, logits, num_samples=50):
    B, C, Hf, Wf = features.shape
    y_down = F.interpolate(y_onehot.float(), size=(Hf, Wf), mode='nearest')
    y_indices = torch.argmax(y_down, dim=1)
    
    logits_down = F.interpolate(logits, size=(Hf, Wf), mode='bilinear', align_corners=False)
    preds_down = torch.argmax(logits_down, dim=1)
    error_mask = (preds_down != y_indices)
    
    features = F.normalize(features, p=2, dim=1).view(B, C, -1).transpose(1, 2)
    y_indices = y_indices.view(B, -1)
    error_mask = error_mask.view(B, -1)
    
    loss, valid_batches = 0.0, 0
    for b in range(B):
        feat_b, y_b, err_b = features[b], y_indices[b], error_mask[b]
        sampled_feats, sampled_labels = [], []

        for cls in torch.unique(y_b):
            cls_mask = (y_b == cls)
            hard_indices = (cls_mask & err_b).nonzero(as_tuple=True)[0]
            
            if len(hard_indices) > 0:
                n_hard = min(len(hard_indices), num_samples)
                idx = torch.randperm(len(hard_indices), device=self.device)[:n_hard]
                selected = hard_indices[idx]
                
                if n_hard < num_samples:
                    other_indices = (cls_mask & ~err_b).nonzero(as_tuple=True)[0]
                    if len(other_indices) > 0:
                        idx_other = torch.randperm(len(other_indices), device=self.device)[:num_samples - n_hard]
                        selected = torch.cat([selected, other_indices[idx_other]])
            else:
                all_idx = cls_mask.nonzero(as_tuple=True)[0]
                selected = all_idx[torch.randperm(len(all_idx), device=self.device)[:num_samples]]
                
            sampled_feats.append(feat_b[selected])
            sampled_labels.append(y_b[selected])
            
        if len(sampled_feats) < 2: continue 
        loss += self.supcon_loss(torch.cat(sampled_feats), torch.cat(sampled_labels))
        valid_batches += 1
        
    return loss / valid_batches if valid_batches > 0 else torch.tensor(0.0, device=self.device, requires_grad=True)


def compute_pixel_contrastive_entropy(self, features, y_onehot, logits, num_samples=50):
    B, C, Hf, Wf = features.shape
    y_down = F.interpolate(y_onehot.float(), size=(Hf, Wf), mode='nearest')
    y_indices = torch.argmax(y_down, dim=1)
    
    logits_down = F.interpolate(logits, size=(Hf, Wf), mode='bilinear', align_corners=False)
    probs = torch.softmax(logits_down, dim=1)
    entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1) # (B, Hf, Wf)
    
    features = F.normalize(features, p=2, dim=1).view(B, C, -1).transpose(1, 2)
    y_indices = y_indices.view(B, -1)
    entropy = entropy.view(B, -1)
    
    loss, valid_batches = 0.0, 0
    for b in range(B):
        feat_b, y_b, ent_b = features[b], y_indices[b], entropy[b]
        sampled_feats, sampled_labels = [], []

        for cls in torch.unique(y_b):
            cls_mask = (y_b == cls)
            cls_indices = cls_mask.nonzero(as_tuple=True)[0]
            if len(cls_indices) == 0: continue
            
            cls_entropy = ent_b[cls_indices]
            weights = (cls_entropy + 1e-6) / (cls_entropy.sum() + 1e-6)
            
            n_to_sample = min(len(cls_indices), num_samples)
            idx = torch.multinomial(weights, n_to_sample, replacement=False)
            
            sampled_feats.append(feat_b[cls_indices[idx]])
            sampled_labels.append(y_b[cls_indices[idx]])
            
        if len(sampled_feats) < 2: continue 
        loss += self.supcon_loss(torch.cat(sampled_feats), torch.cat(sampled_labels))
        valid_batches += 1
        
    return loss / valid_batches if valid_batches > 0 else torch.tensor(0.0, device=self.device, requires_grad=True)


def compute_pixel_contrastive_area_inverse(self, features, y_onehot, num_samples=100):
    B, C, Hf, Wf = features.shape
    
    y_down = F.interpolate(y_onehot.float(), size=(Hf, Wf), mode='nearest')
    y_indices = torch.argmax(y_down, dim=1).cpu().numpy() # Process on CPU for labeling
    
    features = F.normalize(features, p=2, dim=1)
    features = features.view(B, C, -1).transpose(1, 2) # (B, Hf*Wf, C)
    
    loss = 0.0
    valid_batches = 0
    
    for b in range(B):
        feat_b = features[b]
        y_b = y_indices[b].reshape(Hf, Wf)
        
        mask_foreground = (y_b > 0)
        if not np.any(mask_foreground):
            continue
            
        labeled_array, num_features = label_cc(mask_foreground)
        
        if num_features == 0:
            continue
            
        pixel_weights = np.zeros_like(y_b, dtype=np.float32)
        component_ids, counts = np.unique(labeled_array, return_counts=True)
        
        area_map = {cid: 1.0 / count for cid, count in zip(component_ids, counts) if cid > 0}
        
        for cid, inv_area in area_map.items():
            pixel_weights[labeled_array == cid] = inv_area
            
        weights_flat = pixel_weights.flatten()
        y_b_flat = torch.from_numpy(y_b.flatten()).to(self.device)
        
        valid_pixel_idx = np.where(weights_flat > 0)[0]
        
        if len(valid_pixel_idx) < 2:
            continue
            
        prob_dist = weights_flat[valid_pixel_idx] / weights_flat[valid_pixel_idx].sum()
        
        n_to_sample = min(len(valid_pixel_idx), num_samples * self.num_classes)
        sampled_indices = np.random.choice(
            valid_pixel_idx, 
            size=n_to_sample, 
            replace=False, 
            p=prob_dist
        )
        
        sampled_feats = feat_b[sampled_indices]
        sampled_labels = y_b_flat[sampled_indices]
        
        loss += self.supcon_loss(sampled_feats, sampled_labels)
        valid_batches += 1
        
    return loss / valid_batches if valid_batches > 0 else torch.tensor(0.0, device=self.device, requires_grad=True)
