import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from pathlib import Path


class GeoCoroEnsemble(pl.LightningModule):
    def __init__(self, checkpoint_paths, model_class, device):
        super().__init__()
        self.models = nn.ModuleList()
        self.model_names = []

        for path in checkpoint_paths:
            ckpt_path = Path(path)
            name = ckpt_path.parent.name if ckpt_path.parent.name != "checkpoints" else ckpt_path.stem
            self.model_names.append(name)
            
            model = model_class.load_from_checkpoint(path)
            model.eval()
            self.models.append(model)
            
        self.to(device)

    def forward(self, x, mode="soft_voting"):
        all_probs = []
        for model in self.models:
            logits = model(x)
            if isinstance(logits, tuple): 
                logits = logits[0]
            all_probs.append(F.softmax(logits, dim=1))
        all_probs = torch.stack(all_probs, dim=0)

        if mode == "soft_voting":
            return torch.mean(all_probs, dim=0)

        elif mode == "entropy_weighted":
            eps = 1e-8
            entropies = -torch.sum(all_probs * torch.log(all_probs + eps), dim=2)
            
            weights = 1.0 / (entropies + eps)
            weights = weights / torch.sum(weights, dim=0, keepdim=True)
            
            weights = weights.unsqueeze(2)
            weighted_probs = torch.sum(all_probs * weights, dim=0)
            return weighted_probs

        elif mode == "hard_voting":
            all_preds = torch.argmax(all_probs, dim=2)
            majority_vote, _ = torch.mode(all_preds, dim=0) 
            num_classes = all_probs.shape[2]
            return F.one_hot(majority_vote, num_classes=num_classes).permute(0, 3, 1, 2).float()

    def _prepare_input(self, batch):
        return self.models[0]._prepare_input(batch)
