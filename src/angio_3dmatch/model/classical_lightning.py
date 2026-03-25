import matplotlib.pyplot as plt
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from monai.losses import DiceLoss, FocalLoss, TverskyLoss
from torchmetrics.classification import MulticlassF1Score

from ..data.arcade import ANATOMY_GROUPS
from .deeplab import DeepLabGenerator
from .nnunet import ClassicalNNUNet
from .unet import ClassicalUNet
from .unetpp import ClassicalUNetPP
from .swin_unetr import ClassicalSwinUNETR
from .mednext import ClassicalMedNeXt

class ClassicalSegmentationModule(pl.LightningModule):
    def __init__(self, architecture: str = "unet", lr: float = 1e-4, loss_name: str = "ce_dice"):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = 15 + 1 # fg + bg
        self.architecture = architecture.lower()
        self.loss_name = loss_name.lower()

        if self.architecture == "unet":
            self.model = ClassicalUNet(in_channels=3, out_classes=self.num_classes)
        elif self.architecture == "unetpp":
            self.model = ClassicalUNetPP(in_channels=3, out_classes=self.num_classes)
        elif self.architecture == "nnunet":
            self.model = ClassicalNNUNet(in_channels=3, out_classes=self.num_classes)
        elif self.architecture == "swin_unetr":
            self.model = ClassicalSwinUNETR(in_channels=3, out_classes=self.num_classes)
        elif self.architecture == "mednext":
            self.model = ClassicalMedNeXt(in_channels=3, out_classes=self.num_classes)
        elif self.architecture == "deeplab":
            self.model = DeepLabGenerator(in_channels=3, out_classes=self.num_classes)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")

        self.supported_losses = {
            "ce_dice",
            "focal",
            "focal_dice",
            "tversky_a03_b07",
            "tversky_a07_b03",
            "ce_tversky_a03_b07",
            "ce_tversky_a07_b03",
        }
        if self.loss_name not in self.supported_losses:
            supported = ", ".join(sorted(self.supported_losses))
            raise ValueError(f"Unsupported loss_name: {loss_name}. Use one of: {supported}")

        self.val_f1 = MulticlassF1Score(num_classes=self.num_classes, average="weighted", ignore_index=0)
        self.val_f1_perclass = MulticlassF1Score(num_classes=self.num_classes, average=None)
        self.test_f1 = MulticlassF1Score(num_classes=self.num_classes, average="weighted", ignore_index=0)
        self.test_f1_perclass = MulticlassF1Score(num_classes=self.num_classes, average=None)
        self.dice_loss = DiceLoss(softmax=True, batch=True, include_background=False)
        self.focal_loss = FocalLoss(use_softmax=True)
        self.tversky_losses = {
            "tversky_a03_b07": TverskyLoss(softmax=True, batch=True, include_background=False, alpha=0.3, beta=0.7),
            "tversky_a07_b03": TverskyLoss(softmax=True, batch=True, include_background=False, alpha=0.7, beta=0.3),
        }
        self.ce_tversky_losses = {
            "ce_tversky_a03_b07": TverskyLoss(softmax=True, batch=True, include_background=False, alpha=0.3, beta=0.7),
            "ce_tversky_a07_b03": TverskyLoss(softmax=True, batch=True, include_background=False, alpha=0.7, beta=0.3),
        }

    def on_validation_epoch_start(self):
        self.val_worst_cases = []

    def training_step(self, batch, batch_idx):
        x, y = batch["conditioned_input"], batch["label"]
        y_indices = torch.argmax(y, dim=1)

        logits = self.model(x)[0]
        if self.loss_name == "ce_dice":
            loss_ce = F.cross_entropy(logits, y_indices)
            loss_dice = self.dice_loss(logits, y)
            loss = loss_ce + loss_dice
            self.log_dict(
                {
                    "train/loss": loss,
                    "train/ce": loss_ce,
                    "train/dice": loss_dice,
                },
                prog_bar=True,
                on_step=True,
                on_epoch=True,
            )
        elif self.loss_name == "focal":
            loss = self.focal_loss(logits, y)
            self.log_dict(
                {
                    "train/loss": loss,
                    "train/focal": loss,
                },
                prog_bar=True,
                on_step=True,
                on_epoch=True,
            )
        elif self.loss_name == "focal_dice":
            loss_focal = self.focal_loss(logits, y)
            loss_dice = self.dice_loss(logits, y)
            loss = loss_focal + loss_dice
            self.log_dict(
                {
                    "train/loss": loss,
                    "train/focal": loss_focal,
                    "train/dice": loss_dice,
                },
                prog_bar=True,
                on_step=True,
                on_epoch=True,
            )
        elif self.loss_name in self.tversky_losses:
            loss = self.tversky_losses[self.loss_name](logits, y)
            self.log_dict(
                {
                    "train/loss": loss,
                    "train/tversky": loss,
                },
                prog_bar=True,
                on_step=True,
                on_epoch=True,
            )
        else:
            loss_ce = F.cross_entropy(logits, y_indices)
            loss_tversky = self.ce_tversky_losses[self.loss_name](logits, y)
            loss = loss_ce + loss_tversky
            self.log_dict(
                {
                    "train/loss": loss,
                    "train/ce": loss_ce,
                    "train/tversky": loss_tversky,
                },
                prog_bar=True,
                on_step=True,
                on_epoch=True,
            )
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch["conditioned_input"], batch["label"]
        y_indices = torch.argmax(y, dim=1)

        logits = self.model(x)[0]
        preds = F.softmax(logits, dim=1)
        pred_indices = torch.argmax(preds, dim=1)

        self.val_f1.update(pred_indices, y_indices)
        self.val_f1_perclass.update(pred_indices, y_indices)
        self.log("val/f1", self.val_f1, on_epoch=True)

        if batch_idx == 0:
            orig_img = batch.get("image", x)[:, 0:1]
            if self.current_epoch % 5 == 0 and x.size(0) >= 3:
                def get_side(ix):
                    return "left" if batch["side"][ix, 0, 0, 0] == 0 else "right"

                self._visualize_overlay(orig_img[0], y[0], preds[0], get_side(0))
                self._visualize_overlay(orig_img[1], y[1], preds[1], get_side(1))
                self._visualize_overlay(orig_img[2], y[2], preds[2], get_side(2))
                for rank, (score, img, gt, pred, side) in enumerate(self.val_worst_cases):
                    title_suffix = f"(Rank {rank + 1} Worst - Dice: {score:.3f})"
                    self._visualize_overlay(img, gt, pred, side, title_suffix)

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

            self.val_worst_cases.append(
                (
                    sample_dice,
                    orig_img[i].cpu().clone(),
                    y[i].cpu().clone(),
                    preds[i].cpu().clone(),
                    side_str,
                )
            )

        self.val_worst_cases.sort(key=lambda item: item[0])
        self.val_worst_cases = self.val_worst_cases[:3]

    def on_validation_epoch_end(self):
        per_class_scores = self.val_f1_perclass.compute()
        fg_scores = per_class_scores[1:]

        valid_fg_scores = fg_scores[~torch.isnan(fg_scores)]
        if valid_fg_scores.numel() > 0:
            self.log("val/f1_fg_mean", valid_fg_scores.mean())

        for i, score in enumerate(per_class_scores):
            if i == 0:
                continue
            self.log(f"val/per_class_f1/cls_{i - 1}", score)

        for group_name, channels in ANATOMY_GROUPS.items():
            valid_scores = [per_class_scores[c] for c in channels if not torch.isnan(per_class_scores[c])]
            if valid_scores:
                group_f1 = torch.stack(valid_scores).mean()
                self.log(f"val/grouped_f1/{group_name}", group_f1)

        self.val_f1_perclass.reset()

    def test_step(self, batch, batch_idx):
        x, y = batch["conditioned_input"], batch["label"]
        y_indices = torch.argmax(y, dim=1)

        logits = self.model(x)[0]
        preds = F.softmax(logits, dim=1)
        pred_indices = torch.argmax(preds, dim=1)

        self.test_f1.update(pred_indices, y_indices)
        self.test_f1_perclass.update(pred_indices, y_indices)
        self.log("test/f1", self.test_f1, on_epoch=True)

    def on_test_epoch_end(self):
        per_class_scores = self.test_f1_perclass.compute()
        fg_scores = per_class_scores[1:]

        valid_fg_scores = fg_scores[~torch.isnan(fg_scores)]
        if valid_fg_scores.numel() > 0:
            self.log("test/f1_fg_mean", valid_fg_scores.mean())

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
        self.test_f1_perclass.reset()

    def _visualize_overlay(self, img, gt, pred, side, title_suffix=""):
        img_np = img[0].cpu().numpy()

        def to_map(tensor):
            m = torch.argmax(tensor, dim=0)
            max_probs = tensor.max(dim=0)[0]
            mask = max_probs > 0.5
            return (m * mask).cpu().numpy()

        gt_map, pred_map = to_map(gt), to_map(pred)

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        for ax, m, title in zip(
            axes,
            [gt_map, pred_map],
            ["Ground Truth", f"{self.architecture} Prediction {side} {title_suffix}"],
        ):
            ax.imshow(img_np, cmap="gray")
            ax.imshow(
                np.ma.masked_where(m == 0, m),
                cmap="tab20",
                alpha=0.5,
                vmin=1,
                vmax=self.num_classes - 1,
            )
            ax.set_title(title)
            ax.axis("off")

        plt.show()
        plt.close(fig)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.hparams.lr, betas=(0.9, 0.999))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=1, eta_min=1e-6)
        return [optimizer], [scheduler]
