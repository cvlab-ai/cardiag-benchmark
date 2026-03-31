import pytorch_lightning as pl
import torch

from pathlib import Path
from torch.utils.data import DataLoader, Subset
from .arcade import ARCADEInstanceDataset
from .rrt import RRTDataset
from .transforms import get_train_transforms, get_val_transforms, get_test_transforms
from torch.utils.data import Subset

class ARCADEDataModule(pl.LightningDataModule):
    def __init__(self, data_root: str, batch_size: int = 4, num_workers: int = 4, subset_fraction: float = 1.0, seed: int = 42):
        super().__init__()
        self.data_root = Path(data_root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.subset_fraction = subset_fraction
        self.seed = seed
        
        self.train_root = self.data_root / "dataset_phase_1/segmentation_dataset/seg_train"
        self.val_root = self.data_root / "dataset_phase_1/segmentation_dataset/seg_val"
        self.test_root = self.data_root / "dataset_final_phase/test_case_segmentation"
        
        self.train_ann = self.train_root / "annotations/seg_train.json"
        self.val_ann = self.val_root / "annotations/seg_val.json"
        self.test_ann = self.test_root / "annotations/instances_default.json"

    def setup(self, stage=None):
            full_train_ds = ARCADEInstanceDataset(
                data_dir=self.train_root,
                ann_path=self.train_ann,
                stage="train",
                transform=get_train_transforms(self.data_root)
            )

            if self.subset_fraction < 1.0:
                dataset_size = len(full_train_ds)
                subset_size = int(dataset_size * self.subset_fraction)
                generator = torch.Generator().manual_seed(self.seed)
                indices = torch.randperm(dataset_size, generator=generator).tolist()
                subset_indices = indices[:subset_size]
                self.train_ds = Subset(full_train_ds, subset_indices)
            else:
                self.train_ds = full_train_ds

            # FILTER = [i for i in range(200) if i not in [
            #     106,
            #     111,
            #     120,
            #     12,
            #     137,
            #     148,
            #     184,
            #     189,
            #     190,
            #     28,
            #     29,
            #     30,
            #     34,
            #     35,
            #     43,
            #     44,
            #     48,
            #     51,
            #     60,
            #     61,
            #     73,
            #     78,
            #     81,
            #     90,
            #     93,
            # ]]

            self.val_ds = ARCADEInstanceDataset(
                data_dir=self.val_root,
                ann_path=self.val_ann,
                stage="val",
                transform=get_val_transforms(self.data_root)
            )

            self.test_ds = ARCADEInstanceDataset(
                data_dir=self.test_root,
                ann_path=self.test_ann,
                stage="test",
                transform=get_test_transforms(self.data_root)
            )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds, batch_size=self.batch_size, 
            shuffle=True, num_workers=self.num_workers, pin_memory=True, drop_last=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds, batch_size=self.batch_size, 
            shuffle=False, num_workers=self.num_workers, pin_memory=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers, pin_memory=True
        )


class RRTDataModule(pl.LightningDataModule):
    def __init__(self, batch_size: int = 4, num_workers: int = 4):
        super().__init__()
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        self.train_ds = RRTDataset()
        self.val_ds = RRTDataset()
        

    def train_dataloader(self):
        return DataLoader(
            self.train_ds, batch_size=self.batch_size, 
            shuffle=True, num_workers=self.num_workers, pin_memory=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds, batch_size=self.batch_size, 
            shuffle=False, num_workers=self.num_workers, pin_memory=True
        )