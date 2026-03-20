import pytorch_lightning as pl
from pathlib import Path
from torch.utils.data import DataLoader
from .arcade import ARCADEInstanceDataset
from .rrt import RRTDataset
from .transforms import get_train_transforms, get_val_transforms


class ARCADEDataModule(pl.LightningDataModule):
    def __init__(self, data_root: str, batch_size: int = 4, num_workers: int = 4):
        super().__init__()
        self.data_root = Path(data_root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        self.train_root = self.data_root / "dataset_phase_1/segmentation_dataset/seg_train"
        self.val_root = self.data_root / "dataset_phase_1/segmentation_dataset/seg_val"
        
        self.train_ann = self.train_root / "annotations/seg_train.json"
        self.val_ann = self.val_root / "annotations/seg_val.json"

    def setup(self, stage=None):
        self.train_ds = ARCADEInstanceDataset(
            data_dir=self.train_root, 
            ann_path=self.train_ann, 
            stage="train",
            transform=get_train_transforms(self.data_root)
        )
        
        self.val_ds = ARCADEInstanceDataset(
            data_dir=self.val_root, 
            ann_path=self.val_ann, 
            stage="val",
            transform=get_val_transforms(self.data_root)
        )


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