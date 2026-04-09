import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from .transforms import get_transforms, AugmentationConfig

class CARDIAGDataset(Dataset):
    def __init__(self, data_root, split_file, transform=None):
        self.data_root = Path(data_root)
        self.transform = transform
        
        with open(self.data_root / split_file, "r") as f:
            self.dirs = [line.strip() for line in f.readlines() if line.strip()]

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, idx):
        data = {"dir_path": str(self.data_root / self.dirs[idx])}
        if self.transform:
            data = self.transform(data)
        return data


class CARDIAGDataModule(pl.LightningDataModule):
    def __init__(self, data_root: str, batch_size: int = 4, num_workers: int = 4, cfg: AugmentationConfig = AugmentationConfig()):
        super().__init__()
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cfg = cfg

    def setup(self, stage=None):
        self.train_ds = CARDIAGDataset(
            data_root=self.data_root, 
            split_file="train_split.txt", 
            transform=get_transforms("train", cfg=self.cfg)
        )
        
        self.val_ds = CARDIAGDataset(
            data_root=self.data_root, 
            split_file="val_split.txt", 
            transform=get_transforms("val")
        )

        self.test_ds = CARDIAGDataset(
            data_root=self.data_root, 
            split_file="test_split.txt", 
            transform=get_transforms("test")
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