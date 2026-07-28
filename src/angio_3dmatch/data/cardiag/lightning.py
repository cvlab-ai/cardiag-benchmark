import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
import json
import numpy as np
import cv2
import torch
from torch.utils.data import Subset
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from angio_3dmatch.data.cardiag.transforms import get_transforms, AugmentationConfig
from angio_3dmatch.data.cardiag.cardiag import CARDIAG_CLASS_MAP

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


class CARDIAGIndexedDataset(CARDIAGDataset):
    def __init__(self, data_root, dirs, transform=None):
        self.data_root = Path(data_root)
        self.transform = transform
        self.dirs = self.dirs


class CARDIAGCenterDataset(CARDIAGDataset):
    def __init__(self, data_root, dirs, transform=None):
        self.data_root = Path(data_root)
        self.transform = transform
        self.dirs = list(dirs)

class CARDIAGDataModule(pl.LightningDataModule):
    def __init__(self, data_root: str, batch_size: int = 4, num_workers: int = 4, cfg: AugmentationConfig = AugmentationConfig(), subset_fraction: float = 1.0, seed: int = 42):
        super().__init__()
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cfg = cfg
        self.subset_fraction = subset_fraction
        self.seed = seed

    def setup(self, stage=None):
        full_train_ds = CARDIAGDataset(
            data_root=self.data_root, 
            split_file="train_split.txt", 
            transform=get_transforms("train", cfg=self.cfg)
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


    def test_dataloader(self):
        return DataLoader(
            self.test_ds, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers, pin_memory=True
        )


class CARDIAGCenterKFoldDataModule(pl.LightningDataModule):
    def __init__(self, data_root: str, batch_size: int = 4, num_workers: int = 4, cfg: AugmentationConfig = AugmentationConfig(), seed: int = 42, fold_index: int = 0):
        super().__init__()
        self.data_root = Path(data_root)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cfg = cfg
        self.seed = seed
        self.fold_index = fold_index

        self.all_dirs = []
        self.centers = []
        self.folds = []
        self.fold_splits = []

        self.center_mapping = {
            "Center 1": ["101b1418aebdcce57689ef5a5e9d1781a1bb0275c7ef5244852d04b1a61beea2", "299532f16d45f9e04a31b311a39d620cf4a958b8b56c51a6ca683ce21dced708"],
            "Center 2": ["46068363100ef9a99ab1d4af987c2a0bf9dcdee0f4a44596a17a8888ce4f6fc9", "d04e8912730bd49fd176710ff630888e7f70906cd31f0f16a63e54d7c8076f7d", "a9f27c29b86cfa3e756b040a44bc2108be1b5cac48f4c2232b2f6f51ba46379d"],
            "Center 3": ["938b824173e8cceef065c6338dfc9e7512abbcb1580192cb6b1a73787af4fc30"],
            "Center 4": ["77c5079fe210d5e0649500e3c844c4777f5c193c1397f0aab7b887fe4abf576a", "7c38f06306e44c0cc87e6368fc0d77840193311ef8cd9e0694cf7ec5d924a1ed"],
            "Center 5": ["8caa248386239d9c3733fbe46302767c36ffb38628ae94c9f583e12c92eb7b8b"]
        }

    def setup(self, stage=None):
        entries = self._collect_entries_with_centers()
        self.all_dirs = [e["dir"] for e in entries]

        if len(entries) == 0:
            self.centers = []
            self.folds = [[]]
            self.fold_splits = [{"center_id": None, "train": [], "val": []}]
            self.train_ds = CARDIAGCenterDataset(self.data_root, [], transform=get_transforms("train", cfg=self.cfg))
            self.val_ds = CARDIAGCenterDataset(self.data_root, [], transform=get_transforms("val"))
            self.test_ds = self.val_ds
            return

        centers = sorted({e["center_id"] for e in entries})
        self.centers = centers
        self.folds = []
        self.fold_splits = []

        for center_id in centers:
            val_indices = [i for i, e in enumerate(entries) if e["center_id"] == center_id]
            train_indices = [i for i, e in enumerate(entries) if e["center_id"] != center_id]
            self.folds.append(val_indices)
            self.fold_splits.append({"center_id": center_id, "train": train_indices, "val": val_indices})

        self._save_center_splits()

        active_fold = self.fold_index % len(self.fold_splits)
        train_dirs = [self.all_dirs[idx] for idx in self.fold_splits[active_fold]["train"]]
        val_dirs = [self.all_dirs[idx] for idx in self.fold_splits[active_fold]["val"]]

        self.train_ds = CARDIAGCenterDataset(self.data_root, train_dirs, transform=get_transforms("train", cfg=self.cfg))
        self.val_ds = CARDIAGCenterDataset(self.data_root, val_dirs, transform=get_transforms("val"))
        self.test_ds = self.val_ds

    def set_fold(self, fold_index: int):
        self.fold_index = fold_index

    def _collect_entries_with_centers(self):
        entries = []
        for case_dir in sorted(self.data_root.iterdir(), key=lambda p: p.name):
            if not case_dir.is_dir():
                continue
            if not (case_dir / "img.png").exists():
                continue

            metadata_path = case_dir / "metadata.json"
            if not metadata_path.exists():
                raise FileNotFoundError(f"Missing metadata.json in {case_dir}")

            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            center_id = metadata.get("center_id")
            if center_id is None:
                raise KeyError(f"Missing center_id in {metadata_path}")

            mapped_center_id = str(center_id)
            try:
                old_id = str(center_id)
                for new_id, old_ids in self.center_mapping.items():
                    if old_id in old_ids:
                        mapped_center_id = str(new_id)
                        break
            except ValueError:
                pass

            entries.append({"dir": case_dir.name, "center_id": mapped_center_id})

        return entries

    def _save_center_splits(self):
        split_file = self.data_root / f"center_kfold_splits_k{len(self.fold_splits)}_seed{self.seed}.json"
        payload = {
            "k_folds": len(self.fold_splits),
            "seed": self.seed,
            "centers": self.centers,
            "dirs": self.all_dirs,
            "splits": self.fold_splits,
        }
        split_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate CARDIAG center-based folds")
    parser.add_argument("--data-root", default="/home/hubert/angio-segmentation-gans/data/stratified/clean", type=str)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fold_builder = CARDIAGCenterKFoldDataModule(
        data_root=args.data_root,
        cfg=AugmentationConfig(),
        seed=args.seed,
        fold_index=0,
    )
    fold_builder.setup()

    if len(fold_builder.fold_splits) == 0:
        raise RuntimeError("No center folds found")

    center_mapping = fold_builder.center_mapping

    center_by_dir = {}
    root = Path(args.data_root)
    for rel_dir in fold_builder.all_dirs:
        metadata_path = root / rel_dir / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        raw_center_id = metadata["center_id"]
        
        mapped_center_id = str(raw_center_id)
        try:
            old_id = str(raw_center_id)
            for new_id, old_ids in center_mapping.items():
                if old_id in old_ids:
                    mapped_center_id = str(new_id)
                    break
        except ValueError:
            pass
        
        center_by_dir[rel_dir] = mapped_center_id

    seen_val_centers = set()
    is_valid = True

    for fold_idx, split in enumerate(fold_builder.fold_splits):
        dm = CARDIAGCenterKFoldDataModule(
            data_root=args.data_root,
            cfg=AugmentationConfig(),
            seed=args.seed,
            fold_index=fold_idx,
        )
        dm.setup()

        train_dirs = dm.train_ds.dirs
        val_dirs = dm.val_ds.dirs
        test_dirs = dm.test_ds.dirs

        train_centers = sorted({center_by_dir[d] for d in train_dirs})
        val_centers = sorted({center_by_dir[d] for d in val_dirs})
        test_centers = sorted({center_by_dir[d] for d in test_dirs})

        if len(val_centers) != 1:
            is_valid = False
            print(f"[ERROR] Fold {fold_idx}: val has {len(val_centers)} centers: {val_centers}")

        if len(test_centers) != 1:
            is_valid = False
            print(f"[ERROR] Fold {fold_idx}: test has {len(test_centers)} centers: {test_centers}")

        if len(val_centers) == 1 and val_centers[0] in seen_val_centers:
            is_valid = False
            print(f"[ERROR] Fold {fold_idx}: center {val_centers[0]} already used as val center")

        if len(val_centers) == 1:
            seen_val_centers.add(val_centers[0])

        print(
            f"Fold {fold_idx} | center={split['center_id']} | "
            f"train={len(train_dirs)} (centers={len(train_centers)}) | "
            f"val={len(val_dirs)} (centers={len(val_centers)}) | "
            f"test={len(test_dirs)} (centers={len(test_centers)})"
        )

    if is_valid:
        print(f"[OK] All folds are center-separated and unique. Folds={len(fold_builder.fold_splits)}")
    else:
        print("[FAIL] Center-based fold validation failed")