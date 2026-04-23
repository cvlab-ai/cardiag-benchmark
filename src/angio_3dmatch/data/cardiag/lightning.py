import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.utils.data import Subset
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from .transforms import get_transforms, AugmentationConfig
from .cardiag import CARDIAG_CLASS_MAP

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


class CARDIAGKFoldDataModule(CARDIAGDataModule):
    def __init__(self, data_root: str, batch_size: int = 4, num_workers: int = 4, cfg: AugmentationConfig = AugmentationConfig(), k_folds: int = 5, seed: int = 42, fold_index: int = 0):
        super().__init__(data_root=data_root, batch_size=batch_size, num_workers=num_workers, cfg=cfg, seed=seed)
        self.k_folds = k_folds
        self.seed = seed
        self.fold_index = fold_index
        self.all_dirs = []
        self.folds = []
        self.fold_splits = []

    def setup(self, stage=None):
        all_dirs = self._discover_all_dirs()
        self.all_dirs = all_dirs

        if len(all_dirs) == 0:
            self.folds = [[]]
            self.fold_splits = [{"train": [], "val": []}]
            self.train_ds = self._make_indexed_dataset([], get_transforms("train", cfg=self.cfg))
            self.val_ds = self._make_indexed_dataset([], get_transforms("val"))
            self.test_ds = self.val_ds
            return

        labels = self._build_multilabel_targets(all_dirs)
        self._load_or_create_folds(all_dirs, labels)

        active_fold = self.fold_index % len(self.fold_splits)
        train_indices = self.fold_splits[active_fold]["train"]
        val_indices = self.fold_splits[active_fold]["val"]

        self.train_ds = self._make_indexed_dataset(train_indices, get_transforms("train", cfg=self.cfg))
        self.val_ds = self._make_indexed_dataset(val_indices, get_transforms("val"))
        self.test_ds = self.val_ds

    def _load_or_create_folds(self, all_dirs, labels):
        import json

        fold_file = Path(self.data_root) / f"kfold_splits_k{self.k_folds}_seed{self.seed}.json"
        if fold_file.exists():
            payload = json.loads(fold_file.read_text(encoding="utf-8"))
            saved_dirs = payload.get("dirs", [])
            saved_splits = payload.get("splits", [])
            if saved_dirs == all_dirs and len(saved_splits) > 0:
                self.folds = [list(split["val"]) for split in saved_splits]
                self.fold_splits = saved_splits
                return

        n_splits = min(self.k_folds, len(all_dirs))
        if n_splits < 2:
            self.folds = [list(range(len(all_dirs)))]
            self.fold_splits = [{"train": list(range(len(all_dirs))), "val": []}]
        else:
            splitter = MultilabelStratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            self.folds = [val_idx.tolist() for _, val_idx in splitter.split(np.zeros((len(all_dirs), 1)), labels)]
            self.fold_splits = []
            for val_fold_idx, val_indices in enumerate(self.folds):
                train_indices = [idx for fold_idx, fold in enumerate(self.folds) if fold_idx != val_fold_idx for idx in fold]
                self.fold_splits.append({"train": train_indices, "val": val_indices})

        self._save_folds()

    def set_fold(self, fold_index: int):
        self.fold_index = fold_index

    def _discover_all_dirs(self):
        root = Path(self.data_root)
        return sorted([p.name for p in root.iterdir() if p.is_dir()])

    def _make_indexed_dataset(self, indices, transform):
        ds = CARDIAGIndexedDataset.__new__(CARDIAGIndexedDataset)
        ds.data_root = Path(self.data_root)
        ds.transform = transform
        ds.dirs = [self.all_dirs[idx] for idx in indices]
        return ds

    def _save_folds(self):
        import json

        fold_file = Path(self.data_root) / f"kfold_splits_k{len(self.fold_splits)}_seed{self.seed}.json"
        payload = {
            "k_folds": len(self.fold_splits),
            "seed": self.seed,
            "dirs": self.all_dirs,
            "splits": self.fold_splits,
        }
        fold_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _build_multilabel_targets(self, all_dirs):
        num_labels = max(CARDIAG_CLASS_MAP.values())
        targets = np.zeros((len(all_dirs), num_labels), dtype=np.int32)

        for i, rel_dir in enumerate(all_dirs):
            dir_path = Path(self.data_root) / rel_dir
            for class_name, class_idx in CARDIAG_CLASS_MAP.items():
                has_class_mask = any(dir_path.glob(f"{class_name}*.png"))
                if has_class_mask:
                    targets[i, class_idx - 1] = 1

        return targets

    def test_dataloader(self):
        return DataLoader(
            self.test_ds, batch_size=self.batch_size,
            shuffle=False, num_workers=self.num_workers, pin_memory=True
        )


if __name__ == "__main__":
    # K-Folds split verification
    import argparse

    def _print_fold_matrix(class_names, global_counts, fold_counts):
        col_width = 8
        class_width = max(10, max(len(name) for name in class_names))
        header = f"{'Class':>{class_width}s} | {'Global':>{col_width}s}"
        for fold_idx in range(len(fold_counts)):
            header += f" | {('Fold ' + str(fold_idx)):>{col_width}s}"
        print(header)
        print("-" * len(header))

        for class_idx, class_name in enumerate(class_names):
            row = f"{class_name:>{class_width}s} | {int(global_counts[class_idx]):>{col_width}d}"
            for fold_idx in range(len(fold_counts)):
                row += f" | {int(fold_counts[fold_idx][class_idx]):>{col_width}d}"
            print(row)
        print()

    parser = argparse.ArgumentParser(description="Validate CARDIAG k-fold splits")
    parser.add_argument("--data-root", default="data/stratified/clean", type=str)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dm = CARDIAGKFoldDataModule(
        data_root=args.data_root,
        k_folds=args.k_folds,
        seed=args.seed,
        fold_index=0,
    )
    dm.setup()

    fold_sets = [set(fold) for fold in dm.folds]
    has_intersection = False
    for i in range(len(fold_sets)):
        for j in range(i + 1, len(fold_sets)):
            intersection = fold_sets[i].intersection(fold_sets[j])
            if len(intersection) > 0:
                has_intersection = True
                print(f"[ERROR] Fold {i} intersects fold {j} on {len(intersection)} samples")

    if has_intersection:
        print("[FAIL] Folds are not disjoint")
    else:
        print("[OK] All folds are pairwise disjoint")

    covered = set().union(*fold_sets) if len(fold_sets) > 0 else set()
    print(f"Covered samples by val folds: {len(covered)}/{len(dm.all_dirs)}")

    labels = dm._build_multilabel_targets(dm.all_dirs)
    class_names = [name for name, _ in sorted(CARDIAG_CLASS_MAP.items(), key=lambda x: x[1])]
    class_counts = labels.sum(axis=0).astype(int)
    present = int((class_counts > 0).sum())
    fold_class_counts = []

    print(f"Classes present globally: {present}/{len(class_counts)}")

    for fold_idx, val_indices in enumerate(dm.folds):
        val_labels = labels[val_indices] if len(val_indices) > 0 else np.zeros((0, labels.shape[1]), dtype=labels.dtype)
        val_counts = val_labels.sum(axis=0).astype(int) if len(val_indices) > 0 else np.zeros(labels.shape[1], dtype=int)
        val_present = int((val_counts > 0).sum())
        fold_class_counts.append(val_counts)
        print(f"Fold {fold_idx}: val_samples={len(val_indices)} val_classes_present={val_present}/{len(val_counts)}")

    _print_fold_matrix(class_names, class_counts, fold_class_counts)