import os
import random
from pathlib import Path

def create_cardiag_splits(data_root="data/cardiag", split_ratio=0.6, seed=42):
    random.seed(seed)
    data_path = Path(data_root)
    
    all_dirs = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    random.shuffle(all_dirs)
    
    split_idx = int(len(all_dirs) * split_ratio)
    train_dirs = all_dirs[:split_idx]
    test_dirs = all_dirs[split_idx:]
    
    with open(data_path / "train_split.txt", "w") as f:
        f.write("\n".join(train_dirs))
        
    with open(data_path / "test_split.txt", "w") as f:
        f.write("\n".join(test_dirs))
        
    print(f"Created splits: {len(train_dirs)} Train | {len(test_dirs)} Test")

if __name__ == "__main__":
    create_cardiag_splits()
