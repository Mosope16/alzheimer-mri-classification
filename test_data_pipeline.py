import torch
from src.data.dataset import AlzheimerDataset
from src.data.preprocessing import get_transforms
import os
import json

def sanity_check():
    data_dir = "data/Data"
    splits_dir = "data/splits"

    # Check splits
    for split in ["train", "val", "test"]:
        path = os.path.join(splits_dir, f"{split}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Split file missing: {path}")

    # Check dataset loader
    train_dataset = AlzheimerDataset(
        data_dir=data_dir,
        split_file=os.path.join(splits_dir, "train.json"),
        transform=get_transforms(is_training=False)
    )

    print(f"Dataset successfully loaded with {len(train_dataset)} samples.")

    # Check a sample
    image, label = train_dataset[0]
    print(f"Sample image shape: {image.shape}, label: {label}")

    print("Sanity check passed.")

if __name__ == "__main__":
    sanity_check()
