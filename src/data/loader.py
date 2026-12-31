import os
import json
import random
import torch
from torch.utils.data import Dataset
from PIL import Image

# Canonical alphabetical order matching merged classes (Moderate Dementia -> Mild Dementia)
CLASS_MERGE = {"Moderate Dementia": "Mild Dementia"}
CLASS_NAMES = [
    "Mild Dementia",
    "Non Demented",
    "Very mild Dementia",
]


def load_split_subjects(splits_dir="data/splits"):
    """Load disjoint train/val/test subject ID sets from JSON split files."""
    splits = {}
    for name in ("train", "val", "test"):
        path = os.path.join(splits_dir, f"{name}.json")
        with open(path, "r") as f:
            splits[name] = set(json.load(f))

    train_val = splits["train"] & splits["val"]
    train_test = splits["train"] & splits["test"]
    val_test = splits["val"] & splits["test"]
    if train_val or train_test or val_test:
        raise ValueError(
            f"Subject leakage detected across splits in {splits_dir}: "
            f"train∩val={len(train_val)}, train∩test={len(train_test)}, val∩test={len(val_test)}"
        )
    return splits["train"], splits["val"], splits["test"]


class MRIDataset(Dataset):
    def __init__(self, root_dir, transform=None, subject_ids=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        self.classes = list(CLASS_NAMES)
        class_to_idx = {name: i for i, name in enumerate(self.classes)}
        folders = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])

        for folder_name in folders:
            target_class = CLASS_MERGE.get(folder_name, folder_name)
            if target_class not in class_to_idx:
                continue
            class_path = os.path.join(root_dir, folder_name)
            label = class_to_idx[target_class]
            for filename in os.listdir(class_path):
                if filename.endswith(('.jpg', '.jpeg', '.png')):
                    subject_id = filename[:9]
                    if subject_ids is None or subject_id in subject_ids:
                        self.samples.append((os.path.join(class_path, filename), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label

def get_subject_split(root_dir, train_split=0.8):
    classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    all_subjects = set()
    for class_name in classes:
        class_path = os.path.join(root_dir, class_name)
        for filename in os.listdir(class_path):
            if filename.endswith(('.jpg', '.jpeg', '.png')):
                all_subjects.add(filename[:9])

    subjects = sorted(list(all_subjects))
    random.seed(42)
    random.shuffle(subjects)

    split_idx = int(len(subjects) * train_split)
    train_subjects = set(subjects[:split_idx])
    val_subjects = set(subjects[split_idx:])

    return train_subjects, val_subjects
