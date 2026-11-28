import os
import json
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class AlzheimerDataset(Dataset):
    def __init__(self, data_dir, split_file, transform=None):
        self.data_dir = data_dir
        self.transform = transform

        # Load subject IDs from the split file
        with open(split_file, 'r') as f:
            self.subjects = set(json.load(f))

        self.samples = []
        self.classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        # Build samples list for subjects in this split
        for cls_name in self.classes:
            cls_dir = os.path.join(data_dir, cls_name)
            for filename in os.listdir(cls_dir):
                if filename.endswith(".jpg"):
                    subject_id = f"{filename.split('_')[0]}_{filename.split('_')[1]}"
                    if subject_id in self.subjects:
                        self.samples.append((os.path.join(cls_dir, filename), self.class_to_idx[cls_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, label
