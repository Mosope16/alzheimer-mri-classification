import os
import random
from torch.utils.data import DataLoader
from torchvision import transforms
from src.data.loader import MRIDataset, get_subject_split

def test_loader():
    data_dir = "data/Data"
    if not os.path.exists(data_dir):
        print(f"Data directory {data_dir} does not exist.")
        return

    print("Testing subject-level split...")
    train_subjects, val_subjects = get_subject_split(data_dir, train_split=0.8)
    print(f"Total train subjects: {len(train_subjects)}")
    print(f"Total val subjects: {len(val_subjects)}")

    # Ensure no overlap
    intersection = train_subjects.intersection(val_subjects)
    assert len(intersection) == 0, "Data leakage detected: subjects overlap between train and val!"
    print("Subject split verified: No overlap between train and val subjects.")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    print("Initializing train dataset...")
    train_dataset = MRIDataset(root_dir=data_dir, transform=transform, subject_ids=train_subjects)
    print(f"Train dataset samples: {len(train_dataset)}")

    if len(train_dataset) > 0:
        dataloader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        images, labels = next(iter(dataloader))
        print(f"Batch images shape: {images.shape}")
        print(f"Batch labels: {labels}")
        print("Dataset and DataLoader test passed successfully!")

if __name__ == "__main__":
    test_loader()
