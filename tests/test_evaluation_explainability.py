import os
from collections import Counter
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from src.data.loader import CLASS_MERGE, CLASS_NAMES, load_split_subjects
from src.models.custom_cnn import CustomCNN
from src.models.cnn import CustomCNN as CanonicalCustomCNN
from src.evaluation.metrics import compute_metrics
from src.explainability.gradcam import generate_gradcam


def test_compute_metrics():
    num_classes = len(CLASS_NAMES)
    model = CustomCNN(num_classes=num_classes)
    model.eval()

    images = torch.randn(6, 3, 224, 224)
    labels = torch.tensor([0, 1, 2, 0, 1, 2])
    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(dataset, batch_size=3)

    device = torch.device("cpu")
    metrics = compute_metrics(model, dataloader, device, class_names=CLASS_NAMES)

    assert "accuracy" in metrics
    assert "confusion_matrix" in metrics
    assert "per_class" in metrics
    assert len(metrics["per_class"]) == num_classes
    assert metrics["accuracy"] >= 0.0 and metrics["accuracy"] <= 1.0
    print("compute_metrics test passed.")


def test_gradcam_generation():
    model = CustomCNN(num_classes=len(CLASS_NAMES))
    model.eval()

    input_tensor = torch.randn(1, 3, 224, 224)
    cam = generate_gradcam(model, "custom_cnn", input_tensor, target_category=0)

    assert isinstance(cam, np.ndarray)
    assert cam.shape == (224, 224)
    assert cam.min() >= 0.0 and cam.max() <= 1.0
    print("generate_gradcam test passed.")


def test_class_names_match_data_dirs():
    data_dir = "data/Data"
    if os.path.isdir(data_dir):
        disk_classes = sorted({
            CLASS_MERGE.get(d, d)
            for d in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, d))
        })
        assert CLASS_NAMES == disk_classes, f"{CLASS_NAMES} != {disk_classes}"
    assert CustomCNN is CanonicalCustomCNN


def test_splits_are_disjoint_and_stratified():
    if os.path.isdir("data/splits") and os.path.isdir("data/Data"):
        train_s, val_s, test_s = load_split_subjects("data/splits")
        assert len(train_s & val_s) == 0
        assert len(train_s & test_s) == 0
        assert len(val_s & test_s) == 0

        subj_to_cls = {}
        for folder in os.listdir("data/Data"):
            cls_dir = os.path.join("data/Data", folder)
            if os.path.isdir(cls_dir):
                target = CLASS_MERGE.get(folder, folder)
                for fn in os.listdir(cls_dir):
                    if fn.endswith((".jpg", ".jpeg", ".png")):
                        subj_to_cls[fn[:9]] = target

        for name, split in [("train", train_s), ("val", val_s), ("test", test_s)]:
            counts = Counter(subj_to_cls[s] for s in split)
            for cls in CLASS_NAMES:
                assert counts[cls] > 0, f"{name} split has 0 subjects for {cls}"


if __name__ == "__main__":
    test_compute_metrics()
    test_gradcam_generation()
    test_class_names_match_data_dirs()
    test_splits_are_disjoint_and_stratified()
    print("All evaluation & explainability tests passed!")
