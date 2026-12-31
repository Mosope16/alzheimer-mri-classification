import os
import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from src.data.loader import CLASS_NAMES, load_split_subjects
from src.models.custom_cnn import CustomCNN
from src.models.cnn import CustomCNN as CanonicalCustomCNN
from src.evaluation.metrics import compute_metrics
from src.explainability.gradcam import generate_gradcam


def test_compute_metrics():
    model = CustomCNN(num_classes=4)
    model.eval()

    images = torch.randn(8, 3, 224, 224)
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(dataset, batch_size=4)

    device = torch.device("cpu")
    metrics = compute_metrics(model, dataloader, device, class_names=CLASS_NAMES)

    assert "accuracy" in metrics
    assert "confusion_matrix" in metrics
    assert "per_class" in metrics
    assert len(metrics["per_class"]) == 4
    assert metrics["accuracy"] >= 0.0 and metrics["accuracy"] <= 1.0
    print("compute_metrics test passed.")


def test_gradcam_generation():
    model = CustomCNN(num_classes=4)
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
        disk_classes = sorted(
            d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))
        )
        assert CLASS_NAMES == disk_classes, f"{CLASS_NAMES} != {disk_classes}"
    assert CustomCNN is CanonicalCustomCNN


def test_splits_are_disjoint():
    if os.path.isdir("data/splits"):
        train_s, val_s, test_s = load_split_subjects("data/splits")
        assert len(train_s & val_s) == 0
        assert len(train_s & test_s) == 0
        assert len(val_s & test_s) == 0


if __name__ == "__main__":
    test_compute_metrics()
    test_gradcam_generation()
    test_class_names_match_data_dirs()
    test_splits_are_disjoint()
    print("All evaluation & explainability tests passed!")
