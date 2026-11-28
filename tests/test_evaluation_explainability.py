import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from src.models.custom_cnn import CustomCNN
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
    class_names = ["Non Demented", "Very Mild", "Mild", "Moderate"]
    metrics = compute_metrics(model, dataloader, device, class_names=class_names)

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


if __name__ == "__main__":
    test_compute_metrics()
    test_gradcam_generation()
    print("All evaluation & explainability tests passed!")
