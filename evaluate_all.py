import os
import json
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.loader import MRIDataset, load_split_subjects
from src.models import get_model
from src.evaluation.metrics import compute_metrics, print_metrics


def save_confusion_matrix_plot(cm, class_names, model_name, output_path):
    """Save a confusion matrix heatmap PNG without requiring a display backend."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_array = np.array(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_array, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=f"Confusion Matrix — {model_name}",
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm_array.max() / 2.0 if cm_array.size else 0.0
    for i in range(cm_array.shape[0]):
        for j in range(cm_array.shape[1]):
            ax.text(
                j,
                i,
                format(cm_array[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm_array[i, j] > thresh else "black",
            )

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_model(model_name, checkpoint_path, test_subjects, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"Evaluating {model_name} on test set")
    print(f"{'='*60}")

    val_transform = transforms.Compose([
        transforms.Resize((config["image_size"], config["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    test_dataset = MRIDataset(config["data_dir"], transform=val_transform, subject_ids=test_subjects)
    num_workers = config.get("num_workers", 2 if device.type == "cuda" else 0)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    class_names = test_dataset.classes
    model = get_model(model_name, num_classes=len(class_names)).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    metrics = compute_metrics(model, test_loader, device, class_names=class_names)
    print_metrics(metrics, class_names)

    zero_support = [name for name, vals in metrics['per_class'].items() if vals['support'] == 0]
    if zero_support:
        print(f"\nWARNING: Test split has 0 samples for class(es): {', '.join(zero_support)}")

    return metrics, class_names


def main():
    with open("configs/experiment.yaml", "r") as f:
        config = yaml.safe_load(f)

    splits_dir = config.get("splits_dir", "data/splits")
    results_dir = config.get("results_dir", "results")
    metrics_dir = os.path.join(results_dir, "metrics")
    figures_dir = os.path.join(results_dir, "figures")
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    _, _, test_subjects = load_split_subjects(splits_dir)
    print(f"Test subjects: {len(test_subjects)} (verified disjoint from train & val)")

    checkpoints = {
        "custom_cnn": os.path.join(config["output_dir"], "custom_cnn_best.pth"),
        "resnet50": os.path.join(config["output_dir"], "resnet50_best.pth"),
        "efficientnet_b0": os.path.join(config["output_dir"], "efficientnet_b0_best.pth"),
    }

    all_results = {}
    for model_name, checkpoint_path in checkpoints.items():
        if os.path.exists(checkpoint_path):
            metrics, class_names = evaluate_model(model_name, checkpoint_path, test_subjects, config)
            all_results[model_name] = metrics
            cm_path = os.path.join(figures_dir, f"{model_name}_confusion_matrix.png")
            save_confusion_matrix_plot(metrics["confusion_matrix"], class_names, model_name, cm_path)
            print(f"Saved confusion matrix plot to {cm_path}")
        else:
            print(f"Checkpoint not found: {checkpoint_path}")

    metrics_path = os.path.join(metrics_dir, "evaluation_results.json")
    with open(metrics_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved evaluation metrics to {metrics_path}")

    print("\n\n" + "="*60)
    print("SUMMARY COMPARISON")
    print("="*60)
    print(f"{'Model':<20} {'Accuracy':>10} {'Macro F1':>10} {'Weighted F1':>10}")
    print("-"*60)
    for model_name, metrics in all_results.items():
        print(f"{model_name:<20} {metrics['accuracy']:>10.4f} {metrics['macro']['f1']:>10.4f} {metrics['weighted']['f1']:>10.4f}")


if __name__ == "__main__":
    main()
