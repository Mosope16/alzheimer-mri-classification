import torch
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, classification_report


def compute_metrics(model, dataloader, device, class_names=None):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    num_classes = len(class_names) if class_names is not None else 4
    labels_list = list(range(num_classes))

    cm = confusion_matrix(all_labels, all_preds, labels=labels_list)
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=labels_list, average=None, zero_division=0
    )

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, labels=labels_list, average='macro', zero_division=0
    )
    micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, labels=labels_list, average='micro', zero_division=0
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, labels=labels_list, average='weighted', zero_division=0
    )

    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
            'support': int(support[i]),
        }

    report = classification_report(all_labels, all_preds, labels=labels_list, target_names=class_names, zero_division=0, output_dict=True)

    return {
        'confusion_matrix': cm.tolist(),
        'per_class': per_class,
        'macro': {'precision': macro_precision, 'recall': macro_recall, 'f1': macro_f1},
        'micro': {'precision': micro_precision, 'recall': micro_recall, 'f1': micro_f1},
        'weighted': {'precision': weighted_precision, 'recall': weighted_recall, 'f1': weighted_f1},
        'accuracy': float((all_preds == all_labels).mean()),
        'classification_report': report,
    }


def print_metrics(metrics, class_names=None):
    print("\n" + "=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)
    print(f"\nOverall Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro']['f1']:.4f}")
    print(f"Micro F1: {metrics['micro']['f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted']['f1']:.4f}")

    print("\nPer-Class Metrics:")
    print("-" * 60)
    print(f"{'Class':<20} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("-" * 60)
    for name, vals in metrics['per_class'].items():
        print(f"{name:<20} {vals['precision']:>10.4f} {vals['recall']:>10.4f} {vals['f1']:>10.4f} {vals['support']:>10}")

    print("\nConfusion Matrix:")
    print(np.array(metrics['confusion_matrix']))


if __name__ == "__main__":
    pass