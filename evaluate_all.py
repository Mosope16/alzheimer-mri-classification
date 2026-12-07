import os
import json
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.loader import MRIDataset
from src.models import get_model
from src.evaluation.metrics import compute_metrics, print_metrics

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
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=0)
    
    num_classes = len(test_dataset.classes) if hasattr(test_dataset, 'classes') else 4
    model = get_model(model_name, num_classes=num_classes).to(device)
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    class_names = sorted([d for d in os.listdir(config["data_dir"]) if os.path.isdir(os.path.join(config["data_dir"], d))])
    metrics = compute_metrics(model, test_loader, device, class_names=class_names)
    print_metrics(metrics, class_names)
    
    return metrics

def main():
    with open("configs/experiment.yaml", "r") as f:
        import yaml
        config = yaml.safe_load(f)
    
    with open("data/splits/test.json", "r") as f:
        test_subjects = set(json.load(f))
    
    print(f"Test subjects: {len(test_subjects)}")
    
    checkpoints = {
        "custom_cnn": "models/checkpoints/custom_cnn_best.pth",
        "resnet50": "models/checkpoints/resnet50_best.pth",
        "efficientnet_b0": "models/checkpoints/efficientnet_b0_best.pth",
    }
    
    all_results = {}
    for model_name, checkpoint_path in checkpoints.items():
        if os.path.exists(checkpoint_path):
            metrics = evaluate_model(model_name, checkpoint_path, test_subjects, config)
            all_results[model_name] = metrics
        else:
            print(f"Checkpoint not found: {checkpoint_path}")
    
    print("\n\n" + "="*60)
    print("SUMMARY COMPARISON")
    print("="*60)
    print(f"{'Model':<20} {'Accuracy':>10} {'Macro F1':>10} {'Weighted F1':>10}")
    print("-"*60)
    for model_name, metrics in all_results.items():
        print(f"{model_name:<20} {metrics['accuracy']:>10.4f} {metrics['macro']['f1']:>10.4f} {metrics['weighted']['f1']:>10.4f}")

if __name__ == "__main__":
    main()
