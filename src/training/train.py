import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.metrics import f1_score
from src.data.loader import CLASS_NAMES, MRIDataset, load_split_subjects
from src.models import get_model


def load_config(config_path="configs/experiment.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_transforms(image_size):
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_transform, val_transform


def freeze_backbone(model, model_name):
    """Freeze backbone layers for transfer learning."""
    if model_name == 'resnet50':
        for name, param in model.named_parameters():
            if not name.startswith('fc.'):
                param.requires_grad = False
            else:
                param.requires_grad = True
    elif model_name == 'efficientnet_b0':
        for name, param in model.named_parameters():
            if not name.startswith('classifier.'):
                param.requires_grad = False
            else:
                param.requires_grad = True
    return model


def unfreeze_backbone(model, model_name):
    """Unfreeze all layers for fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device, scaler=None, use_amp=False):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device, use_amp=False):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            if use_amp:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_preds.extend(predicted.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return epoch_loss, epoch_acc, float(macro_f1)


def train_model(model_name, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_transform, val_transform = get_transforms(config["image_size"])

    splits_dir = config.get("splits_dir", "data/splits")
    train_subjects, val_subjects, _ = load_split_subjects(splits_dir)
    print(f"Loaded disjoint splits from {splits_dir}: Train={len(train_subjects)}, Val={len(val_subjects)}")

    train_dataset = MRIDataset(config["data_dir"], transform=train_transform, subject_ids=train_subjects)
    val_dataset = MRIDataset(config["data_dir"], transform=val_transform, subject_ids=val_subjects)

    num_workers = config.get("num_workers", 2 if device.type == "cuda" else 0)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False, num_workers=num_workers, pin_memory=pin_memory)

    num_classes = len(train_dataset.classes) if hasattr(train_dataset, 'classes') else 4
    model = get_model(model_name, num_classes=num_classes).to(device)

    # Freeze backbone for transfer learning (if pretrained model)
    if model_name in ['resnet50', 'efficientnet_b0'] and config.get("freeze_backbone_epochs", 0) > 0:
        model = freeze_backbone(model, model_name)
        print(f"Backbone frozen for {model_name} (first {config['freeze_backbone_epochs']} epochs)")

    # Class-weighted loss to counter severe imbalance (Non Demented dominates)
    from collections import Counter
    counts = Counter(label for _, label in train_dataset.samples)
    weights = torch.tensor(
        [len(train_dataset.samples) / counts[c] for c in range(num_classes)],
        dtype=torch.float32,
    )
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    print(f"Class weights: {weights.tolist()}")
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=config["learning_rate"])

    # AMP scaler for mixed precision training
    scaler = torch.cuda.amp.GradScaler() if config.get("use_amp", False) and device.type == 'cuda' else None
    use_amp = config.get("use_amp", False) and device.type == 'cuda'

    best_macro_f1 = -1.0
    output_dir = config["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    freeze_epochs = config.get("freeze_backbone_epochs", 0)

    for epoch in range(config["num_epochs"]):
        # Unfreeze backbone after freeze_epochs
        if epoch == freeze_epochs and model_name in ['resnet50', 'efficientnet_b0'] and freeze_epochs > 0:
            model = unfreeze_backbone(model, model_name)
            optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
            print(f"  Backbone unfrozen for {model_name} at epoch {epoch+1}")

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, use_amp)
        val_loss, val_acc, val_macro_f1 = validate(model, val_loader, criterion, device, use_amp)

        print(f"Epoch {epoch+1}/{config['num_epochs']}: "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val Macro F1: {val_macro_f1:.4f}")

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            checkpoint_path = os.path.join(output_dir, f"{model_name}_best.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'val_macro_f1': val_macro_f1,
                'model_name': model_name,
                'class_names': list(train_dataset.classes) if hasattr(train_dataset, 'classes') else list(CLASS_NAMES),
            }, checkpoint_path)
            print(f"  Saved best model to {checkpoint_path} (Macro F1: {val_macro_f1:.4f})")

    return best_macro_f1


def main():
    config = load_config()
    torch.manual_seed(config["random_seed"])

    for model_name in config["models"]:
        print(f"\n{'='*50}")
        print(f"Training {model_name}")
        print(f"{'='*50}")
        best_f1 = train_model(model_name, config)
        print(f"Best validation Macro F1 for {model_name}: {best_f1:.4f}")


if __name__ == "__main__":
    main()