import torch.nn as nn
from torchvision import models

def get_resnet50(num_classes=4):
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    # Freeze layers if desired, but for now we keep all trainable
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model
