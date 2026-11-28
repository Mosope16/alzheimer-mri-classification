import torchvision.transforms as transforms

# Standard preprocessing for pretrained models (like ResNet50/EfficientNet)
# Images will be resized, converted to tensor, and normalized using ImageNet statistics.

def get_transforms(is_training=False):
    transform_list = [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], # ImageNet mean
            std=[0.229, 0.224, 0.225]   # ImageNet std
        )
    ]

    if is_training:
        # Minimal augmentation to prevent overfitting
        transform_list.insert(0, transforms.RandomHorizontalFlip())

    return transforms.Compose(transform_list)
