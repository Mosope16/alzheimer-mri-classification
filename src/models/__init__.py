from .custom_cnn import CustomCNN
from .resnet import get_resnet50
from .efficientnet import get_efficientnet_b0

def get_model(model_name, num_classes=2):
    if model_name == "custom_cnn":
        return CustomCNN(num_classes=num_classes)
    elif model_name == "resnet50":
        return get_resnet50(num_classes=num_classes)
    elif model_name == "efficientnet_b0":
        return get_efficientnet_b0(num_classes=num_classes)
    else:
        raise ValueError(f"Model {model_name} not supported.")
