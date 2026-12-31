import torch
from src.models.model_loader import get_model

def test_models():
    for model_name in ['custom_cnn', 'resnet50', 'efficientnet_b0']:
        print(f"Testing {model_name}...")
        model = get_model(model_name, num_classes=3)
        dummy_input = torch.randn(1, 3, 224, 224)
        output = model(dummy_input)
        print(f"Output shape: {output.shape}")
        assert output.shape == (1, 3)
        print(f"{model_name} passed!")

if __name__ == "__main__":
    test_models()
