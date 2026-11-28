import torch
import torch.nn as nn
import numpy as np
import cv2

try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    HAS_PYTORCH_GRAD_CAM = True
except ImportError:
    HAS_PYTORCH_GRAD_CAM = False


def get_target_layer(model, model_name):
    """Retrieve default target layer for Grad-CAM based on model architecture."""
    if model_name == "custom_cnn":
        return model.features[-1]
    elif model_name == "resnet50":
        return model.layer4[-1]
    elif model_name == "efficientnet_b0":
        return model.features[-1]
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


class SimpleGradCAM:
    """Fallback Grad-CAM implementation using standard PyTorch hooks."""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        loss = output[0, target_class]
        loss.backward()

        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam = cam.squeeze().cpu().detach().numpy()
        cam = cv2.resize(cam, (input_tensor.shape[2], input_tensor.shape[3]))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def generate_gradcam(model, model_name, input_tensor, target_category=None):
    """Generate Grad-CAM heatmap array for input tensor image."""
    target_layer = get_target_layer(model, model_name)

    if HAS_PYTORCH_GRAD_CAM:
        targets = [ClassifierOutputTarget(target_category)] if target_category is not None else None
        cam_extractor = GradCAM(model=model, target_layers=[target_layer])
        grayscale_cam = cam_extractor(input_tensor=input_tensor, targets=targets)
        return grayscale_cam[0]
    else:
        gradcam = SimpleGradCAM(model, target_layer)
        return gradcam.generate(input_tensor, target_class=target_category)
