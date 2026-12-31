import base64
import io
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Dict, List, Optional, Tuple

from src.data.loader import CLASS_NAMES
from src.models import get_model
from src.explainability.gradcam import generate_gradcam


class ModelPredictor:
    """Handles model loading, inference, and Grad-CAM generation."""

    def __init__(self, checkpoint_dir: str = "models/checkpoints"):
        self.checkpoint_dir = checkpoint_dir
        self.device = torch.device("cpu")
        self.models: Dict[str, torch.nn.Module] = {}
        self.class_names = list(CLASS_NAMES)
        self.transform = self._get_transform()
        self._load_models()

    def _get_transform(self):
        from torchvision import transforms
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _load_models(self):
        """Load all available model checkpoints."""
        import os
        model_names = ["custom_cnn", "resnet50", "efficientnet_b0"]

        for model_name in model_names:
            checkpoint_path = os.path.join(self.checkpoint_dir, f"{model_name}_best.pth")
            if os.path.exists(checkpoint_path):
                try:
                    checkpoint = torch.load(checkpoint_path, map_location=self.device)
                    model = get_model(model_name, num_classes=len(self.class_names))
                    model.load_state_dict(checkpoint['model_state_dict'])
                    model.to(self.device)
                    model.eval()
                    self.models[model_name] = model
                    print(f"Loaded {model_name} from {checkpoint_path}")
                except Exception as e:
                    print(f"Failed to load {model_name}: {e}")
            else:
                print(f"Checkpoint not found: {checkpoint_path}")

    def get_available_models(self) -> List[str]:
        """Return list of loaded model names."""
        return list(self.models.keys())

    def _preprocess_image(self, image_b64: str) -> torch.Tensor:
        """Decode base64 image and apply transforms."""
        image_data = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        return tensor

    def _tensor_to_numpy_image(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert tensor to numpy array for Grad-CAM visualization."""
        img = tensor.squeeze().cpu().numpy()
        img = img.transpose(1, 2, 0)
        img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        img = np.clip(img, 0, 1)
        return img

    def predict(self, image_b64: str, model_name: str = "custom_cnn") -> Dict:
        """Run inference on a single image."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not available. Available: {list(self.models.keys())}")

        model = self.models[model_name]
        input_tensor = self._preprocess_image(image_b64)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
            predicted_idx = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_idx])

        probs_dict = {self.class_names[i]: float(probabilities[i]) for i in range(len(self.class_names))}

        return {
            "predicted_class": self.class_names[predicted_idx],
            "confidence": confidence,
            "probabilities": probs_dict,
        }

    def generate_gradcam(self, image_b64: str, model_name: str = "custom_cnn", target_class: Optional[int] = None) -> Tuple[np.ndarray, str, float]:
        """Generate Grad-CAM heatmap for an image."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not available. Available: {list(self.models.keys())}")

        model = self.models[model_name]
        input_tensor = self._preprocess_image(image_b64)

        cam = generate_gradcam(model, model_name, input_tensor, target_category=target_class)

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
            predicted_idx = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_idx])

        return cam, self.class_names[predicted_idx], confidence


predictor = ModelPredictor()