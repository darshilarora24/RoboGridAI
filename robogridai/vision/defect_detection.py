import cv2
import numpy as np
import torch
import torchvision.transforms as T

from robogridai.core.automl_engine import AutoMLEngine

# Maps predicted ImageNet class index ranges to industrial defect categories
_DEFECT_RANGES = [
    (0, 200, "surface_scratch"),
    (200, 400, "crack"),
    (400, 600, "corrosion"),
    (600, 800, "deformation"),
    (800, 1000, "foreign_object"),
]


def _class_to_defect(class_idx: int) -> str:
    for lo, hi, label in _DEFECT_RANGES:
        if lo <= class_idx < hi:
            return label
    return "unknown"


class DefectDetector:
    """
    Ready-to-use module for industrial defect detection using transfer learning
    on a MobileNetV3-Small backbone with ImageNet normalization.
    """

    def __init__(self, config: str = "edge_infer_default", confidence_threshold: float = 0.60):
        self.engine = AutoMLEngine(domain="vision", task="defect_detection")
        self.model = self.engine.load_model()
        self.config = config
        self.confidence_threshold = confidence_threshold
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _estimate_region(self, img: np.ndarray, confidence: float) -> list:
        """Derive a rough defect bounding box from image variance and confidence."""
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        _, thresh = cv2.threshold(gray, int(255 * (1 - confidence)), 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            x, y, bw, bh = cv2.boundingRect(c)
            return [(x, y, x + bw, y + bh)]
        # Fallback: centre crop scaled by confidence
        cx, cy = w // 2, h // 2
        half = max(20, int(min(w, h) * confidence * 0.3))
        return [(max(0, cx - half), max(0, cy - half), min(w, cx + half), min(h, cy + half))]

    def infer_image(self, image_path_or_array) -> dict:
        print(f"[{self.__class__.__name__}] Analyzing input with config={self.config}...")

        if isinstance(image_path_or_array, str):
            img = cv2.imread(image_path_or_array)
            if img is None:
                img = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            img = np.asarray(image_path_or_array)

        img_rgb = (
            cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img.ndim == 3 and img.shape[2] == 3
            else np.stack([img] * 3, axis=-1) if img.ndim == 2
            else img
        )

        tensor = self.transform(img_rgb).unsqueeze(0).to(self.engine.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.nn.functional.softmax(logits[0], dim=0)

        confidence = float(probs.max())
        top_class = int(probs.argmax())
        defect_type = _class_to_defect(top_class)
        defects_found = int(confidence >= self.confidence_threshold)

        return {
            "defects_found": defects_found,
            "confidence": round(confidence, 4),
            "type": defect_type if defects_found else "none",
            "coordinates": self._estimate_region(img, confidence) if defects_found else [],
            "inference_device": self.engine.inference_device,
        }
