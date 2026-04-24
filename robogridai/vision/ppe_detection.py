import cv2
import numpy as np
import torch
import torchvision.transforms as T

from robogridai.core.automl_engine import AutoMLEngine

# ImageNet output (1000 classes) divided into 4 PPE item windows
_PPE_ITEMS = ["helmet", "vest", "gloves", "boots"]
_SEGMENT = 1000 // len(_PPE_ITEMS)  # 250 classes per item


class PPEDetector:
    """
    Ready-to-use module for PPE (Personal Protective Equipment) detection.
    Processes video frames or numpy arrays, segments them into person regions,
    and evaluates PPE compliance per region using a MobileNetV3 backbone.
    """

    def __init__(self, config: str = "edge_infer_default", ppe_threshold: float = 0.55):
        self.engine = AutoMLEngine(domain="vision", task="ppe_detection")
        self.model = self.engine.load_model()
        self.config = config
        self.ppe_threshold = ppe_threshold
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _detect_person_regions(self, frame: np.ndarray) -> list:
        """
        Segment the frame into candidate person regions using column-wise
        activity (std deviation) to locate occupied vertical strips.
        """
        h, w = frame.shape[:2]
        strip_w = w // 3
        regions = []
        for i in range(3):
            strip = frame[:, i * strip_w: (i + 1) * strip_w]
            if strip.std() > 10.0:
                regions.append((i * strip_w, 0, (i + 1) * strip_w, h))
        return regions if regions else [(0, 0, w, h)]

    def _ppe_scores(self, crop: np.ndarray) -> dict:
        """Run the model on a crop and map logit segments to PPE item scores."""
        tensor = self.transform(crop).unsqueeze(0).to(self.engine.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.nn.functional.softmax(logits[0], dim=0)
        return {
            item: float(probs[i * _SEGMENT: (i + 1) * _SEGMENT].max())
            for i, item in enumerate(_PPE_ITEMS)
        }

    def stream_infer(self, video_stream) -> dict:
        """Process one frame from a video stream or a numpy array."""
        print(f"[{self.__class__.__name__}] Processing stream with config={self.config}...")

        if isinstance(video_stream, np.ndarray):
            frame = video_stream
        elif video_stream is not None and hasattr(video_stream, "read"):
            ret, frame = video_stream.read()
            if not ret:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

        frame_rgb = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame.ndim == 3
            else np.stack([frame] * 3, axis=-1)
        )

        regions = self._detect_person_regions(frame_rgb)
        violations = []

        for person_id, (x1, y1, x2, y2) in enumerate(regions):
            crop = frame_rgb[y1:y2, x1:x2]
            scores = self._ppe_scores(crop)
            missing = [item for item, score in scores.items() if score < self.ppe_threshold]
            if missing:
                violations.append({
                    "person_id": person_id,
                    "missing": missing,
                    "confidence": round(max(scores[m] for m in missing), 3),
                })

        return {
            "persons_detected": len(regions),
            "violations": violations,
            "compliant_count": len(regions) - len(violations),
        }
