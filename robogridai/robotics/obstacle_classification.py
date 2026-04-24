import numpy as np
import torch

from robogridai.core.automl_engine import AutoMLEngine

_OBSTACLE_TYPES = {0: "static_wall", 1: "dynamic_human", 2: "dynamic_vehicle", 3: "equipment"}
_URGENCY = {"static_wall": "medium", "dynamic_human": "high", "dynamic_vehicle": "high", "equipment": "low"}


def _point_cloud_features(points) -> np.ndarray:
    """Extract 10 geometric features from a list of [x, y, z] points."""
    pts = np.array(points, dtype=np.float32)
    if pts.ndim == 1:
        pts = pts.reshape(-1, 1)
    if pts.ndim != 2 or pts.shape[1] < 2:
        return np.zeros(10, dtype=np.float32)

    height_range = float(pts[:, -1].max() - pts[:, -1].min()) if pts.shape[1] >= 3 else 0.0
    centroid = pts.mean(axis=0)
    spread = float(pts.std())
    density = len(pts) / max(1.0, spread)
    mean_dist = float(np.linalg.norm(pts - centroid, axis=1).mean())
    velocity_est = float(pts.std(axis=0).mean())

    feats = np.array(
        [height_range, density, mean_dist, spread, velocity_est,
         float(centroid[0]) if len(centroid) > 0 else 0.0,
         float(centroid[1]) if len(centroid) > 1 else 0.0,
         len(pts) / 1000.0, 0.0, 0.0],
        dtype=np.float32,
    )
    scales = np.array([3.0, 100.0, 5.0, 2.0, 2.0, 10.0, 10.0, 1.0, 1.0, 1.0], dtype=np.float32)
    return np.clip(feats / scales, 0.0, 1.0)


def _image_features(img: np.ndarray) -> np.ndarray:
    """Extract 10 statistical features from an image array for tabular inference."""
    arr = img.astype(np.float32) / 255.0
    channels = arr.reshape(-1, arr.shape[-1]) if arr.ndim == 3 else arr.reshape(-1, 1)
    ch_means = channels.mean(axis=0)[:3] if channels.shape[1] >= 3 else np.pad(channels.mean(axis=0), (0, 3 - channels.shape[1]))
    ch_stds = channels.std(axis=0)[:3] if channels.shape[1] >= 3 else np.pad(channels.std(axis=0), (0, 3 - channels.shape[1]))
    gray = arr.mean(axis=-1) if arr.ndim == 3 else arr
    variance = float(gray.var())
    aspect = arr.shape[1] / max(1, arr.shape[0]) if arr.ndim >= 2 else 1.0
    feats = np.array(
        list(ch_means) + list(ch_stds) + [variance, aspect, 0.0, 0.0],
        dtype=np.float32,
    )
    return np.clip(feats[:10], 0.0, 1.0)


class ObstacleClassifier:
    """
    Classifies obstacles in a robot's path for intelligent navigation routing.
    Accepts LiDAR point clouds (list of [x,y,z]) or camera image arrays.
    """

    def __init__(self, lidar_mode: bool = True):
        self.engine = AutoMLEngine(domain="robotics", task="obstacle_classification")
        self.model = self.engine.load_model()
        self.lidar_mode = lidar_mode

    def classify(self, point_cloud_or_image) -> dict:
        print(f"[{self.__class__.__name__}] Classifying obstacle (lidar_mode={self.lidar_mode})...")

        if self.lidar_mode or isinstance(point_cloud_or_image, (list, tuple)):
            feats = _point_cloud_features(point_cloud_or_image)
        elif isinstance(point_cloud_or_image, np.ndarray):
            feats = _image_features(point_cloud_or_image)
        else:
            feats = np.zeros(10, dtype=np.float32)

        tensor = torch.tensor(feats).unsqueeze(0).to(self.engine.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.nn.functional.softmax(logits[0], dim=0)

        obstacle_type = _OBSTACLE_TYPES[int(probs.argmax())]
        confidence = float(probs.max())

        return {
            "obstacle_type": obstacle_type,
            "avoidance_urgency": _URGENCY[obstacle_type],
            "confidence": round(confidence, 4),
        }
