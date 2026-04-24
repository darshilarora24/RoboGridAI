import cv2
import numpy as np
import torch
import torchvision.transforms as T

from robogridai.core.automl_engine import AutoMLEngine

_TARGET_LABELS = {0: "forklift", 1: "person", 2: "pallet", 3: "vehicle"}
_MAX_HISTORY = 10
_MAX_CENTROID_DIST = 80  # pixels — max distance to associate a detection to an existing track


class ObjectTracker:
    """
    Centroid-based multi-object tracker for edge deployment.
    Uses a 2x2 sliding grid for lightweight detection, associates
    detections to tracks by nearest centroid, and estimates velocity
    from position history.
    """

    def __init__(self, target_classes: list = None, iou_threshold: float = 0.3):
        self.engine = AutoMLEngine(domain="vision", task="tracking")
        self.model = self.engine.load_model()
        self.target_classes = target_classes or ["all"]
        self.iou_threshold = iou_threshold
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self._next_id = 100
        self._tracks: dict = {}  # track_id -> {centroid, history, class}

    def _detect(self, frame: np.ndarray) -> list:
        """Run model on 2x2 grid crops; return list of detection dicts."""
        h, w = frame.shape[:2]
        detections = []
        for row in range(2):
            for col in range(2):
                x1, y1 = col * w // 2, row * h // 2
                x2, y2 = (col + 1) * w // 2, (row + 1) * h // 2
                crop = frame[y1:y2, x1:x2]
                if crop.std() < 5.0:
                    continue
                tensor = self.transform(crop).unsqueeze(0).to(self.engine.device)
                with torch.no_grad():
                    probs = torch.nn.functional.softmax(self.model(tensor)[0], dim=0)
                conf = float(probs.max())
                label = _TARGET_LABELS[int(probs.argmax()) % len(_TARGET_LABELS)]
                if self.target_classes != ["all"] and label not in self.target_classes:
                    continue
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                detections.append({"centroid": (cx, cy), "class": label, "conf": conf})
        return detections

    def _velocity(self, track_id: int, new_pos: tuple) -> float:
        history = self._tracks.get(track_id, {}).get("history", [])
        if len(history) < 1:
            return 0.0
        return round(float(np.linalg.norm(np.array(new_pos) - np.array(history[-1]))), 2)

    def track_frame(self, frame_data) -> list:
        """Associate detections in frame_data to persistent tracks and return track list."""
        print(f"[{self.__class__.__name__}] Tracking targets: {self.target_classes}...")

        if isinstance(frame_data, np.ndarray):
            frame = frame_data
        else:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

        frame_rgb = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame.ndim == 3
            else np.stack([frame] * 3, axis=-1)
        )

        detections = self._detect(frame_rgb)
        assigned_ids: set = set()
        results = []

        for det in detections:
            # Find nearest unassigned track
            best_id, best_dist = None, float("inf")
            for tid, track in self._tracks.items():
                if tid in assigned_ids:
                    continue
                d = float(np.linalg.norm(np.array(det["centroid"]) - np.array(track["centroid"])))
                if d < best_dist:
                    best_dist, best_id = d, tid

            if best_id is not None and best_dist < _MAX_CENTROID_DIST:
                tid = best_id
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = {"history": [], "centroid": det["centroid"], "class": det["class"]}

            assigned_ids.add(tid)
            vel = self._velocity(tid, det["centroid"])

            track = self._tracks[tid]
            track["history"].append(det["centroid"])
            if len(track["history"]) > _MAX_HISTORY:
                track["history"].pop(0)
            track["centroid"] = det["centroid"]
            track["class"] = det["class"]

            results.append({
                "track_id": tid,
                "class": det["class"],
                "velocity": vel,
                "position": det["centroid"],
                "confidence": round(det["conf"], 3),
            })

        # Remove stale tracks not seen this frame
        active_ids = {r["track_id"] for r in results}
        for tid in list(self._tracks.keys()):
            if tid not in active_ids:
                del self._tracks[tid]

        return results
