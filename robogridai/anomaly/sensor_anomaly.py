import numpy as np
import torch

from robogridai.core.automl_engine import AutoMLEngine

_ANOMALY_THRESHOLD = 0.75


class SensorAnomalyDetector:
    """
    Unsupervised cross-domain anomaly detection using unlabeled sensor data.
    Maintains a running Welford mean/variance for each sensor dimension and
    combines Z-score statistics with a lightweight neural model score.
    """

    def __init__(self, sensors: list):
        self.engine = AutoMLEngine(domain="anomaly", task="sensor_anomaly")
        self.model = self.engine.load_model()
        self.sensors = sensors
        self._n = 0
        self._mean: np.ndarray | None = None
        self._M2: np.ndarray | None = None  # for Welford variance

    def _update_stats(self, x: np.ndarray):
        """Welford online algorithm for running mean and variance."""
        if self._mean is None:
            self._mean = np.zeros(len(x), dtype=np.float64)
            self._M2 = np.zeros(len(x), dtype=np.float64)
        self._n += 1
        delta = x - self._mean
        self._mean += delta / self._n
        delta2 = x - self._mean
        self._M2 += delta * delta2

    def _z_score(self, x: np.ndarray) -> float:
        """Return mean absolute Z-score across all dimensions."""
        if self._n < 2:
            return 0.0
        var = self._M2 / (self._n - 1)
        std = np.sqrt(np.maximum(var, 1e-8))
        z = np.abs((x - self._mean) / std)
        return float(z.mean())

    def _to_feature_tensor(self, data_vector: list) -> torch.Tensor:
        """Pad or truncate data_vector to 10 features and normalise."""
        x = np.array(data_vector, dtype=np.float32)
        if len(x) < 10:
            x = np.pad(x, (0, 10 - len(x)))
        else:
            x = x[:10]
        # Robust normalisation: apply running stats only over the sensor dims we track
        x10 = x.copy()
        if self._n >= 2 and self._mean is not None:
            n_stats = len(self._mean)
            std = np.sqrt(np.maximum(self._M2 / (self._n - 1), 1e-8))
            x10[:n_stats] = np.clip((x[:n_stats] - self._mean) / std, -3.0, 3.0) / 3.0
        else:
            peak = np.abs(x10).max() + 1e-8
            x10 = np.clip(x10 / peak, -1.0, 1.0)
        return torch.tensor(x10.astype(np.float32)).unsqueeze(0).to(self.engine.device)

    def process_telemetry(self, timestamp: int, data_vector: list) -> dict:
        print(f"[{self.__class__.__name__}] Processing telemetry from {len(self.sensors)} sensors...")

        x = np.array(data_vector, dtype=np.float64)
        z_score = self._z_score(x)
        self._update_stats(x)

        tensor = self._to_feature_tensor(data_vector)
        with torch.no_grad():
            logits = self.model(tensor)
            model_raw = float(torch.sigmoid(logits[0, 0]))

        # Blend statistical Z-score and model output
        z_norm = min(1.0, z_score / 5.0)  # Z≥5 → fully anomalous
        anomaly_score = round(0.6 * z_norm + 0.4 * model_raw, 4)

        return {
            "timestamp": timestamp,
            "anomaly_score": anomaly_score,
            "is_anomaly": anomaly_score > _ANOMALY_THRESHOLD,
            "z_score": round(z_score, 4),
        }
