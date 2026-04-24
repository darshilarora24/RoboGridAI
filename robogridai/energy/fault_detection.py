import numpy as np
import torch

from robogridai.core.automl_engine import AutoMLEngine

# Nominal ranges for healthy grid signals
_NOMINAL_V = (210.0, 240.0)
_NOMINAL_I = (0.0, 30.0)

_FAULT_LABELS = {
    0: None,               # healthy
    1: "overvoltage",
    2: "undervoltage",
    3: "overcurrent",
}


def _waveform_features(v: np.ndarray, i: np.ndarray) -> np.ndarray:
    """Compute 10 statistical and power features from V/I waveforms."""
    v_mean = float(v.mean())
    v_std = float(v.std()) if len(v) > 1 else 0.0
    v_rms = float(np.sqrt((v ** 2).mean()))
    i_mean = float(i.mean())
    i_std = float(i.std()) if len(i) > 1 else 0.0
    i_rms = float(np.sqrt((i ** 2).mean()))
    power = float((v * i[:len(v)]).mean()) if len(v) == len(i) else v_mean * i_mean
    power_std = float((v * i[:len(v)]).std()) if len(v) == len(i) and len(v) > 1 else 0.0
    vi_ratio = v_rms / max(i_rms, 0.001)
    imbalance = abs(v_mean - 220.0) / 220.0  # deviation from 220 V nominal

    feats = np.array(
        [v_mean, v_std, v_rms, i_mean, i_std, i_rms, power, power_std, vi_ratio, imbalance],
        dtype=np.float32,
    )
    scales = np.array([300, 30, 300, 50, 10, 50, 15000, 5000, 50, 1.0], dtype=np.float32)
    return np.clip(feats / scales, 0.0, 1.0)


class GridFaultDetector:
    """
    Detects faults in energy distribution and edge electrical systems by
    analysing voltage/current waveforms using statistical features and
    a lightweight neural model.
    """

    def __init__(self):
        self.engine = AutoMLEngine(domain="energy", task="fault_detection")
        self.model = self.engine.load_model()

    def analyze_voltage_current(self, v_series, i_series) -> dict:
        print(f"[{self.__class__.__name__}] Analyzing V/I waveforms ({len(v_series)} samples)...")

        v = np.array(v_series, dtype=np.float32)
        i = np.array(i_series, dtype=np.float32)

        # Rule-based hard fault detection
        v_mean = float(v.mean())
        i_max = float(i.max()) if len(i) > 0 else 0.0
        if v_mean > _NOMINAL_V[1] * 1.1:
            return {"fault_detected": True, "health_score": 0.2, "anomaly_type": "overvoltage"}
        if v_mean < _NOMINAL_V[0] * 0.9:
            return {"fault_detected": True, "health_score": 0.3, "anomaly_type": "undervoltage"}
        if i_max > _NOMINAL_I[1] * 1.2:
            return {"fault_detected": True, "health_score": 0.1, "anomaly_type": "overcurrent"}

        feats = _waveform_features(v, i)
        tensor = torch.tensor(feats).unsqueeze(0).to(self.engine.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.nn.functional.softmax(logits[0], dim=0)

        fault_class = int(probs.argmax())
        fault_confidence = float(probs.max())
        fault_detected = fault_class != 0 and fault_confidence > 0.5

        # Health score: high when model is confident about class=0 (healthy)
        health_score = round(float(probs[0]), 4)

        return {
            "fault_detected": fault_detected,
            "health_score": health_score,
            "anomaly_type": _FAULT_LABELS.get(fault_class) if fault_detected else None,
        }
