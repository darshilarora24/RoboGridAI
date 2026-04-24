import numpy as np
import torch

from robogridai.core.automl_engine import AutoMLEngine


def _parse_hour(time_str: str) -> int:
    """Extract hour from 'HH:MM' string; return 0 on failure."""
    try:
        return int(time_str.split(":")[0])
    except (ValueError, IndexError, AttributeError):
        return 0


def _demand_features(historical_demand: list, hour: int) -> np.ndarray:
    """Build a 10-dim normalised feature vector from demand history and time."""
    d = np.array(historical_demand, dtype=np.float32)
    if len(d) == 0:
        d = np.zeros(1, dtype=np.float32)

    mean_d = float(d.mean())
    std_d = float(d.std()) if len(d) > 1 else 0.0
    trend = float(d[-1] - d[0]) if len(d) > 1 else 0.0
    peak = float(d.max())
    trough = float(d.min())
    lag1 = float(d[-1]) if len(d) >= 1 else mean_d
    lag2 = float(d[-2]) if len(d) >= 2 else mean_d
    lag3 = float(d[-3]) if len(d) >= 3 else mean_d
    hour_norm = hour / 23.0

    feats = np.array(
        [mean_d, std_d, trend, peak, trough, lag1, lag2, lag3, hour_norm, 0.0],
        dtype=np.float32,
    )
    # Normalise demand-related features (assume max possible load ~500 kW)
    scales = np.array([500, 100, 200, 500, 500, 500, 500, 500, 1.0, 1.0], dtype=np.float32)
    return np.clip(feats / scales, 0.0, 1.0)


class EVChargerMonitor:
    """
    Monitors EV charger health and predicts grid load using historical demand
    trends and time-of-day features via a lightweight tabular model.
    """

    def __init__(self):
        self.engine = AutoMLEngine(domain="energy", task="ev_charging_health")
        self.model = self.engine.load_model()

    def predict_load(self, historical_demand: list, current_time: str) -> dict:
        print(f"[{self.__class__.__name__}] Predicting load for {current_time}...")

        hour = _parse_hour(current_time)
        feats = _demand_features(historical_demand, hour)
        tensor = torch.tensor(feats).unsqueeze(0).to(self.engine.device)

        with torch.no_grad():
            logits = self.model(tensor)
            # Use a sigmoid-scaled output to produce a load estimate in kW
            raw = torch.sigmoid(logits[0])

        # Scale model output to a realistic kW range based on historical peak
        hist = np.array(historical_demand, dtype=np.float32) if historical_demand else np.array([100.0])
        base_load = float(hist.mean())
        delta = float(raw[0]) * float(hist.std() + 1.0) * 2.0
        predicted_kw = round(base_load + delta, 2)

        # Grid stability: inversely proportional to demand variance and hour peak risk
        variance_penalty = min(1.0, float(hist.std()) / 50.0) if len(hist) > 1 else 0.0
        peak_hour_penalty = 0.1 if 17 <= hour <= 20 else 0.0
        stability = round(max(0.0, 1.0 - variance_penalty - peak_hour_penalty - float(raw[1]) * 0.05), 4)

        return {
            "predicted_load_kw": predicted_kw,
            "grid_stability_index": stability,
        }
