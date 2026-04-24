import numpy as np
import torch

from robogridai.core.automl_engine import AutoMLEngine

# Feature order must match model input size (10)
_SENSOR_KEYS = [
    "distance_to_obstacle",  # metres
    "proximity_left",        # metres
    "proximity_right",       # metres
    "proximity_rear",        # metres
    "floor_detect",          # 0/1 boolean
    "tilt_angle",            # degrees
    "battery_level",         # 0-100 %
    "motor_temp",            # celsius
    "arm_extension",         # metres
    "payload_weight",        # kg
]
# Normalisation scales (approximate max values per sensor)
_SENSOR_SCALES = np.array([10.0, 5.0, 5.0, 5.0, 1.0, 45.0, 100.0, 150.0, 2.0, 100.0], dtype=np.float32)

_ACTIONS = {0: "PROCEED", 1: "SLOW_DOWN", 2: "STOP", 3: "EMERGENCY_STOP"}
_VELOCITY_LIMITS = {"low": 2.0, "medium": 5.0, "high": 8.0}
_DISTANCE_LIMITS = {"low": 2.0, "medium": 1.0, "high": 0.5}


class SafetyMonitor:
    """
    Monitors robotics navigation and hardware status using multi-sensor fusion.
    Combines a learned tabular model with hard safety rule overrides.
    """

    def __init__(self, safety_level: str = "high"):
        self.engine = AutoMLEngine(domain="robotics", task="safety_monitor")
        self.model = self.engine.load_model()
        self.safety_level = safety_level
        self._vel_limit = _VELOCITY_LIMITS.get(safety_level, 5.0)
        self._dist_limit = _DISTANCE_LIMITS.get(safety_level, 1.0)

    def _to_feature_tensor(self, sensor_data: dict, velocity: float) -> torch.Tensor:
        values = np.array(
            [float(sensor_data.get(k, 0.0)) for k in _SENSOR_KEYS],
            dtype=np.float32,
        )
        values[0] = velocity  # slot 0 carries velocity alongside distance
        values = np.clip(values / _SENSOR_SCALES, 0.0, 1.0)
        return torch.tensor(values).unsqueeze(0).to(self.engine.device)

    def evaluate_state(self, sensor_data: dict, velocity: float) -> dict:
        print(f"[{self.__class__.__name__}] Evaluating safety state (level={self.safety_level})...")

        distance = float(sensor_data.get("distance_to_obstacle", 10.0))
        tilt = abs(float(sensor_data.get("tilt_angle", 0.0)))
        motor_temp = float(sensor_data.get("motor_temp", 50.0))

        # Hard safety overrides — always enforced regardless of model output
        if distance < 0.15 or tilt > 35.0:
            return {
                "status": "DANGER",
                "recommended_action": "EMERGENCY_STOP",
                "confidence": 1.0,
                "velocity_ok": False,
                "clearance_ok": False,
            }

        feat = self._to_feature_tensor(sensor_data, velocity)
        with torch.no_grad():
            logits = self.model(feat)
            probs = torch.nn.functional.softmax(logits[0], dim=0)

        action_idx = int(probs.argmax())
        confidence = float(probs.max())

        # Rule-based escalation layered on top of model recommendation
        velocity_ok = velocity <= self._vel_limit
        clearance_ok = distance >= self._dist_limit

        if not velocity_ok and not clearance_ok:
            action_idx = max(action_idx, 2)  # at least STOP
        elif not velocity_ok or not clearance_ok:
            action_idx = max(action_idx, 1)  # at least SLOW_DOWN
        if motor_temp > 90.0:
            action_idx = max(action_idx, 1)  # thermal protection

        action = _ACTIONS[action_idx]
        return {
            "status": "SAFE" if action_idx == 0 else "DANGER",
            "recommended_action": action,
            "confidence": round(confidence, 4),
            "velocity_ok": velocity_ok,
            "clearance_ok": clearance_ok,
        }
