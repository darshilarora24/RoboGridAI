import torch
import torchvision


class AutoMLEngine:
    """
    Handles smart defaults and minimal configuration for model initialization
    without deep ML expertise.
    """

    _DOMAIN_DEFAULTS = {
        "vision": {
            "batch_size": 1,
            "precision": "fp16",
            "input_size": (224, 224),
            "optimizations": ["tensorrt", "openvino"],
            "fallback_strategy": "cpu",
            "input_features": None,
        },
        "robotics": {
            "batch_size": 1,
            "precision": "fp32",
            "input_size": None,
            "optimizations": ["openvino"],
            "fallback_strategy": "cpu",
            "input_features": 10,
        },
        "energy": {
            "batch_size": 32,
            "precision": "fp32",
            "input_size": None,
            "optimizations": ["onnx"],
            "fallback_strategy": "cpu",
            "input_features": 10,
        },
        "anomaly": {
            "batch_size": 1,
            "precision": "fp32",
            "input_size": None,
            "optimizations": ["onnx"],
            "fallback_strategy": "cpu",
            "input_features": 10,
        },
    }

    def __init__(self, domain: str, task: str):
        self.domain = domain
        self.task = task
        self.config = self._load_smart_defaults()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{self.__class__.__name__}] Initialized for domain={domain}, task={task} on {self.device}")

    def _load_smart_defaults(self) -> dict:
        return dict(self._DOMAIN_DEFAULTS.get(self.domain, self._DOMAIN_DEFAULTS["robotics"]))

    def load_model(self) -> torch.nn.Module:
        print(f"[{self.__class__.__name__}] Loading optimized model for {self.task}...")

        if self.domain == "vision":
            weights = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT
            model = torchvision.models.mobilenet_v3_small(weights=weights)
            model.eval()
            return model.to(self.device)

        features = self.config.get("input_features", 10)
        model = torch.nn.Sequential(
            torch.nn.Linear(features, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 4),
        )
        model.eval()
        return model.to(self.device)

    @property
    def inference_device(self) -> str:
        return str(self.device)
