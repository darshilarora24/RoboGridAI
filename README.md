# RoboGridAI – Mixed Edge AI Framework

RoboGridAI is a **production-first, problem-oriented** AI framework for deploying intelligent systems at the edge — without requiring deep machine learning expertise. It ships ready-to-use AI modules for computer vision, robotics safety, energy monitoring, and anomaly detection, with native integration for industrial hardware protocols.

---

## Why RoboGridAI?

Deploying AI on edge hardware (Jetson, industrial PCs, embedded systems) typically requires:
- Specialised ML knowledge to build and optimise models
- Complex training pipelines and manual hardware integration
- Separate tools for vision, robotics, energy, and anomaly workloads

RoboGridAI removes all of that. One framework, one import, one call.

---

## Features

| Capability | Details |
|---|---|
| **AutoML Engine** | Smart per-domain defaults, automatic device selection (CUDA / CPU), MobileNetV3 for vision, lightweight tabular model for sensor/energy/robotics |
| **Edge Scheduler** | Priority-based task queue with latency budgeting, per-task callbacks, and latency history |
| **Vision** | Defect detection, PPE compliance, multi-object tracking |
| **Robotics** | Safety monitoring (sensor fusion + hard rule overrides), obstacle classification (LiDAR & camera) |
| **Energy** | EV charger load prediction, grid fault detection |
| **Anomaly Detection** | Unsupervised cross-domain anomaly scoring using Welford running statistics + neural model |
| **Hardware Protocols** | Modbus TCP/RTU, CAN Bus, UART — all with real send/receive/lifecycle APIs |

---

## Installation

```bash
pip install robogridai
```

**Requirements:** Python 3.8+, PyTorch 2.0+, TorchVision 0.15+, OpenCV, NumPy

---

## Quickstart

### Defect Detection

```python
from robogridai.vision.defect_detection import DefectDetector

detector = DefectDetector(config="edge_infer_default")
result = detector.infer_image("conveyor_item.jpg")
print(result)
# {'defects_found': 1, 'confidence': 0.73, 'type': 'surface_scratch',
#  'coordinates': [(42, 18, 98, 74)], 'inference_device': 'cuda'}
```

### PPE Compliance

```python
from robogridai.vision.ppe_detection import PPEDetector
import cv2

detector = PPEDetector(ppe_threshold=0.55)
frame = cv2.imread("warehouse_feed.jpg")
result = detector.stream_infer(frame)
print(result)
# {'persons_detected': 3, 'violations': [{'person_id': 1, 'missing': ['helmet'], 'confidence': 0.61}], 'compliant_count': 2}
```

### Multi-Object Tracking

```python
from robogridai.vision.tracking import ObjectTracker

tracker = ObjectTracker(target_classes=["forklift", "person"])
tracks = tracker.track_frame(frame)
# [{'track_id': 100, 'class': 'forklift', 'velocity': 2.3, 'position': (320, 240), 'confidence': 0.81}]
```

### Robotics Safety Monitor

```python
from robogridai.robotics.safety_monitor import SafetyMonitor

monitor = SafetyMonitor(safety_level="high")
state = monitor.evaluate_state(
    sensor_data={"distance_to_obstacle": 0.8, "tilt_angle": 3.0, "motor_temp": 72.0},
    velocity=4.5,
)
print(state)
# {'status': 'DANGER', 'recommended_action': 'SLOW_DOWN', 'confidence': 0.84, 'velocity_ok': True, 'clearance_ok': False}
```

### Obstacle Classification

```python
from robogridai.robotics.obstacle_classification import ObstacleClassifier

clf = ObstacleClassifier(lidar_mode=True)
point_cloud = [[x * 0.1, y * 0.05, 0.2] for x in range(10) for y in range(10)]
result = clf.classify(point_cloud)
# {'obstacle_type': 'dynamic_human', 'avoidance_urgency': 'high', 'confidence': 0.77}
```

### EV Charger Load Prediction

```python
from robogridai.energy.ev_monitor import EVChargerMonitor

monitor = EVChargerMonitor()
result = monitor.predict_load([105, 110, 118, 122], current_time="17:30")
# {'predicted_load_kw': 124.7, 'grid_stability_index': 0.83}
```

### Grid Fault Detection

```python
from robogridai.energy.fault_detection import GridFaultDetector
import numpy as np

detector = GridFaultDetector()
v = np.random.normal(220, 2, 100).tolist()
i = np.random.normal(12, 0.5, 100).tolist()
result = detector.analyze_voltage_current(v, i)
# {'fault_detected': False, 'health_score': 0.96, 'anomaly_type': None}
```

### Anomaly Detection

```python
from robogridai.anomaly.sensor_anomaly import SensorAnomalyDetector

detector = SensorAnomalyDetector(sensors=["temperature", "vibration", "pressure"])

# Warm up with normal readings
for t in range(20):
    detector.process_telemetry(t, data_vector=[25.0, 0.02, 101.3])

# Spike reading
result = detector.process_telemetry(20, data_vector=[85.0, 3.1, 180.0])
print(result)
# {'timestamp': 20, 'anomaly_score': 0.91, 'is_anomaly': True, 'z_score': 6.43}
```

### Hardware Integration

```python
from robogridai.hardware.modbus import ModbusInterface
from robogridai.hardware.can_bus import CANInterface
from robogridai.hardware.uart import UARTInterface

# Modbus PLC — context manager handles connect/disconnect
with ModbusInterface(host="192.168.1.100") as plc:
    plc.write_register(0x10, 1500)
    registers = plc.read_registers(0x10, 4)

# CAN Bus
can = CANInterface(channel="can0")
can.set_filter([0x100, 0x200])
can.listen_stream(lambda msg: print(msg), max_frames=10)
can.send_frame(0x123, data=[0xDE, 0xAD, 0xBE, 0xEF])

# UART
uart = UARTInterface(port="/dev/ttyAMA0", baudrate=115200)
uart.send_command(b"\x01\x02\x03")
response = uart.receive_response()
```

### Edge Scheduler

```python
from robogridai.core.edge_scheduler import EdgeScheduler

scheduler = EdgeScheduler(max_latency_ms=50)
scheduler.add_task("safety_check", priority=10, callback=lambda: monitor.evaluate_state(...))
scheduler.add_task("vision_infer", priority=5)
scheduler.run()

print(scheduler.avg_latency("safety_check"))  # ms
```

---

## Module Reference

### Vision
| Class | Key Method | Input | Output |
|---|---|---|---|
| `DefectDetector` | `infer_image(path_or_array)` | Image path or numpy array | `defects_found`, `confidence`, `type`, `coordinates` |
| `PPEDetector` | `stream_infer(frame)` | numpy array or cv2 VideoCapture | `persons_detected`, `violations`, `compliant_count` |
| `ObjectTracker` | `track_frame(frame)` | numpy array | List of `track_id`, `class`, `velocity`, `position` |

### Robotics
| Class | Key Method | Input | Output |
|---|---|---|---|
| `SafetyMonitor` | `evaluate_state(sensor_data, velocity)` | Dict of sensor readings + float | `status`, `recommended_action`, `confidence` |
| `ObstacleClassifier` | `classify(point_cloud_or_image)` | List of [x,y,z] or numpy array | `obstacle_type`, `avoidance_urgency`, `confidence` |

### Energy
| Class | Key Method | Input | Output |
|---|---|---|---|
| `EVChargerMonitor` | `predict_load(historical, time)` | List of kW readings + `"HH:MM"` string | `predicted_load_kw`, `grid_stability_index` |
| `GridFaultDetector` | `analyze_voltage_current(v, i)` | Two lists of float samples | `fault_detected`, `health_score`, `anomaly_type` |

### Anomaly
| Class | Key Method | Input | Output |
|---|---|---|---|
| `SensorAnomalyDetector` | `process_telemetry(ts, data)` | Timestamp int + list of sensor values | `anomaly_score`, `is_anomaly`, `z_score` |

### Hardware
| Class | Key Methods |
|---|---|
| `ModbusInterface` | `connect()`, `disconnect()`, `read_registers()`, `write_register()`, context manager |
| `CANInterface` | `listen_stream(callback)`, `send_frame()`, `set_filter()` |
| `UARTInterface` | `send_command(bytes)`, `receive_response()`, `flush()` |

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

29 tests across all modules — core, vision, robotics, energy, anomaly, hardware.

---

## Running the Demo

```bash
python examples/demo.py
```

Exercises all six domains end-to-end with synthetic data.

---

## Project Structure

```
robogridai/
├── core/          # AutoMLEngine, EdgeScheduler
├── vision/        # DefectDetector, PPEDetector, ObjectTracker
├── robotics/      # SafetyMonitor, ObstacleClassifier
├── energy/        # EVChargerMonitor, GridFaultDetector
├── anomaly/       # SensorAnomalyDetector
└── hardware/      # ModbusInterface, CANInterface, UARTInterface
```

---

## License

MIT License. See [LICENSE](LICENSE) for details.
