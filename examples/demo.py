"""
RoboGridAI Integration Demo
Showcases all framework domains: Vision, Robotics, Energy, Anomaly, Hardware, Scheduling
"""
import numpy as np

from robogridai.vision.defect_detection import DefectDetector
from robogridai.vision.ppe_detection import PPEDetector
from robogridai.vision.tracking import ObjectTracker
from robogridai.robotics.safety_monitor import SafetyMonitor
from robogridai.robotics.obstacle_classification import ObstacleClassifier
from robogridai.energy.ev_monitor import EVChargerMonitor
from robogridai.energy.fault_detection import GridFaultDetector
from robogridai.anomaly.sensor_anomaly import SensorAnomalyDetector
from robogridai.hardware.modbus import ModbusInterface
from robogridai.hardware.can_bus import CANInterface
from robogridai.hardware.uart import UARTInterface
from robogridai.core.edge_scheduler import EdgeScheduler


def demo_vision():
    print("\n" + "=" * 50)
    print("DOMAIN: Vision")
    print("=" * 50)

    # Defect detection on a synthetic conveyor image
    detector = DefectDetector(confidence_threshold=0.55)
    dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    result = detector.infer_image(dummy_img)
    print("Defect Detection:", result)

    # PPE compliance on a synthetic scene
    ppe = PPEDetector(ppe_threshold=0.55)
    frame = np.random.randint(0, 200, (480, 640, 3), dtype=np.uint8)
    ppe_result = ppe.stream_infer(frame)
    print("PPE Detection:", ppe_result)

    # Multi-object tracking across a frame
    tracker = ObjectTracker(target_classes=["all"])
    frame2 = np.random.randint(0, 200, (480, 640, 3), dtype=np.uint8)
    tracks = tracker.track_frame(frame2)
    print("Object Tracking:", tracks)


def demo_robotics():
    print("\n" + "=" * 50)
    print("DOMAIN: Robotics")
    print("=" * 50)

    # Safety evaluation with real sensor readings from Modbus PLC
    with ModbusInterface(host="192.168.1.100") as plc:
        raw = plc.read_registers(0x01, 3)
        distance_m = raw[0] / 100.0  # assume cm → m

    safety = SafetyMonitor(safety_level="high")
    state = safety.evaluate_state(
        sensor_data={"distance_to_obstacle": distance_m, "tilt_angle": 2.5, "motor_temp": 65.0},
        velocity=3.5,
    )
    print("Safety State:", state)

    # Obstacle classification from LiDAR point cloud
    clf = ObstacleClassifier(lidar_mode=True)
    point_cloud = [[float(i) * 0.1, float(i) * 0.05, 0.2] for i in range(50)]
    obs = clf.classify(point_cloud)
    print("Obstacle:", obs)


def demo_energy():
    print("\n" + "=" * 50)
    print("DOMAIN: Energy")
    print("=" * 50)

    # EV charger load prediction
    ev = EVChargerMonitor()
    historical = [105.0, 110.0, 115.0, 118.0, 122.0]
    load = ev.predict_load(historical, current_time="17:30")
    print("EV Load Prediction:", load)

    # Grid fault detection on V/I waveforms
    fault_det = GridFaultDetector()
    v = np.random.normal(220.0, 2.0, 100).tolist()
    i = np.random.normal(12.0, 0.5, 100).tolist()
    fault = fault_det.analyze_voltage_current(v, i)
    print("Fault Detection:", fault)

    # Test overvoltage scenario
    v_fault = [260.0] * 50
    i_fault = [12.0] * 50
    fault_ov = fault_det.analyze_voltage_current(v_fault, i_fault)
    print("Fault Detection (overvoltage):", fault_ov)


def demo_anomaly():
    print("\n" + "=" * 50)
    print("DOMAIN: Anomaly Detection")
    print("=" * 50)

    sensors = ["temperature", "vibration", "pressure", "current", "voltage"]
    detector = SensorAnomalyDetector(sensors=sensors)

    # Normal operation: 20 baseline readings
    print("Warming up detector with normal readings...")
    for t in range(20):
        detector.process_telemetry(timestamp=t, data_vector=[25.0, 0.02, 101.3, 12.0, 220.0])

    # Normal reading after warm-up
    normal = detector.process_telemetry(timestamp=20, data_vector=[25.1, 0.022, 101.4, 12.1, 220.2])
    print(f"Normal reading  → anomaly_score={normal['anomaly_score']}, is_anomaly={normal['is_anomaly']}")

    # Spike anomaly
    spike = detector.process_telemetry(timestamp=21, data_vector=[80.0, 2.5, 200.0, 50.0, 280.0])
    print(f"Spike reading   → anomaly_score={spike['anomaly_score']}, is_anomaly={spike['is_anomaly']}, z={spike['z_score']}")


def demo_hardware():
    print("\n" + "=" * 50)
    print("DOMAIN: Hardware Protocols")
    print("=" * 50)

    # Modbus: write a setpoint and read it back
    with ModbusInterface(host="127.0.0.1") as mb:
        mb.write_register(0x20, 1500)
        readback = mb.read_registers(0x20, 1)
        print(f"Modbus write 1500 → read back: {readback}")

    # CAN bus: send a frame and listen
    can = CANInterface(channel="can0")
    can.set_filter([0x100])
    received = []
    can.listen_stream(lambda msg: received.append(msg), max_frames=3)
    can.send_frame(0x200, [0xDE, 0xAD, 0xBE, 0xEF])
    print(f"CAN received {len(received)} frame(s): {received}")

    # UART: send command and receive response
    uart = UARTInterface(port="/dev/ttyAMA0")
    uart.send_command(b"\x01\x02\x03")
    resp = uart.receive_response()
    print(f"UART response: {resp.hex()}")


def demo_scheduler():
    print("\n" + "=" * 50)
    print("DOMAIN: Edge Scheduler")
    print("=" * 50)

    scheduler = EdgeScheduler(max_latency_ms=50)
    scheduler.add_task("vision_infer", priority=5)
    scheduler.add_task("safety_check", priority=10)
    scheduler.add_task("anomaly_score", priority=3)
    scheduler.run()
    print(f"Avg latency 'safety_check': {scheduler.avg_latency('safety_check')} ms")


def run():
    print("=" * 50)
    print("   RoboGridAI Integration Demo")
    print("=" * 50)

    demo_vision()
    demo_robotics()
    demo_energy()
    demo_anomaly()
    demo_hardware()
    demo_scheduler()

    print("\n[Demo complete]")


if __name__ == "__main__":
    run()
