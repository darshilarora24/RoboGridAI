"""
Unit Tests for RoboGridAI Anomaly Detection
"""
import pytest
from robogridai.anomaly.sensor_anomaly import SensorAnomalyDetector


def test_anomaly_detector_initialization():
    detector = SensorAnomalyDetector(sensors=["temp", "vibration", "pressure"])
    assert len(detector.sensors) == 3


def test_anomaly_detector_returns_required_fields():
    detector = SensorAnomalyDetector(sensors=["temp", "vibration"])
    result = detector.process_telemetry(timestamp=1000, data_vector=[22.5, 0.1])
    assert "timestamp" in result
    assert "anomaly_score" in result
    assert "is_anomaly" in result
    assert "z_score" in result
    assert result["timestamp"] == 1000
    assert isinstance(result["anomaly_score"], float)
    assert isinstance(result["is_anomaly"], bool)


def test_anomaly_score_range():
    detector = SensorAnomalyDetector(sensors=["s1", "s2", "s3"])
    for t in range(10):
        result = detector.process_telemetry(timestamp=t, data_vector=[1.0, 2.0, 3.0])
        assert 0.0 <= result["anomaly_score"] <= 1.0


def test_anomaly_detected_on_spike():
    detector = SensorAnomalyDetector(sensors=["temp"])
    # Warm up with normal readings
    for t in range(20):
        detector.process_telemetry(timestamp=t, data_vector=[22.0])
    # Inject a large spike
    result = detector.process_telemetry(timestamp=20, data_vector=[999.0])
    assert result["z_score"] > 1.0, "Spike should produce elevated Z-score"


def test_anomaly_normal_reading_not_flagged():
    detector = SensorAnomalyDetector(sensors=["pressure"])
    for t in range(30):
        detector.process_telemetry(timestamp=t, data_vector=[101.3])
    result = detector.process_telemetry(timestamp=30, data_vector=[101.3])
    assert result["is_anomaly"] is False


def test_anomaly_detector_multi_sensor():
    sensors = ["temp", "vibration", "pressure", "humidity", "voltage"]
    detector = SensorAnomalyDetector(sensors=sensors)
    data = [25.0, 0.02, 101.3, 45.0, 220.0]
    result = detector.process_telemetry(timestamp=0, data_vector=data)
    assert result["anomaly_score"] >= 0.0
