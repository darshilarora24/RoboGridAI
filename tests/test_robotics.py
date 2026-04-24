"""
Unit Tests for RoboGridAI Robotics Domain
"""
import numpy as np
import pytest
from robogridai.robotics.safety_monitor import SafetyMonitor
from robogridai.robotics.obstacle_classification import ObstacleClassifier


def test_safety_monitor_safe_state():
    monitor = SafetyMonitor(safety_level="medium")
    result = monitor.evaluate_state(
        sensor_data={"distance_to_obstacle": 5.0, "tilt_angle": 2.0, "motor_temp": 60.0},
        velocity=2.0,
    )
    assert "status" in result
    assert "recommended_action" in result
    assert "confidence" in result
    assert result["recommended_action"] in ("PROCEED", "SLOW_DOWN", "STOP", "EMERGENCY_STOP")
    assert 0.0 <= result["confidence"] <= 1.0


def test_safety_monitor_emergency_stop_on_close_obstacle():
    monitor = SafetyMonitor(safety_level="high")
    result = monitor.evaluate_state(
        sensor_data={"distance_to_obstacle": 0.1},
        velocity=1.0,
    )
    assert result["recommended_action"] == "EMERGENCY_STOP"
    assert result["status"] == "DANGER"


def test_safety_monitor_danger_on_tilt():
    monitor = SafetyMonitor()
    result = monitor.evaluate_state(
        sensor_data={"distance_to_obstacle": 5.0, "tilt_angle": 40.0},
        velocity=0.5,
    )
    assert result["recommended_action"] == "EMERGENCY_STOP"


def test_obstacle_classifier_lidar():
    clf = ObstacleClassifier(lidar_mode=True)
    point_cloud = [[1.0, 0.5, 0.2], [1.1, 0.6, 0.3], [0.9, 0.4, 0.1]]
    result = clf.classify(point_cloud)
    assert "obstacle_type" in result
    assert "avoidance_urgency" in result
    assert "confidence" in result
    assert result["obstacle_type"] in ("static_wall", "dynamic_human", "dynamic_vehicle", "equipment")
    assert result["avoidance_urgency"] in ("low", "medium", "high")


def test_obstacle_classifier_image():
    clf = ObstacleClassifier(lidar_mode=False)
    dummy_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    result = clf.classify(dummy_img)
    assert "obstacle_type" in result
    assert 0.0 <= result["confidence"] <= 1.0


def test_safety_monitor_velocity_ok_flags():
    monitor = SafetyMonitor(safety_level="medium")
    result = monitor.evaluate_state(
        sensor_data={"distance_to_obstacle": 3.0},
        velocity=2.0,
    )
    assert "velocity_ok" in result
    assert "clearance_ok" in result
