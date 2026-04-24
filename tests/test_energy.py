"""
Unit Tests for RoboGridAI Energy Domain
"""
from robogridai.energy.ev_monitor import EVChargerMonitor
from robogridai.energy.fault_detection import GridFaultDetector

def test_ev_charger_monitor():
    monitor = EVChargerMonitor()
    result = monitor.predict_load([100, 110, 120], "12:00")
    assert result["predicted_load_kw"] > 0
    assert result["grid_stability_index"] <= 1.0

def test_fault_detector():
    detector = GridFaultDetector()
    result = detector.analyze_voltage_current([220, 221], [10, 11])
    assert result["fault_detected"] is False
    assert result["health_score"] > 0.0
