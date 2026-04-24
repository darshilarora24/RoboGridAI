"""
Unit Tests for RoboGridAI Core Modules
"""
import pytest
from robogridai.core.automl_engine import AutoMLEngine
from robogridai.core.edge_scheduler import EdgeScheduler

def test_automl_engine_initialization():
    engine = AutoMLEngine(domain="vision", task="defect_detection")
    assert engine.domain == "vision"
    assert engine.task == "defect_detection"
    assert "tensorrt" in engine.config["optimizations"]

def test_edge_scheduler():
    scheduler = EdgeScheduler(max_latency_ms=50)
    scheduler.add_task("task1", priority=1)
    scheduler.add_task("task2", priority=5)
    
    # Task 2 should be executed first due to higher priority
    assert scheduler.queue[0]["name"] == "task2"
    
    # Simulate run
    scheduler.run()
    assert len(scheduler.queue) == 0
