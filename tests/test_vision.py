"""
Unit Tests for RoboGridAI Vision Domain
"""
import numpy as np
import pytest
from robogridai.vision.defect_detection import DefectDetector
from robogridai.vision.ppe_detection import PPEDetector

def test_defect_detector_inference():
    detector = DefectDetector()
    
    # Create dummy numpy image
    dummy_img = np.zeros((224, 224, 3), dtype=np.uint8)
    
    # Infer
    result = detector.infer_image(dummy_img)
    
    assert "defects_found" in result
    assert "confidence" in result
    assert "inference_device" in result
    assert isinstance(result["confidence"], float)

def test_ppe_detector():
    detector = PPEDetector()
    result = detector.stream_infer(None)
    assert result["persons_detected"] > 0
    assert len(result["violations"]) > 0
