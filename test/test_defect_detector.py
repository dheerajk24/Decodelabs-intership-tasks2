#!/usr/bin/env python3
"""
test_defect_detector.py
========================
Automated tests for the quality inspection system.

Run with:
    python test/test_defect_detector.py
"""

import sys
import os
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from defect_detector import DefectDetector, InspectionConfig, Defect


def make_clean_image():
    """Uniform grey image — no defects."""
    return np.ones((400, 600, 3), dtype=np.uint8) * 180


def make_defective_image():
    """Image with clear dark spots simulating defects."""
    img = make_clean_image()
    cv2.circle(img, (200, 200), 20, (30, 30, 30), -1)   # missing screw
    cv2.ellipse(img, (400, 200), (60, 8), 0, 0, 360, (40, 40, 40), -1)  # crack
    return img


results = {"pass": 0, "fail": 0}


def test(name, fn):
    try:
        fn()
        print(f"  PASS  {name}")
        results["pass"] += 1
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}")
        results["fail"] += 1


def test_clean_image_passes():
    detector = DefectDetector()
    frame = make_clean_image()
    result = detector.inspect_frame(frame)
    assert result.passed, f"Expected PASS for clean image, got: {result.reason}"


def test_defective_image_fails():
    detector = DefectDetector(InspectionConfig(max_allowed_defects=0))
    frame = make_defective_image()
    result = detector.inspect_frame(frame)
    assert not result.passed, "Expected FAIL for defective image"


def test_defects_detected():
    detector = DefectDetector()
    frame = make_defective_image()
    result = detector.inspect_frame(frame)
    assert len(result.defects) >= 1, f"Expected at least 1 defect, got {len(result.defects)}"


def test_annotated_image_same_size():
    detector = DefectDetector()
    frame = make_defective_image()
    result = detector.inspect_frame(frame)
    assert result.annotated_image.shape == frame.shape


def test_tolerance_allows_small_defects():
    config = InspectionConfig(
        max_allowed_defects=5,
        max_allowed_total_area=100000
    )
    detector = DefectDetector(config)
    frame = make_defective_image()
    result = detector.inspect_frame(frame)
    assert result.passed, f"With high tolerance should PASS, got: {result.reason}"


def test_preprocess_returns_correct_shapes():
    detector = DefectDetector()
    frame = make_clean_image()
    gray, blurred, thresh = detector.preprocess(frame)
    h, w = frame.shape[:2]
    assert gray.shape == (h, w)
    assert blurred.shape == (h, w)
    assert thresh.shape == (h, w)


if __name__ == "__main__":
    print("Running quality inspection tests...\n")
    test("Clean image passes inspection", test_clean_image_passes)
    test("Defective image fails inspection", test_defective_image_fails)
    test("Defects are detected", test_defects_detected)
    test("Annotated image preserves dimensions", test_annotated_image_same_size)
    test("High tolerance allows small defects", test_tolerance_allows_small_defects)
    test("Preprocessing returns correct shapes", test_preprocess_returns_correct_shapes)

    print(f"\n{results['pass']} passed, {results['fail']} failed")
