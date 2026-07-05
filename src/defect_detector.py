#!/usr/bin/env python3
"""
defect_detector.py
==================
Automated Quality Inspection System using Computer Vision (OpenCV).

Project 2: Automated Quality Inspection (Computer Vision)
Goal: Detect defective parts on a conveyor belt using image processing.

Pipeline:
1. Load image or video frame
2. Convert to Grayscale
3. Apply Gaussian Blur (noise reduction)
4. Apply Thresholding (separate defects from background)
5. Find Contours (locate defect regions)
6. Draw Bounding Boxes around defects
7. Pass/Fail decision based on defect size and count

Key Skills: OpenCV, Image Processing, Python, Logic Gates (Pass/Fail)
"""

import cv2
import numpy as np
import os
from dataclasses import dataclass
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Configuration — tune these for your specific parts/conveyor
# ---------------------------------------------------------------------------
@dataclass
class InspectionConfig:
    # Gaussian blur kernel size (must be odd)
    blur_kernel: int = 5

    # Thresholding
    threshold_value: int = 80        # pixel intensity cutoff
    threshold_max: int = 255

    # Defect filtering: ignore contours smaller than this (noise)
    min_defect_area: int = 100       # pixels squared
    max_defect_area: int = 50000     # ignore huge regions (background)

    # Pass/Fail criteria
    max_allowed_defects: int = 0     # 0 = zero tolerance
    max_allowed_total_area: int = 500  # total defect area allowed


@dataclass
class Defect:
    """A single detected defect region."""
    contour: np.ndarray
    bounding_box: Tuple[int, int, int, int]  # x, y, w, h
    area: float
    center: Tuple[int, int]


@dataclass
class InspectionResult:
    """Result of inspecting one image/frame."""
    passed: bool
    defects: List[Defect]
    total_defect_area: float
    annotated_image: np.ndarray
    reason: str  # why it passed or failed


class DefectDetector:
    """
    Main class for detecting defects in images of manufactured parts.

    Usage:
        detector = DefectDetector()
        result = detector.inspect_image("part.jpg")
        print("PASS" if result.passed else "FAIL")
        cv2.imwrite("output.jpg", result.annotated_image)
    """

    def __init__(self, config: InspectionConfig = None):
        self.config = config or InspectionConfig()

    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Full preprocessing pipeline:
        1. Grayscale conversion
        2. Gaussian Blur
        3. Adaptive Thresholding

        Returns grayscale, blurred, and thresholded images.
        """
        # Step 1: Grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Step 2: Gaussian Blur — smooths out noise before thresholding
        blurred = cv2.GaussianBlur(
            gray,
            (self.config.blur_kernel, self.config.blur_kernel),
            0
        )

        # Step 3: Thresholding — pixels darker than threshold become white
        # (defects on lighter background); invert if needed for your use case
        _, thresh = cv2.threshold(
            blurred,
            self.config.threshold_value,
            self.config.threshold_max,
            cv2.THRESH_BINARY_INV
        )

        return gray, blurred, thresh

    def find_defects(self, thresh: np.ndarray) -> List[Defect]:
        """
        Find contours in the thresholded image and return defect regions
        that fall within the configured area range.
        """
        contours, _ = cv2.findContours(
            thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        defects = []
        for contour in contours:
            area = cv2.contourArea(contour)

            # Filter by area — skip noise and background regions
            if area < self.config.min_defect_area:
                continue
            if area > self.config.max_defect_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w // 2, y + h // 2

            defects.append(Defect(
                contour=contour,
                bounding_box=(x, y, w, h),
                area=area,
                center=(cx, cy)
            ))

        return defects

    def pass_fail(self, defects: List[Defect]) -> Tuple[bool, str]:
        """
        Pass/Fail logic gate:
        - FAIL if number of defects exceeds max_allowed_defects
        - FAIL if total defect area exceeds max_allowed_total_area
        - PASS otherwise
        """
        n = len(defects)
        total_area = sum(d.area for d in defects)

        if n > self.config.max_allowed_defects:
            return False, f"FAIL — {n} defect(s) found (max allowed: {self.config.max_allowed_defects})"

        if total_area > self.config.max_allowed_total_area:
            return False, f"FAIL — total defect area {total_area:.0f}px² exceeds limit ({self.config.max_allowed_total_area}px²)"

        return True, f"PASS — {n} defect(s) detected, all within tolerance"

    def annotate(self, image: np.ndarray, defects: List[Defect], passed: bool, reason: str) -> np.ndarray:
        """
        Draw bounding boxes, labels, and Pass/Fail verdict on the image.
        """
        annotated = image.copy()

        for i, defect in enumerate(defects):
            x, y, w, h = defect.bounding_box

            # Red bounding box around each defect
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)

            # Label with defect number and area
            label = f"Defect {i+1} ({defect.area:.0f}px²)"
            cv2.putText(annotated, label, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # Draw contour outline
            cv2.drawContours(annotated, [defect.contour], -1, (0, 165, 255), 1)

        # Verdict banner at the top
        color = (0, 200, 0) if passed else (0, 0, 255)
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 40), color, -1)
        cv2.putText(annotated, reason, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        return annotated

    def inspect_image(self, image_path: str, save_steps: bool = False, output_dir: str = "results") -> InspectionResult:
        """
        Inspect a single image file.

        Parameters
        ----------
        image_path : str
            Path to the input image.
        save_steps : bool
            If True, save intermediate processing images (gray, blur, thresh).
        output_dir : str
            Directory to save intermediate and annotated results.

        Returns
        -------
        InspectionResult
        """
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")

        return self.inspect_frame(image, save_steps=save_steps,
                                   output_dir=output_dir,
                                   base_name=os.path.splitext(os.path.basename(image_path))[0])

    def inspect_frame(self, frame: np.ndarray, save_steps: bool = False,
                       output_dir: str = "results", base_name: str = "frame") -> InspectionResult:
        """
        Inspect a single image frame (numpy array).
        """
        os.makedirs(output_dir, exist_ok=True)

        # Preprocessing pipeline
        gray, blurred, thresh = self.preprocess(frame)

        if save_steps:
            cv2.imwrite(os.path.join(output_dir, f"{base_name}_1_gray.jpg"), gray)
            cv2.imwrite(os.path.join(output_dir, f"{base_name}_2_blurred.jpg"), blurred)
            cv2.imwrite(os.path.join(output_dir, f"{base_name}_3_thresh.jpg"), thresh)

        # Find defects
        defects = self.find_defects(thresh)

        # Pass/Fail decision
        passed, reason = self.pass_fail(defects)

        # Annotate
        annotated = self.annotate(frame, defects, passed, reason)
        total_area = sum(d.area for d in defects)

        if save_steps:
            cv2.imwrite(os.path.join(output_dir, f"{base_name}_4_result.jpg"), annotated)

        return InspectionResult(
            passed=passed,
            defects=defects,
            total_defect_area=total_area,
            annotated_image=annotated,
            reason=reason
        )


def run_on_video(video_source=0, config: InspectionConfig = None, output_dir: str = "results"):
    """
    Run the defect detector on a live video feed or video file.

    Parameters
    ----------
    video_source : int or str
        0 for webcam, or path to a video file.
    config : InspectionConfig
        Detection configuration. Uses defaults if None.
    output_dir : str
        Directory to save flagged (FAIL) frames.
    """
    detector = DefectDetector(config)
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f"Error: Could not open video source {video_source}")
        return

    os.makedirs(output_dir, exist_ok=True)
    frame_count = 0
    fail_count = 0

    print("Press 'q' to quit, 's' to save current frame")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        result = detector.inspect_frame(frame, base_name=f"frame_{frame_count:04d}")

        if not result.passed:
            fail_count += 1
            # Auto-save failed frames
            cv2.imwrite(
                os.path.join(output_dir, f"fail_frame_{frame_count:04d}.jpg"),
                result.annotated_image
            )

        # Show the annotated live feed
        cv2.imshow("Quality Inspection", result.annotated_image)

        # Show preprocessing windows (toggle with 'd' for debug)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            path = os.path.join(output_dir, f"saved_frame_{frame_count:04d}.jpg")
            cv2.imwrite(path, result.annotated_image)
            print(f"Saved: {path}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nInspection complete: {frame_count} frames, {fail_count} failures")


if __name__ == "__main__":
    # Demo: generate a synthetic test image with defects and run inspection
    print("Running demo inspection on synthetic test image...")

    # Create a synthetic "part" image — white background with dark defect spots
    demo = np.ones((400, 600, 3), dtype=np.uint8) * 200  # light grey background

    # Simulate a crack (elongated dark region)
    cv2.ellipse(demo, (300, 200), (80, 10), 30, 0, 360, (40, 40, 40), -1)

    # Simulate a missing screw (circular dark region)
    cv2.circle(demo, (150, 150), 18, (30, 30, 30), -1)

    # Simulate a scratch (thin line)
    cv2.line(demo, (400, 100), (500, 300), (50, 50, 50), 3)

    # Add some noise
    noise = np.random.randint(0, 20, demo.shape, dtype=np.uint8)
    demo = cv2.subtract(demo, noise)

    cv2.imwrite("test_images/synthetic_part.jpg", demo)

    detector = DefectDetector()
    result = detector.inspect_image(
        "test_images/synthetic_part.jpg",
        save_steps=True,
        output_dir="results"
    )

    print(f"\nResult: {result.reason}")
    print(f"Defects found: {len(result.defects)}")
    for i, d in enumerate(result.defects):
        print(f"  Defect {i+1}: area={d.area:.0f}px², center={d.center}, bbox={d.bounding_box}")
    print(f"\nOutput images saved in: results/")
