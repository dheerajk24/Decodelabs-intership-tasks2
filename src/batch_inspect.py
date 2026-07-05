#!/usr/bin/env python3
"""
batch_inspect.py
================
Run quality inspection on a folder of images and generate a report.

Usage:
    python batch_inspect.py --input test_images/ --output results/
"""

import os
import sys
import csv
import argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from defect_detector import DefectDetector, InspectionConfig

SUPPORTED_FORMATS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')


def run_batch(input_dir: str, output_dir: str, save_steps: bool = False):
    os.makedirs(output_dir, exist_ok=True)
    detector = DefectDetector(InspectionConfig())

    image_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith(SUPPORTED_FORMATS)
    ]

    if not image_files:
        print(f"No images found in {input_dir}")
        return

    print(f"Found {len(image_files)} image(s) to inspect.\n")

    report_path = os.path.join(output_dir, "inspection_report.csv")
    passed_count = 0
    failed_count = 0

    with open(report_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Filename", "Result", "Defects Found", "Total Defect Area (px²)", "Reason"])

        for filename in sorted(image_files):
            image_path = os.path.join(input_dir, filename)
            try:
                result = detector.inspect_image(
                    image_path,
                    save_steps=save_steps,
                    output_dir=output_dir
                )
                status = "PASS" if result.passed else "FAIL"
                if result.passed:
                    passed_count += 1
                else:
                    failed_count += 1

                writer.writerow([
                    filename,
                    status,
                    len(result.defects),
                    f"{result.total_defect_area:.0f}",
                    result.reason
                ])
                print(f"  [{status}] {filename} — {result.reason}")

            except Exception as e:
                print(f"  [ERROR] {filename}: {e}")
                writer.writerow([filename, "ERROR", "-", "-", str(e)])

    total = passed_count + failed_count
    print(f"\n{'='*50}")
    print(f"Inspection complete: {total} parts inspected")
    print(f"  PASS: {passed_count}  ({100*passed_count//max(total,1)}%)")
    print(f"  FAIL: {failed_count}  ({100*failed_count//max(total,1)}%)")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch quality inspection")
    parser.add_argument("--input", default="test_images", help="Input folder with images")
    parser.add_argument("--output", default="results", help="Output folder for results")
    parser.add_argument("--save-steps", action="store_true", help="Save intermediate processing images")
    args = parser.parse_args()
    run_batch(args.input, args.output, args.save_steps)
