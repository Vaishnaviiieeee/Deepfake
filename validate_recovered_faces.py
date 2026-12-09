
import cv2
import csv
import os

report_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\mediapipe_recovery_report.csv"

total = 0
valid = 0
missing = 0
unreadable = 0

with open(report_path, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        total = total + 1

        crop_path = row["Cropped_Image"]

        if not os.path.exists(crop_path):

            missing = missing + 1

        else:

            image = cv2.imread(crop_path)

            if image is None:
                unreadable = unreadable + 1
            else:
                valid = valid + 1

print("\n===== RECOVERED CROP VALIDATION =====")

print("Total records:", total)
print("Valid images:", valid)
print("Missing files:", missing)
print("Unreadable images:", unreadable)
