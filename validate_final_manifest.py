
import csv
import cv2
import os

print("SCRIPT STARTED")
print("Loading final crop manifest...\n")

manifest_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\final_crop_manifest.csv"

total = 0
valid = 0
missing = 0
unreadable = 0

original_images = []
detector_count = {}

with open(manifest_path, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        total = total + 1

        original_path = row["Original_Image"]
        crop_path = row["Cropped_Image"]
        detector = row["Detector"]

        original_images.append(original_path)

        # Count detector usage
        if detector not in detector_count:
            detector_count[detector] = 0

        detector_count[detector] = detector_count[detector] + 1

        # Check whether crop file exists
        if not os.path.exists(crop_path):

            missing = missing + 1

        else:

            image = cv2.imread(crop_path)

            if image is None:

                unreadable = unreadable + 1

            else:

                valid = valid + 1

        # Display progress every 1000 images
        if total % 1000 == 0:

            print("Checked", total, "images...")

# Check duplicate source images
unique_images = set(original_images)

duplicates = total - len(unique_images)

# Display final results
print("\n===== FINAL MANIFEST VALIDATION =====")

print("Total records:", total)
print("Valid crop files:", valid)
print("Missing files:", missing)
print("Unreadable files:", unreadable)
print("Duplicate source records:", duplicates)

print("\n===== DETECTOR DISTRIBUTION =====")

for detector in detector_count:

    print(detector, ":", detector_count[detector])

print("\nValidation completed!")

input("\nPress Enter to exit...")
