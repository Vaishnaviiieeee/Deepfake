
import pandas as pd
import cv2
import os

manifest_path = r"D:\Deepfake_Research\Extracted_Frames\frame_manifest.csv"

data = pd.read_csv(manifest_path)

missing_images = []
unreadable_images = []

print("Checking extracted image files...")

for index, row in data.iterrows():

    image_path = row["Image_Path"]

    if not os.path.exists(image_path):
        missing_images.append(image_path)
        continue

    image = cv2.imread(image_path)

    if image is None:
        unreadable_images.append(image_path)

    if (index + 1) % 1000 == 0:
        print("Checked:", index + 1, "/", len(data))

print("\n========== IMAGE VALIDATION ==========")

print("Total images:", len(data))
print("Missing images:", len(missing_images))
print("Unreadable images:", len(unreadable_images))

print("\nValidation completed!")
