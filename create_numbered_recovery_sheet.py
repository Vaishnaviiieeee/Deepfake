
import cv2
import csv
import math
import os

report_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\mediapipe_recovery_report.csv"

output_path = r"D:\Deepfake_Research\face_inspection\recovered_numbered_sheet.jpg"

images = []

with open(report_path, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for index, row in enumerate(reader, start=1):

        image_path = row["Cropped_Image"]

        image = cv2.imread(image_path)

        if image is not None:

            image = cv2.resize(image, (180, 180))

            cv2.putText(
                image,
                "ID: " + str(index),
                (5, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

            images.append(image)

columns = 4
rows = math.ceil(len(images) / columns)

blank = 255 * (images[0] * 0 + 1)

while len(images) < rows * columns:
    images.append(blank.copy())

sheet_rows = []

for i in range(0, len(images), columns):

    sheet_rows.append(
        cv2.hconcat(images[i:i + columns])
    )

sheet = cv2.vconcat(sheet_rows)

cv2.imwrite(output_path, sheet)

print("Saved:", output_path)
print("Total numbered images:", len(images))
