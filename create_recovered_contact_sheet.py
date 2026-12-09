
import cv2
import csv
import os
import math

report_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\mediapipe_recovery_report.csv"

output_path = r"D:\Deepfake_Research\face_inspection\recovered_faces_contact_sheet.jpg"

images = []

with open(report_path, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        image_path = row["Cropped_Image"]

        image = cv2.imread(image_path)

        if image is not None:

            image = cv2.resize(image, (160, 160))

            filename = os.path.basename(image_path)

            cv2.putText(
                image,
                filename[:20],
                (5, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (0, 255, 0),
                1
            )

            images.append(image)

columns = 4
rows = math.ceil(len(images) / columns)

sheet = cv2.copyMakeBorder(
    images[0],
    0, 0, 0, 0,
    cv2.BORDER_CONSTANT,
    value=(255, 255, 255)
)

sheet = cv2.hconcat([
    cv2.hconcat(images[i:i + columns])
    for i in range(0, len(images), columns)
])

cv2.imwrite(output_path, sheet)

print("Contact sheet saved:", output_path)
print("Images included:", len(images))

