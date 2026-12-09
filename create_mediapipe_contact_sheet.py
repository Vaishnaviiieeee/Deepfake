
import cv2
import csv
import os
import math

# File paths
report_path = r"D:\Deepfake_Research\face_inspection\mediapipe_38_results.csv"

output_path = r"D:\Deepfake_Research\face_inspection\mediapipe_32_single_detection_contact_sheet.jpg"

# Contact sheet settings
columns = 4
cell_width = 360
cell_height = 270

images = []

# Read MediaPipe results
with open(report_path, "r", newline="", encoding="utf-8") as file:

    reader = csv.DictReader(file)

    for row in reader:

        # Select images with exactly one detection
        if int(row["MediaPipe_Detections"]) == 1:

            image_path = row["Annotated_Image"]

            image = cv2.imread(image_path)

            if image is not None:

                # Resize image
                height, width = image.shape[:2]

                scale = min(
                    (cell_width - 20) / width,
                    (cell_height - 45) / height
                )

                new_width = int(width * scale)
                new_height = int(height * scale)

                resized = cv2.resize(
                    image,
                    (new_width, new_height)
                )

                # Create blank cell
                cell = 255 * (
                    cv2.UMat(
                        cell_height,
                        cell_width,
                        cv2.CV_8UC3
                    ).get()
                )

                # Place image in center
                x = (cell_width - new_width) // 2
                y = 30 + (cell_height - 30 - new_height) // 2

                cell[y:y + new_height, x:x + new_width] = resized

                # Add filename
                filename = os.path.basename(image_path)

                cv2.putText(
                    cell,
                    filename[:45],
                    (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 0),
                    1
                )

                images.append(cell)

# Create contact sheet
total_images = len(images)

rows = math.ceil(total_images / columns)

contact_sheet = 255 * (
    cv2.UMat(
        rows * cell_height,
        columns * cell_width,
        cv2.CV_8UC3
    ).get()
)

for i in range(total_images):

    row = i // columns
    col = i % columns

    y = row * cell_height
    x = col * cell_width

    contact_sheet[
        y:y + cell_height,
        x:x + cell_width
    ] = images[i]

# Save contact sheet
cv2.imwrite(output_path, contact_sheet)

print("Images included:", total_images)
print("Contact sheet saved:", output_path)
