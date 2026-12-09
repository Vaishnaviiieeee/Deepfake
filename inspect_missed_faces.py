
import pandas as pd
import cv2
import os

report_path = r"D:\Deepfake_Research\Face_Cropped_Dataset\cropping_report.csv"

df = pd.read_csv(report_path)

missing = df[df["Status"] == "No face detected"]

columns = 4
cell_width = 360
cell_height = 240

rows = (len(missing) + columns - 1) // columns

contact_sheet = 255 * (
    __import__("numpy").ones(
        (rows * cell_height, columns * cell_width, 3),
        dtype="uint8"
    )
)

index = 0

for _, row in missing.iterrows():

    image_path = row["Original_Image"]

    image = cv2.imread(image_path)

    if image is None:
        print("Could not read:", image_path)
        continue

    # Resize image to fit inside the contact sheet cell
    height, width = image.shape[:2]

    scale = min(340 / width, 185 / height)

    new_width = int(width * scale)
    new_height = int(height * scale)

    image = cv2.resize(image, (new_width, new_height))

    x = (index % columns) * cell_width
    y = (index // columns) * cell_height

    # Place image in contact sheet
    contact_sheet[
        y:y + new_height,
        x:x + new_width
    ] = image

    # Add information below the image
    label = "REAL" if row["Label"] == 1 else "FAKE"

    info = label + " | " + row["Split"]

    cv2.putText(
        contact_sheet,
        info,
        (x + 5, y + 210),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2
    )

    index = index + 1

output_path = r"D:\Deepfake_Research\face_inspection\missed_faces_contact_sheet.jpg"

cv2.imwrite(output_path, contact_sheet)

print("Total missed images:", len(missing))
print("Contact sheet saved at:", output_path)
