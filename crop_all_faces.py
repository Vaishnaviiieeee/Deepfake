
import cv2
import os
import pandas as pd
import csv

# Main paths
dataset_path = r"D:\Deepfake_Research\Extracted_Frames"

model_path = r"D:\Deepfake_Research\models\face_detection_yunet_2023mar.onnx"

output_folder = r"D:\Deepfake_Research\Face_Cropped_Dataset"

# Read frame manifest
manifest_path = os.path.join(dataset_path, "frame_manifest.csv")

df = pd.read_csv(manifest_path)

# Create output folder
os.makedirs(output_folder, exist_ok=True)

# Create report file
report_path = os.path.join(output_folder, "cropping_report.csv")

# Create YuNet detector
first_image = cv2.imread(df.iloc[0]["Image_Path"])

if first_image is None:
    print("Could not read the first image!")
    exit()

height, width = first_image.shape[:2]

detector = cv2.FaceDetectorYN.create(
    model_path,
    "",
    (width, height),
    0.9,
    0.3,
    5000
)

# Counters
successful = 0
no_face = 0
failed = 0

total = len(df)

with open(report_path, "w", newline="") as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "Original_Image",
        "Video_Path",
        "Frame_Number",
        "Label",
        "Split",
        "Faces_Detected",
        "Cropped_Image",
        "Status"
    ])

    for index, row in df.iterrows():

        image_path = row["Image_Path"]

        image = cv2.imread(image_path)

        if image is None:

            failed += 1

            writer.writerow([
                image_path,
                row["Video_Path"],
                row["Frame_Number"],
                row["Label"],
                row["Split"],
                0,
                "",
                "Image unreadable"
            ])

            continue

        height, width = image.shape[:2]

        # Update detector size
        detector.setInputSize((width, height))

        result = detector.detect(image)

        faces = result[1]

        if faces is None or len(faces) == 0:

            no_face += 1

            writer.writerow([
                image_path,
                row["Video_Path"],
                row["Frame_Number"],
                row["Label"],
                row["Split"],
                0,
                "",
                "No face detected"
            ])

            continue

        # Select largest detected face
        largest_face = max(
            faces,
            key=lambda face: face[2] * face[3]
        )

        x, y, w, h = largest_face[:4].astype(int)

        # Keep crop inside image boundaries
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + w)
        y2 = min(height, y + h)

        # Crop face
        cropped_face = image[y1:y2, x1:x2]

        if cropped_face.size == 0:

            failed += 1

            writer.writerow([
                image_path,
                row["Video_Path"],
                row["Frame_Number"],
                row["Label"],
                row["Split"],
                len(faces),
                "",
                "Invalid crop"
            ])

            continue

        # Preserve original folder structure
        relative_path = os.path.relpath(
            image_path,
            dataset_path
        )

        output_path = os.path.join(
            output_folder,
            relative_path
        )

        output_path = output_path.replace(".png", "_crop.png")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        saved = cv2.imwrite(output_path, cropped_face)

        if saved:

            successful += 1

            status = "Cropped successfully"

        else:

            failed += 1

            status = "Could not save crop"
            output_path = ""

        writer.writerow([
            image_path,
            row["Video_Path"],
            row["Frame_Number"],
            row["Label"],
            row["Split"],
            len(faces),
            output_path,
            status
        ])

        # Show progress every 100 images
        if (index + 1) % 100 == 0:

            print(
                "Processed:",
                index + 1,
                "/",
                total
            )

print("\n========== CROPPING SUMMARY ==========")

print("Total images:", total)
print("Successful crops:", successful)
print("No face detected:", no_face)
print("Failed:", failed)

print("\nReport saved:", report_path)
print("Cropped images saved:", output_folder)
