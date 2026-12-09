
import cv2
import os
import csv

# YuNet model
model_path = r"D:\Deepfake_Research\models\face_detection_yunet_2023mar.onnx"

# Original images
dataset_path = r"D:\Deepfake_Research\Extracted_Frames"

# Cropped image output
output_folder = r"D:\Deepfake_Research\face_inspection\crop_test"

os.makedirs(output_folder, exist_ok=True)

# Select 5 different images
image_paths = []

for root, folders, files in os.walk(dataset_path):
    for file in files:
        if file.lower().endswith(".png"):
            image_paths.append(os.path.join(root, file))

        if len(image_paths) == 5:
            break

    if len(image_paths) == 5:
        break

# Create CSV report
csv_path = os.path.join(output_folder, "crop_test_report.csv")

with open(csv_path, "w", newline="") as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "Original Image",
        "Cropped Image",
        "Faces Detected",
        "Status"
    ])

    for image_path in image_paths:

        image = cv2.imread(image_path)

        if image is None:
            writer.writerow([image_path, "", 0, "Image unreadable"])
            continue

        height, width = image.shape[:2]

        detector = cv2.FaceDetectorYN.create(
            model_path,
            "",
            (width, height),
            0.9,
            0.3,
            5000
        )

        result = detector.detect(image)
        faces = result[1]

        if faces is None or len(faces) == 0:
            writer.writerow([image_path, "", 0, "No face detected"])
            continue

        # Use the largest detected face
        largest_face = max(faces, key=lambda face: face[2] * face[3])

        x, y, w, h = largest_face[:4].astype(int)

        # Keep crop coordinates inside the image
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + w)
        y2 = min(height, y + h)

        # Crop face
        cropped_face = image[y1:y2, x1:x2]

        output_name = os.path.basename(image_path).replace(".png", "_crop.png")

        output_path = os.path.join(output_folder, output_name)

        cv2.imwrite(output_path, cropped_face)

        writer.writerow([
            image_path,
            output_path,
            len(faces),
            "Cropped successfully"
        ])

        print("Cropped:", output_name)

print("\n5-image cropping test completed!")
print("Report:", csv_path)
